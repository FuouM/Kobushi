/**
 * model.ts — the UTMOS22 strong learner forward pass (SpeechMOS
 * `utmos22_strong`, without its phoneme encoder), on 16 kHz audio.
 *
 *   wav2vec2-base: 7 strided convolutions (the first with per-channel group
 *   norm) → layer norm → 512→768 projection → grouped positional
 *   convolution (k = 128, 16 groups) added on → layer norm → 12 post-norm
 *   transformer layers (12 heads, FFN 3072, exact GELU)
 *   head: [ssl ‖ domain_emb ‖ judge_emb] → BLSTM(512) → 1024→2048 ReLU → 1,
 *   averaged over frames; MOS = 2·mean + 3
 *
 * Activations are time-major (frames × channels) float32 in one Heap, and
 * every matrix product goes through the SIMD sgemm of gemm.ts. A strided
 * convolution is a single sgemm: in time-major layout the window of output
 * frame t is the contiguous run starting at t·stride·channels. The domain
 * and judge embeddings are the same on every frame, so their part of the
 * BLSTM input projection is folded into its bias.
 *
 * wav2vec2's padding of the sequence to an even length is left out: the
 * padded frame is masked as a key and dropped from the output, so it
 * changes nothing.
 */

import { Heap, packB, wasmSgemm, type Sgemm } from './gemm.ts';
import type { Weights } from './weights.ts';

const C = 512; // conv channels
const D = 768; // transformer width
const HEADS = 12;
const HD = 64; // head width
const FF = 3072;
const LAYERS = 12;
const POS_K = 128;
const POS_G = 16;
const POS_C = D / POS_G;
const EMB = 128; // domain and judge embedding widths
const LH = 512; // BLSTM hidden size per direction
const PH = 2048; // projection hidden size
/** [kernel, stride] of the feature encoder convolutions. */
const CONV: readonly (readonly [number, number])[] = [[10, 5], [3, 2], [3, 2], [3, 2], [3, 2], [2, 2], [2, 2]];
const EPS = 1e-5;

/** Intermediate activations, for parity checks: name, data, row width. */
export type Tap = (name: 'wave16' | 'conv' | 'ssl' | 'frame', data: Float32Array, cols: number) => void;

interface Norm {
  w: Float32Array;
  b: Float32Array;
}

interface Layer {
  qkv: number;
  bqkv: Float32Array;
  out: number;
  bout: Float32Array;
  ln1: Norm;
  fc1: number;
  b1: Float32Array;
  fc2: number;
  b2: Float32Array;
  ln2: Norm;
}

/** Frames out of the feature encoder for `n` samples (0 if too short). */
export function frameCount(n: number): number {
  let t = n;
  for (const [k, s] of CONV) t = t < k ? 0 : Math.floor((t - k) / s) + 1;
  return t;
}

/** erfc(x), relative error below 1.2e-7 (Numerical Recipes' Chebyshev fit). */
function erfc(x: number): number {
  const z = Math.abs(x);
  const t = 1 / (1 + 0.5 * z);
  const r =
    t *
    Math.exp(
      -z * z - 1.26551223 +
        t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
        t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))),
    );
  return x >= 0 ? r : 2 - r;
}

/** Exact (erf) GELU in place on n floats at float index o. */
function gelu(H: Float32Array, o: number, n: number): void {
  for (let i = o; i < o + n; i++) {
    const x = H[i];
    H[i] = 0.5 * x * erfc(-x * Math.SQRT1_2);
  }
}

/** Layer norm of `rows` rows of `cols` floats at float index o, in place. */
function layerNorm(H: Float32Array, o: number, rows: number, cols: number, n: Norm): void {
  for (let r = 0; r < rows; r++) {
    const p = o + r * cols;
    let m = 0;
    for (let c = 0; c < cols; c++) m += H[p + c];
    m /= cols;
    let v = 0;
    for (let c = 0; c < cols; c++) {
      const d = H[p + c] - m;
      v += d * d;
    }
    const s = 1 / Math.sqrt(v / cols + EPS);
    for (let c = 0; c < cols; c++) H[p + c] = (H[p + c] - m) * s * n.w[c] + n.b[c];
  }
}

const sigmoid = (x: number): number => 1 / (1 + Math.exp(-x));

export class UtmosModel {
  private readonly heap = new Heap();
  private readonly gemm: Sgemm;
  private readonly conv: number[] = [];
  private readonly gn: Norm;
  private readonly featNorm: Norm;
  private readonly proj: number;
  private readonly projB: Float32Array;
  private readonly pos: number[] = [];
  private readonly posB: Float32Array;
  private readonly encNorm: Norm;
  private readonly layers: Layer[] = [];
  private readonly ih: number;
  private readonly ihB: Float32Array;
  private readonly hh: number[] = [];
  private readonly p0: number;
  private readonly p0B: Float32Array;
  private readonly p2: Float32Array;
  private readonly p2B: number;

  constructor(w: Weights) {
    this.gemm = wasmSgemm(this.heap);
    const norm = (p: string, n: number): Norm => ({ w: w(p + '.weight', [n]).slice(), b: w(p + '.bias', [n]).slice() });
    const vec = (name: string, n: number): Float32Array => w(name, [n]).slice();
    /** Pack an nn.Linear weight [N×K] as the K×N matrix Wᵀ. */
    const linear = (name: string, N: number, K: number): number => {
      const W = w(name, [N, K]);
      return this.pack(K, N, (k, n) => W[n * K + k]);
    };

    const fe = 'wav2vec2.feature_extractor.conv_layers.';
    let cin = 1;
    for (let l = 0; l < CONV.length; l++) {
      const kw = CONV[l][0];
      const W = w(`${fe}${l}.0.weight`, [C, cin, kw]);
      const ci = cin;
      // Row k = tap·cin + channel, matching the time-major window.
      this.conv.push(this.pack(kw * ci, C, (k, n) => W[(n * ci + (k % ci)) * kw + Math.floor(k / ci)]));
      cin = C;
    }
    this.gn = norm(`${fe}0.2`, C);
    this.featNorm = norm('wav2vec2.layer_norm', C);
    this.proj = linear('wav2vec2.post_extract_proj.weight', D, C);
    this.projB = vec('wav2vec2.post_extract_proj.bias', D);

    const enc = 'wav2vec2.encoder.';
    const PW = w(enc + 'pos_conv.0.weight', [D, POS_C, POS_K]);
    for (let g = 0; g < POS_G; g++) {
      this.pos.push(this.pack(POS_K * POS_C, POS_C, (k, n) => PW[((g * POS_C + n) * POS_C + (k % POS_C)) * POS_K + Math.floor(k / POS_C)]));
    }
    this.posB = vec(enc + 'pos_conv.0.bias', D);
    this.encNorm = norm(enc + 'layer_norm', D);

    for (let l = 0; l < LAYERS; l++) {
      const p = `${enc}layers.${l}.`;
      const q = w(p + 'self_attn.q_proj.weight', [D, D]);
      const k = w(p + 'self_attn.k_proj.weight', [D, D]);
      const v = w(p + 'self_attn.v_proj.weight', [D, D]);
      const qkvW = [q, k, v];
      const bqkv = new Float32Array(3 * D);
      ['q', 'k', 'v'].forEach((m, i) => bqkv.set(w(`${p}self_attn.${m}_proj.bias`, [D]), i * D));
      this.layers.push({
        qkv: this.pack(D, 3 * D, (kk, n) => qkvW[Math.floor(n / D)][(n % D) * D + kk]),
        bqkv,
        out: linear(p + 'self_attn.out_proj.weight', D, D),
        bout: vec(p + 'self_attn.out_proj.bias', D),
        ln1: norm(p + 'self_attn_layer_norm', D),
        fc1: linear(p + 'fc1.weight', FF, D),
        b1: vec(p + 'fc1.bias', FF),
        fc2: linear(p + 'fc2.weight', D, FF),
        b2: vec(p + 'fc2.bias', D),
        ln2: norm(p + 'final_layer_norm', D),
      });
    }

    // BLSTM input projection for both directions (N = 2·4·LH), ssl part only;
    // the constant embedding part goes into the bias.
    const emb = new Float32Array(2 * EMB);
    emb.set(w('domain_emb', [1, EMB]), 0);
    emb.set(w('judge_emb', [1, EMB]), EMB);
    const IN = D + 2 * EMB;
    const G = 4 * LH;
    const dirs = ['', '_reverse'].map((s) => ({
      ih: w('blstm.weight_ih_l0' + s, [G, IN]),
      hh: w('blstm.weight_hh_l0' + s, [G, LH]),
      bih: w('blstm.bias_ih_l0' + s, [G]),
      bhh: w('blstm.bias_hh_l0' + s, [G]),
    }));
    this.ih = this.pack(D, 2 * G, (k, n) => dirs[Math.floor(n / G)].ih[(n % G) * IN + k]);
    this.ihB = new Float32Array(2 * G);
    for (let n = 0; n < 2 * G; n++) {
      const d = dirs[Math.floor(n / G)];
      const r = n % G;
      let s = d.bih[r] + d.bhh[r];
      for (let e = 0; e < 2 * EMB; e++) s += d.ih[r * IN + D + e] * emb[e];
      this.ihB[n] = s;
    }
    for (const d of dirs) this.hh.push(this.pack(LH, G, (k, n) => d.hh[n * LH + k]));

    this.p0 = linear('projection.0.weight', PH, 2 * LH);
    this.p0B = vec('projection.0.bias', PH);
    this.p2 = w('projection.2.weight', [1, PH]).slice();
    this.p2B = w('projection.2.bias', [1])[0];
  }

  private pack(K: number, N: number, at: (k: number, n: number) => number): number {
    const p = this.heap.alloc(K * N);
    packB(this.heap, p, K, N, at);
    return p;
  }

  /** MOS of 16 kHz mono audio. */
  score(wave: Float32Array, tap?: Tap): number {
    const T = frameCount(wave.length);
    if (T < 1) throw new Error(`UTMOS needs at least 400 samples at 16 kHz, got ${wave.length}`);
    const heap = this.heap;
    const mark = heap.mark();
    try {
      return this.forward(wave, T, tap);
    } finally {
      heap.release(mark);
    }
  }

  private forward(wave: Float32Array, T: number, tap?: Tap): number {
    const heap = this.heap;
    const gemm = this.gemm;
    const lens = [wave.length];
    for (const [k, s] of CONV) lens.push(Math.floor((lens[lens.length - 1] - k) / s) + 1);
    const Tp = (T + 7) & ~7;
    const PT = T + POS_K;

    // Every buffer up front, so the view below stays valid.
    const wav = heap.alloc(wave.length);
    const bufs = [heap.alloc(lens[1] * C), heap.alloc(lens[2] * C)];
    const x = heap.alloc(T * D);
    const y = heap.alloc(T * D);
    const gp = heap.alloc(POS_G * PT * POS_C);
    const qkv = heap.alloc(T * 3 * D);
    const kT = heap.alloc(HD * Tp);
    const vP = heap.alloc(T * HD);
    const S = heap.alloc(T * Tp);
    const att = heap.alloc(T * D);
    const ff = heap.alloc(T * FF);
    const gates = heap.alloc(T * 8 * LH);
    const h = heap.alloc(LH);
    const bl = heap.alloc(T * 2 * LH);
    const H = heap.f32;
    const at = (p: number): number => p >> 2;

    /** out[rows×N] = bias + in·W, row strides lda / ldc. */
    const linear = (out: number, inp: number, rows: number, W: number, K: number, N: number, bias: Float32Array, lda = K, ldc = N): void => {
      for (let r = 0; r < rows; r++) H.set(bias, at(out) + r * ldc);
      gemm(out, inp, W, rows, K, N, lda, ldc);
    };

    // Feature encoder.
    H.set(wave, at(wav));
    tap?.('wave16', wave.slice(), 1);
    let src = wav;
    let cin = 1;
    for (let l = 0; l < CONV.length; l++) {
      const [k, s] = CONV[l];
      const n = lens[l + 1];
      const dst = bufs[l & 1];
      H.fill(0, at(dst), at(dst) + n * C);
      gemm(dst, src, this.conv[l], n, k * cin, C, s * cin, C);
      if (l === 0) {
        // GroupNorm(512, 512): each channel normalised over time.
        const o = at(dst);
        for (let c = 0; c < C; c++) {
          let m = 0;
          for (let t = 0; t < n; t++) m += H[o + t * C + c];
          m /= n;
          let v = 0;
          for (let t = 0; t < n; t++) {
            const d = H[o + t * C + c] - m;
            v += d * d;
          }
          const sc = this.gn.w[c] / Math.sqrt(v / n + EPS);
          const b = this.gn.b[c];
          for (let t = 0; t < n; t++) H[o + t * C + c] = (H[o + t * C + c] - m) * sc + b;
        }
      }
      gelu(H, at(dst), n * C);
      src = dst;
      cin = C;
    }
    tap?.('conv', H.slice(at(src), at(src) + T * C), C);
    layerNorm(H, at(src), T, C, this.featNorm);
    linear(x, src, T, this.proj, C, D, this.projB);

    // Positional convolution, per group on a zero-padded group-major copy.
    for (let g = 0; g < POS_G; g++) {
      const o = at(gp) + g * PT * POS_C;
      H.fill(0, o, o + PT * POS_C);
      for (let t = 0; t < T; t++) {
        const from = at(x) + t * D + g * POS_C;
        H.copyWithin(o + (t + POS_K / 2) * POS_C, from, from + POS_C);
      }
    }
    for (let t = 0; t < T; t++) H.set(this.posB, at(y) + t * D);
    for (let g = 0; g < POS_G; g++) {
      gemm(y + 4 * g * POS_C, gp + 4 * g * PT * POS_C, this.pos[g], T, POS_K * POS_C, POS_C, POS_C, D);
    }
    gelu(H, at(y), T * D);
    for (let i = at(x), j = at(y); i < at(x) + T * D; i++, j++) H[i] += H[j];
    layerNorm(H, at(x), T, D, this.encNorm);

    // Transformer layers.
    const scale = 1 / Math.sqrt(HD);
    for (const L of this.layers) {
      linear(qkv, x, T, L.qkv, D, 3 * D, L.bqkv);
      for (let hd = 0; hd < HEADS; hd++) {
        // Kᵀ as a 64×Tp panel matrix (zero columns past T).
        let o = at(kT);
        for (let p = 0; p < Tp; p += 8) {
          for (let k = 0; k < HD; k++) {
            for (let c = 0; c < 8; c++) {
              const t = p + c;
              H[o++] = t < T ? H[at(qkv) + t * 3 * D + D + hd * HD + k] : 0;
            }
          }
        }
        H.fill(0, at(S), at(S) + T * Tp);
        gemm(S, qkv + 4 * hd * HD, kT, T, HD, Tp, 3 * D, Tp);
        for (let t = 0; t < T; t++) {
          const r = at(S) + t * Tp;
          let m = -Infinity;
          for (let u = 0; u < T; u++) m = Math.max(m, H[r + u]);
          let sum = 0;
          for (let u = 0; u < T; u++) {
            const e = Math.exp((H[r + u] - m) * scale);
            H[r + u] = e;
            sum += e;
          }
          const inv = 1 / sum;
          for (let u = 0; u < T; u++) H[r + u] *= inv;
        }
        // V as a T×64 panel matrix.
        o = at(vP);
        for (let p = 0; p < HD; p += 8) {
          for (let t = 0; t < T; t++) {
            const from = at(qkv) + t * 3 * D + 2 * D + hd * HD + p;
            H.copyWithin(o, from, from + 8);
            o += 8;
          }
        }
        for (let t = 0; t < T; t++) H.fill(0, at(att) + t * D + hd * HD, at(att) + t * D + hd * HD + HD);
        gemm(att + 4 * hd * HD, S, vP, T, T, HD, Tp, D);
      }
      linear(y, att, T, L.out, D, D, L.bout);
      for (let i = at(x), j = at(y); i < at(x) + T * D; i++, j++) H[i] += H[j];
      layerNorm(H, at(x), T, D, L.ln1);
      linear(ff, x, T, L.fc1, D, FF, L.b1);
      gelu(H, at(ff), T * FF);
      linear(y, ff, T, L.fc2, FF, D, L.b2);
      for (let i = at(x), j = at(y); i < at(x) + T * D; i++, j++) H[i] += H[j];
      layerNorm(H, at(x), T, D, L.ln2);
    }
    tap?.('ssl', H.slice(at(x), at(x) + T * D), D);

    // BLSTM: gate order i, f, g, o.
    const G = 4 * LH;
    linear(gates, x, T, this.ih, D, 2 * G, this.ihB);
    const cell = new Float64Array(LH);
    for (let d = 0; d < 2; d++) {
      cell.fill(0);
      H.fill(0, at(h), at(h) + LH);
      for (let s = 0; s < T; s++) {
        const t = d === 0 ? s : T - 1 - s;
        const g = gates + 4 * (t * 2 * G + d * G);
        gemm(g, h, this.hh[d], 1, LH, G, LH, G);
        const o = at(g);
        const out = at(bl) + t * 2 * LH + d * LH;
        for (let u = 0; u < LH; u++) {
          const c = sigmoid(H[o + LH + u]) * cell[u] + sigmoid(H[o + u]) * Math.tanh(H[o + 2 * LH + u]);
          cell[u] = c;
          const hv = sigmoid(H[o + 3 * LH + u]) * Math.tanh(c);
          H[at(h) + u] = hv;
          H[out + u] = hv;
        }
      }
    }

    // Projection and frame average.
    linear(ff, bl, T, this.p0, 2 * LH, PH, this.p0B);
    const frame = new Float32Array(T);
    let total = 0;
    for (let t = 0; t < T; t++) {
      const r = at(ff) + t * PH;
      let s = this.p2B;
      for (let k = 0; k < PH; k++) s += Math.max(0, H[r + k]) * this.p2[k];
      frame[t] = s;
      total += s;
    }
    tap?.('frame', frame, 1);
    return (total / T) * 2 + 3;
  }
}
