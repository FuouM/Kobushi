/**
 * wsola.ts — WSOLA (Waveform-Similarity Overlap-Add) time-scale modification,
 * and pitch shifting by WSOLA time-stretch + band-limited resampling.
 *
 * Follows: W. Verhelst and M. Roelands, "An overlap-add technique based on
 * waveform similarity (WSOLA) for high quality time-scale modification of
 * speech," Proc. IEEE ICASSP 1993, vol. 2, pp. 554–557.
 *
 * Time stretch by α (output α× longer): fixed synthesis hop Hs = N/2 with a
 * Hann window (sums to 1), nominal analysis hop Ha = Hs/α. Each new analysis
 * segment is taken within ±Δ of its nominal position, choosing the offset whose
 * waveform best matches the "natural continuation" of the previously copied
 * segment (normalised cross-correlation; coarse search on a decimated grid,
 * then a fine search around the best coarse lag).
 *
 * Pitch shift by ratio r: stretch by α = r, then read the result r× faster with
 * the windowed-sinc resampler (resample.ts). This moves every frequency,
 * formants included, by r — the "chipmunk" effect on voice.
 *
 * Time-varying r(n): the stretch follows the time map tau(n) = Σ_{m<n} r(m)
 * (resample.ts `timeMap`): synthesis frame k centred at u = k·Hs takes its
 * analysis segment around input time tau⁻¹(u), and the stretched signal is read
 * back at tau(n). A constant r gives tau(n) = r·n, i.e. the fixed-ratio case.
 *
 * Latency: one frame N plus tolerance Δ (defaults 30 ms + 12 ms ≈ 42 ms), plus
 * the resampler's few-sample kernel. Streamable in principle; this
 * implementation is offline.
 */

import { makeWindow, type WindowShape } from './windows.ts';
import { resampleByStep, resampleAt, timeMap, invertTimeMap, type SincOptions } from './resample.ts';
import { withArena, type Arena, type Block32 } from './wasm/signal.ts';

export interface WsolaOptions {
  /** Frame length in seconds. Default 0.030. */
  frameSeconds?: number;
  /** Search tolerance ±Δ in seconds. Default 0.012 (> one period down to ~85 Hz). */
  toleranceSeconds?: number;
  /** Options for the resampler used in pitch shifting. */
  resample?: SincOptions;
  /** Frame window. Default 'hann'. */
  window?: WindowShape;
  /**
   * Frames per frame length: synthesis hop = frame / overlap. Default 2 (the
   * classic WSOLA layout, whose Hann frames sum to 1). Other values, or
   * another window, normalise by the summed window.
   */
  overlap?: number;
  /**
   * How candidate segments are compared with the natural continuation.
   * 'ncc' (default): cross-correlation normalised by the candidate's energy.
   * 'xcorr': plain cross-correlation (favours loud candidates).
   * 'amdf': smallest average magnitude difference (cheaper per lag, no products).
   */
  similarity?: 'ncc' | 'xcorr' | 'amdf';
  /**
   * 'coarse-fine' (default): every 4th lag on every 2nd sample, then the 9
   * lags around the winner at full resolution. 'full': every lag, every sample
   * (slower, never misses a narrow optimum).
   */
  search?: 'coarse-fine' | 'full';
}

function frameLength(sampleRate: number, opts: WsolaOptions): number {
  const N = Math.round((opts.frameSeconds ?? 0.03) * sampleRate);
  return Math.max(16, N % 2 ? N + 1 : N);
}

/** Synthesis hop for frame length N (N/2 with the default overlap). */
function hopLength(N: number, opts: WsolaOptions): number {
  const o = opts.overlap ?? 2;
  return o === 2 ? N / 2 : Math.max(1, Math.round(N / o));
}

/** Frame length N, synthesis hop Hs and search tolerance ±delta, in samples (bench/gpu/wsola.ts lays its graphs out by them). */
export function wsolaLayout(sampleRate: number, opts: WsolaOptions = {}): { N: number; Hs: number; delta: number } {
  const N = frameLength(sampleRate, opts);
  return { N, Hs: hopLength(N, opts), delta: Math.max(1, Math.round((opts.toleranceSeconds ?? 0.012) * sampleRate)) };
}

/** WSOLA time stretch. Output length = round(input.length * alpha). */
export function wsolaStretch(
  x: Float32Array,
  sampleRate: number,
  alpha: number,
  opts: WsolaOptions = {},
): Float32Array {
  const Ha = hopLength(frameLength(sampleRate, opts), opts) / alpha;
  return wsolaStretchMapped(x, sampleRate, Math.round(x.length * alpha), (k) => k * Ha, opts);
}

/**
 * WSOLA with an arbitrary time map: `nominalAt(k)` is the input time (samples)
 * of synthesis frame k, whose centre sits at k·Hs in the output (Hs = N/2 by
 * default, N/overlap in general).
 */
function wsolaStretchMapped(
  x: Float32Array,
  sampleRate: number,
  Lo: number,
  nominalAt: (k: number) => number,
  opts: WsolaOptions,
): Float32Array {
  const { N, Hs, delta } = wsolaLayout(sampleRate, opts);
  const pad = N / 2; // so frame 0 is centred on sample 0
  const shape = opts.window ?? 'hann';
  const w = makeWindow(shape, N, true);
  // Hann frames at hop N/2 sum to 1; anything else is divided by the window sum.
  const normalise = shape !== 'hann' || Hs !== N / 2;
  const xpad = wsolaPadded(x, N, delta);
  const Lp = xpad.length;
  const ypad = new Float32Array(Lo + 2 * N);
  const wsum = normalise ? new Float32Array(ypad.length) : null;
  const positions = wsolaPositions(xpad, Math.ceil((Lo + pad) / Hs) + 1, nominalAt, { N, Hs, delta }, opts);
  for (let k = 0; k < positions.length; k++) {
    const outStart = k * Hs;
    for (let j = 0; j < N; j++) {
      const o = outStart + j;
      if (o >= ypad.length) break;
      const s = positions[k] + j;
      if (s < Lp) ypad[o] += w[j] * xpad[s];
      if (wsum) wsum[o] += w[j];
    }
  }
  if (wsum) for (let i = 0; i < ypad.length; i++) ypad[i] /= Math.max(wsum[i], 1e-3);
  return ypad.slice(pad, pad + Lo);
}

/**
 * Where each of `frames` synthesis frames takes its segment in `xpad`
 * (wsolaPadded): frame 0 at 0, then each the best match within ±delta of
 * round(nominalAt(k)) for the natural continuation of the previous one (a
 * chain; bench/gpu/wsola.ts walks it on the CPU around its GPU synthesis).
 */
export function wsolaPositions(
  xpad: Float32Array,
  frames: number,
  nominalAt: (k: number) => number,
  { N, Hs, delta }: { N: number; Hs: number; delta: number },
  opts: Pick<WsolaOptions, 'similarity' | 'search'> = {},
): Int32Array {
  const Lp = xpad.length;
  const positions = new Int32Array(frames);
  const ovl = N - Hs; // compare over the overlapping part of the frame
  withArena((m) => {
    const src = new Matcher(m, [xpad], opts.similarity ?? 'ncc', opts.search === 'full');
    for (let k = 1; k < frames; k++) {
      const nominal = Math.round(nominalAt(k));
      const tmplStart = positions[k - 1] + Hs; // natural continuation of the last segment
      const lo = Math.max(0, nominal - delta);
      const hi = Math.min(Lp - N, nominal + delta);
      positions[k] = tmplStart + ovl > Lp || hi < lo ? Math.max(0, Math.min(Lp - N, nominal)) : src.best(tmplStart, ovl, lo, hi);
    }
  });
  return positions;
}

/** The input with N/2 zeros in front (frame 0 centred on sample 0) and room for the last frame's search behind. */
export function wsolaPadded(x: Float32Array, N: number, delta: number): Float32Array {
  const xpad = new Float32Array(x.length + 2 * N + 2 * delta);
  xpad.set(x, N / 2);
  return xpad;
}

/**
 * Finds the lag in [lo, hi] whose segment x[q .. q+len) best matches
 * x[tmpl .. tmpl+len) (normalised cross-correlation by default). Coarse pass
 * on every 4th lag using every 2nd sample, then a full-resolution pass around
 * the winner; or every lag at full resolution with `full`. Several channels
 * are matched as one: their products and energies are added.
 */
export class Matcher {
  private readonly m: Arena;
  private readonly similarity: 'ncc' | 'xcorr' | 'amdf';
  private readonly full: boolean;
  private readonly x: Block32[];
  /** The even and the odd samples of x, for the coarse pass. */
  private readonly halves: [Block32[], Block32[]];

  constructor(m: Arena, channels: readonly Float32Array[], similarity: 'ncc' | 'xcorr' | 'amdf', full: boolean) {
    this.m = m;
    this.similarity = similarity;
    this.full = full;
    this.x = channels.map((x) => m.f32(x));
    const half = (odd: number) => channels.map((x) => m.f32(Float32Array.from({ length: (x.length + 1 - odd) >> 1 }, (_, i) => x[2 * i + odd])));
    this.halves = [half(0), half(1)];
  }

  /**
   * Scores the segments of `len` values starting at from, from + step, … (`count`
   * of them) in b against the one at ai in a; hands them to `use` in order.
   */
  private scores(a: Block32[], ai: number, b: Block32[], from: number, step: number, count: number, len: number, use: (i: number, score: number) => void): void {
    // Segment energy, slid from one segment to the next.
    let e = this.similarity === 'ncc' && count > 0 ? this.dot(b, from, b, from, len) : 0;
    for (let i = 0; i < count; i++) {
      const bi = from + i * step;
      if (this.similarity === 'amdf') {
        let d = 0;
        for (let c = 0; c < a.length; c++) {
          const x = a[c].data;
          const y = b[c].data;
          for (let n = 0; n < len; n++) d += Math.abs(x[ai + n] - y[bi + n]);
        }
        use(i, -d);
        continue;
      }
      const c = this.dot(a, ai, b, bi, len);
      if (this.similarity === 'xcorr') {
        use(i, c);
        continue;
      }
      if (i > 0) {
        for (const { data: y } of b) for (let q = bi - step; q < bi; q++) e += y[q + len] * y[q + len] - y[q] * y[q];
      }
      use(i, e > 1e-20 ? c / Math.sqrt(e) : 0);
    }
  }

  private dot(a: Block32[], ai: number, b: Block32[], bi: number, len: number): number {
    let sum = 0;
    for (let c = 0; c < a.length; c++) sum += this.m.dot32(a[c], ai, b[c], bi, len);
    return sum;
  }

  /** Correlation of the segments at p and q, from 0 (unrelated or opposed) to 1 (equal but for their level). */
  likeness(p: number, q: number, len: number): number {
    const e = this.dot(this.x, p, this.x, p, len) * this.dot(this.x, q, this.x, q, len);
    return e > 0 ? Math.max(0, Math.min(1, this.dot(this.x, p, this.x, q, len) / Math.sqrt(e))) : 1;
  }

  best(tmpl: number, len: number, lo: number, hi: number): number {
    return this.full ? this.finest(tmpl, len, lo, hi) : this.fine(tmpl, len, lo, hi, this.coarse(tmpl, len, lo, hi));
  }

  /** The coarse pass: the best of lo, lo + 4, … (all of lo's parity: every 2nd value of one half), on every 2nd sample. */
  private coarse(tmpl: number, len: number, lo: number, hi: number): number {
    const count = Math.floor((hi - lo) / 4) + 1;
    let best = lo;
    let bestS = -Infinity;
    this.scores(this.halves[tmpl & 1], tmpl >> 1, this.halves[lo & 1], lo >> 1, 2, count, (len + 1) >> 1, (i, s) => {
      if (s > bestS) {
        bestS = s;
        best = lo + 4 * i;
      }
    });
    return best;
  }

  /** The full-resolution pass over the lags within 4 of the coarse pass's `winner`. */
  private fine(tmpl: number, len: number, lo: number, hi: number, winner: number): number {
    return this.finest(tmpl, len, Math.max(lo, winner - 4), Math.min(hi, winner + 4));
  }

  private finest(tmpl: number, len: number, lo: number, hi: number): number {
    let best = lo;
    let bestS = -Infinity;
    this.scores(this.x, tmpl, this.x, lo, 1, hi - lo + 1, len, (i, s) => {
      if (s > bestS) {
        bestS = s;
        best = lo + i;
      }
    });
    return best;
  }
}

/**
 * Pitch shift by `ratio` (2 = +12 st) with WSOLA + resampling, either constant
 * or one value per input sample. Formants move with the pitch. Output length =
 * input length.
 */
export function wsolaShift(
  x: Float32Array,
  sampleRate: number,
  ratio: number | Float32Array,
  opts: WsolaOptions = {},
): Float32Array {
  if (typeof ratio === 'number') {
    if (ratio === 1) return new Float32Array(x);
    const stretched = wsolaStretch(x, sampleRate, ratio, opts);
    return resampleByStep(stretched, ratio, x.length, opts.resample);
  }
  const tau = timeMap(ratio);
  const Hs = hopLength(frameLength(sampleRate, opts), opts);
  const stretched = wsolaStretchMapped(x, sampleRate, Math.ceil(tau[x.length]), (k) => invertTimeMap(tau, k * Hs), opts);
  return resampleAt(stretched, tau, x.length, opts.resample);
}
