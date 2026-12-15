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
 * Latency: one frame N plus tolerance Δ (defaults 30 ms + 12 ms ≈ 42 ms), plus
 * the resampler's few-sample kernel. Streamable in principle; this
 * implementation is offline.
 */

import { hann } from './fft.ts';
import { resampleByStep, type SincOptions } from './resample.ts';

export interface WsolaOptions {
  /** Frame length in seconds. Default 0.030. */
  frameSeconds?: number;
  /** Search tolerance ±Δ in seconds. Default 0.012 (> one period down to ~85 Hz). */
  toleranceSeconds?: number;
  /** Options for the resampler used in pitch shifting. */
  resample?: SincOptions;
}

/** WSOLA time stretch. Output length = round(input.length * alpha). */
export function wsolaStretch(
  x: Float32Array,
  sampleRate: number,
  alpha: number,
  opts: WsolaOptions = {},
): Float32Array {
  let N = Math.round((opts.frameSeconds ?? 0.03) * sampleRate);
  if (N % 2) N++;
  N = Math.max(16, N);
  const Hs = N / 2;
  const Ha = Hs / alpha;
  const delta = Math.max(1, Math.round((opts.toleranceSeconds ?? 0.012) * sampleRate));
  const pad = Hs; // so frame 0 is centred on sample 0
  const L = x.length;
  const Lo = Math.round(L * alpha);
  const w = hann(N, true);

  const xp = (i: number): number => {
    const j = i - pad;
    return j >= 0 && j < L ? x[j] : 0;
  };
  // Padded input copy for fast inner loops.
  const Lp = L + 2 * pad + N + 2 * delta;
  const xpad = new Float32Array(Lp);
  for (let i = 0; i < Lp; i++) xpad[i] = xp(i);

  const ypad = new Float32Array(Lo + 2 * N);
  const K = Math.ceil((Lo + pad) / Hs) + 1;
  const ovl = Hs; // compare over the overlapping half-frame
  let prev = 0;
  for (let k = 0; k < K; k++) {
    let pos: number;
    if (k === 0) {
      pos = 0;
    } else {
      const nominal = Math.round(k * Ha);
      const tmplStart = prev + Hs; // natural continuation of the last segment
      const lo = Math.max(0, nominal - delta);
      const hi = Math.min(Lp - N, nominal + delta);
      if (tmplStart + ovl > Lp || hi < lo) {
        pos = Math.max(0, Math.min(Lp - N, nominal));
      } else {
        pos = bestMatch(xpad, tmplStart, ovl, lo, hi);
      }
    }
    const outStart = k * Hs;
    for (let j = 0; j < N; j++) {
      const o = outStart + j;
      if (o >= ypad.length) break;
      const s = pos + j;
      if (s < Lp) ypad[o] += w[j] * xpad[s];
    }
    prev = pos;
  }
  return ypad.slice(pad, pad + Lo);
}

/**
 * Lag in [lo, hi] maximising normalised cross-correlation between
 * x[tmpl .. tmpl+len) and x[q .. q+len). Coarse pass on every 4th lag using
 * every 2nd sample, then a full-resolution pass around the winner.
 */
function bestMatch(x: Float32Array, tmpl: number, len: number, lo: number, hi: number): number {
  const score = (q: number, stride: number): number => {
    let c = 0;
    let e = 0;
    for (let n = 0; n < len; n += stride) {
      const v = x[q + n];
      c += x[tmpl + n] * v;
      e += v * v;
    }
    return e > 1e-20 ? c / Math.sqrt(e) : 0;
  };
  let best = lo;
  let bestS = -Infinity;
  for (let q = lo; q <= hi; q += 4) {
    const s = score(q, 2);
    if (s > bestS) {
      bestS = s;
      best = q;
    }
  }
  const fLo = Math.max(lo, best - 4);
  const fHi = Math.min(hi, best + 4);
  bestS = -Infinity;
  for (let q = fLo; q <= fHi; q++) {
    const s = score(q, 1);
    if (s > bestS) {
      bestS = s;
      best = q;
    }
  }
  return best;
}

/**
 * Pitch shift by `ratio` (2 = +12 st) with WSOLA + resampling.
 * Formants move with the pitch. Output length = input length.
 */
export function wsolaShift(
  x: Float32Array,
  sampleRate: number,
  ratio: number,
  opts: WsolaOptions = {},
): Float32Array {
  if (ratio === 1) return new Float32Array(x);
  const stretched = wsolaStretch(x, sampleRate, ratio, opts);
  return resampleByStep(stretched, ratio, x.length, opts.resample);
}
