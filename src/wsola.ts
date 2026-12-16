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
  const N = frameLength(sampleRate, opts);
  const Hs = hopLength(N, opts);
  const delta = Math.max(1, Math.round((opts.toleranceSeconds ?? 0.012) * sampleRate));
  const pad = N / 2; // so frame 0 is centred on sample 0
  const L = x.length;
  const shape = opts.window ?? 'hann';
  const w = makeWindow(shape, N, true);
  // Hann frames at hop N/2 sum to 1; anything else is divided by the window sum.
  const normalise = shape !== 'hann' || Hs !== N / 2;
  const similarity = opts.similarity ?? 'ncc';
  const fullSearch = opts.search === 'full';

  const xp = (i: number): number => {
    const j = i - pad;
    return j >= 0 && j < L ? x[j] : 0;
  };
  // Padded input copy for fast inner loops.
  const Lp = L + 2 * pad + N + 2 * delta;
  const xpad = new Float32Array(Lp);
  for (let i = 0; i < Lp; i++) xpad[i] = xp(i);

  const ypad = new Float32Array(Lo + 2 * N);
  const wsum = normalise ? new Float32Array(ypad.length) : null;
  const K = Math.ceil((Lo + pad) / Hs) + 1;
  const ovl = N - Hs; // compare over the overlapping part of the frame
  let prev = 0;
  for (let k = 0; k < K; k++) {
    let pos: number;
    if (k === 0) {
      pos = 0;
    } else {
      const nominal = Math.round(nominalAt(k));
      const tmplStart = prev + Hs; // natural continuation of the last segment
      const lo = Math.max(0, nominal - delta);
      const hi = Math.min(Lp - N, nominal + delta);
      if (tmplStart + ovl > Lp || hi < lo) {
        pos = Math.max(0, Math.min(Lp - N, nominal));
      } else {
        pos = bestMatch(xpad, tmplStart, ovl, lo, hi, similarity, fullSearch);
      }
    }
    const outStart = k * Hs;
    for (let j = 0; j < N; j++) {
      const o = outStart + j;
      if (o >= ypad.length) break;
      const s = pos + j;
      if (s < Lp) ypad[o] += w[j] * xpad[s];
      if (wsum) wsum[o] += w[j];
    }
    prev = pos;
  }
  if (wsum) for (let i = 0; i < ypad.length; i++) ypad[i] /= Math.max(wsum[i], 1e-3);
  return ypad.slice(pad, pad + Lo);
}

/**
 * Lag in [lo, hi] whose segment x[q .. q+len) best matches x[tmpl .. tmpl+len)
 * (normalised cross-correlation by default). Coarse pass on every 4th lag
 * using every 2nd sample, then a full-resolution pass around the winner; or
 * every lag at full resolution with `full`.
 */
function bestMatch(
  x: Float32Array,
  tmpl: number,
  len: number,
  lo: number,
  hi: number,
  similarity: 'ncc' | 'xcorr' | 'amdf' = 'ncc',
  full = false,
): number {
  const score = (q: number, stride: number): number => {
    if (similarity === 'amdf') {
      let d = 0;
      for (let n = 0; n < len; n += stride) d += Math.abs(x[tmpl + n] - x[q + n]);
      return -d;
    }
    let c = 0;
    let e = 0;
    for (let n = 0; n < len; n += stride) {
      const v = x[q + n];
      c += x[tmpl + n] * v;
      e += v * v;
    }
    if (similarity === 'xcorr') return c;
    return e > 1e-20 ? c / Math.sqrt(e) : 0;
  };
  if (full) {
    let best = lo;
    let bestS = -Infinity;
    for (let q = lo; q <= hi; q++) {
      const s = score(q, 1);
      if (s > bestS) {
        bestS = s;
        best = q;
      }
    }
    return best;
  }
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
