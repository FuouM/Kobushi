/**
 * lpc.ts — LPC source–filter pitch shift (formant-preserving).
 *
 * Linear prediction (autocorrelation method, Levinson–Durbin recursion):
 *   J. Makhoul, "Linear prediction: a tutorial review," Proc. IEEE
 *   63(4):561–580, 1975;
 *   B. S. Atal and S. L. Hanauer, "Speech analysis and synthesis by linear
 *   prediction of the speech wave," J. Acoust. Soc. Am. 50(2B):637–655, 1971.
 * Residual-excited LPC pitch modification (shift the excitation, keep the
 * filter), cf. E. Moulines and F. Charpentier 1990 (LP-PSOLA) and
 *   E. Moulines and J. Laroche, "Non-parametric techniques for pitch-scale and
 *   time-scale modification of speech," Speech Communication 16(2):175–205, 1995.
 *
 * Steps:
 *   1. Pre-emphasis (1 − a·z⁻¹) to flatten the glottal spectral tilt.
 *   2. Per frame (Hann window, 25 ms, 5 ms hop): autocorrelation (with a tiny
 *      white-noise correction) → Levinson–Durbin → reflection coefficients.
 *   3. Coefficients are interpolated in the reflection (PARCOR) domain every
 *      `subBlock` samples — interpolated PARCOR sets stay stable — and turned
 *      into direct-form A(z) by the step-up recursion.
 *   4. Inverse filter: e[n] = A(z)·x[n] (the residual, ≈ flat spectrum).
 *   5. Pitch-shift the residual (TD-PSOLA by default, with f0 and pitch marks
 *      from the original signal — see `marks`; or the phase vocoder).
 *   6. Re-filter with the same time-varying 1/A(z), then de-emphasise.
 * With ratio = 1 steps 4 and 6 reconstruct the input exactly.
 *
 * Latency: LPC frame (25 ms) + the residual shifter's latency.
 */

import { hann } from './fft.ts';
import { psolaShift, findPitchMarks, type PsolaOptions, type PitchMarks } from './psola.ts';
import { pvShift, type PhaseVocoderOptions } from './phaseVocoder.ts';
import { yin, smoothF0, f0PerSample, type YinOptions } from './yin.ts';

export interface LpcOptions {
  /** Predictor order. Default round(sampleRate/1000) + 4. */
  order?: number;
  /** Analysis window length, seconds. Default 0.025. */
  frameSeconds?: number;
  /** Hop between analysis frames, seconds. Default 0.005. */
  hopSeconds?: number;
  /** Pre-emphasis coefficient. Default 0.97 (0 disables). */
  preEmphasis?: number;
  /** Coefficient update interval in samples. Default 32. */
  subBlock?: number;
  /** How to shift the residual. Default 'psola'. */
  residualShifter?: 'psola' | 'pv';
  /**
   * Where the PSOLA residual shifter places its pitch marks.
   * 'signal' (default): the mark sequence is found on the input waveform,
   *   whose peaks are stable from period to period, then moved onto the
   *   residual's excitation pulses by a locally median-smoothed offset.
   * 'residual': found on the LPC residual itself, as in textbook LP-PSOLA; the
   *   residual's peaks jitter, which makes large shifts of real voice rough.
   */
  marks?: 'signal' | 'residual';
  psola?: PsolaOptions;
  pv?: PhaseVocoderOptions;
  yin?: YinOptions;
}

export interface LevinsonResult {
  /** Direct-form coefficients a[0..p] with a[0] = 1, A(z) = Σ a_k z^-k. */
  a: Float64Array;
  /** Reflection coefficients k[1..p] (index 0 unused). */
  k: Float64Array;
  /** Final prediction-error power. */
  error: number;
}

/** Levinson–Durbin recursion on autocorrelation r[0..p]. */
export function levinson(r: Float64Array, p: number): LevinsonResult {
  const a = new Float64Array(p + 1);
  const k = new Float64Array(p + 1);
  const tmp = new Float64Array(p + 1);
  a[0] = 1;
  let err = r[0];
  if (err <= 0) return { a, k, error: 0 };
  for (let i = 1; i <= p; i++) {
    let acc = r[i];
    for (let j = 1; j < i; j++) acc += a[j] * r[i - j];
    const ki = -acc / err;
    k[i] = ki;
    tmp.set(a);
    for (let j = 1; j < i; j++) a[j] = tmp[j] + ki * tmp[i - j];
    a[i] = ki;
    err *= 1 - ki * ki;
    if (err <= 0) {
      err = 1e-12;
      break;
    }
  }
  return { a, k, error: err };
}

/** Step-up recursion: reflection coefficients → direct form a[0..p]. */
export function reflectionToDirect(k: Float64Array, p: number, out: Float64Array): void {
  const tmp = new Float64Array(p + 1);
  out.fill(0);
  out[0] = 1;
  for (let i = 1; i <= p; i++) {
    tmp.set(out);
    for (let j = 1; j < i; j++) out[j] = tmp[j] + k[i] * tmp[i - j];
    out[i] = k[i];
  }
}

/** Biased autocorrelation r[0..p] of `frame`. */
export function autocorrelation(frame: Float64Array, p: number, r: Float64Array): void {
  const n = frame.length;
  for (let lag = 0; lag <= p; lag++) {
    let s = 0;
    for (let i = lag; i < n; i++) s += frame[i] * frame[i - lag];
    r[lag] = s;
  }
}

/** LPC analysis of one windowed frame. */
export function lpcFrame(frame: Float64Array, order: number): LevinsonResult {
  const r = new Float64Array(order + 1);
  autocorrelation(frame, order, r);
  r[0] *= 1 + 1e-6; // white-noise correction (−60 dB) for conditioning
  return levinson(r, order);
}

/**
 * Move voiced marks onto the residual's excitation pulses without their
 * period-to-period jitter: per mark, the lag (within ±T/2) of the strongest
 * |residual| sample; each mark then moves by the median lag of its 9 neighbours.
 */
function alignMarksToResidual(marks: PitchMarks, e: Float32Array): void {
  const P = marks.positions;
  const M = P.length;
  const lag = new Float32Array(M);
  // The lag is the peak of e² summed over the mark and its voiced neighbours
  // (±4 marks, aligned on the marks): one noisy residual peak can't pull a
  // mark off its period-to-period position.
  let acc = new Float64Array(0);
  for (let i = 0; i < M; i++) {
    if (!marks.voiced[i]) continue;
    const h = Math.floor(marks.period[i] / 2);
    if (acc.length < 2 * h) acc = new Float64Array(2 * h);
    acc.fill(0, 0, 2 * h);
    for (let n = Math.max(0, i - 4); n <= Math.min(M - 1, i + 4); n++) {
      if (!marks.voiced[n]) continue;
      for (let d = -h; d < h; d++) {
        const j = P[n] + d;
        if (j >= 0 && j < e.length) acc[d + h] += e[j] * e[j];
      }
    }
    let best = 0;
    let bestV = -1;
    for (let d = -h; d < h; d++) {
      if (acc[d + h] > bestV) {
        bestV = acc[d + h];
        best = d;
      }
    }
    lag[i] = best;
  }
  const out = new Int32Array(P);
  const win: number[] = [];
  for (let i = 0; i < M; i++) {
    if (!marks.voiced[i]) continue;
    win.length = 0;
    for (let j = Math.max(0, i - 4); j <= Math.min(M - 1, i + 4); j++) if (marks.voiced[j]) win.push(lag[j]);
    win.sort((a, b) => a - b);
    out[i] = P[i] + win[win.length >> 1];
  }
  for (let i = 1; i < M; i++) if (out[i] <= out[i - 1]) out[i] = out[i - 1] + 1;
  P.set(out);
}

/**
 * LPC-based formant-preserving pitch shift. `ratio` may be per-sample when
 * the residual shifter is PSOLA. Output length = input length.
 */
export function lpcShift(
  x: Float32Array,
  sampleRate: number,
  ratio: number | Float32Array,
  opts: LpcOptions = {},
): Float32Array {
  const L = x.length;
  if (L === 0) return new Float32Array(0);
  const p = opts.order ?? Math.round(sampleRate / 1000) + 4;
  let N = Math.round((opts.frameSeconds ?? 0.025) * sampleRate);
  if (N % 2) N++;
  const hop = Math.max(1, Math.round((opts.hopSeconds ?? 0.005) * sampleRate));
  const pre = opts.preEmphasis ?? 0.97;
  const sub = Math.max(1, opts.subBlock ?? 32);

  // 1. Pre-emphasis.
  const xp = new Float64Array(L);
  for (let i = 0; i < L; i++) xp[i] = x[i] - (i > 0 ? pre * x[i - 1] : 0);

  // 2. Frame-wise reflection coefficients; frame f centred on f*hop.
  const nFrames = Math.floor(L / hop) + 1;
  const ks: Float64Array[] = [];
  const win = hann(N, false);
  const frame = new Float64Array(N);
  for (let f = 0; f < nFrames; f++) {
    // Keep the window inside the signal at the edges (zero-padded edge frames
    // give abrupt coefficient changes that the synthesis filter turns into clicks).
    const start = L > N ? Math.max(0, Math.min(L - N, f * hop - N / 2)) : f * hop - N / 2;
    for (let i = 0; i < N; i++) {
      const j = start + i;
      frame[i] = j >= 0 && j < L ? xp[j] * win[i] : 0;
    }
    ks.push(lpcFrame(frame, p).k);
  }

  // 3. Interpolated direct-form coefficients per sub-block.
  const nBlocks = Math.ceil(L / sub);
  const coeffs: Float64Array[] = [];
  const kInterp = new Float64Array(p + 1);
  for (let b = 0; b < nBlocks; b++) {
    const centre = b * sub + sub / 2;
    const fpos = Math.min(nFrames - 1, centre / hop);
    const f0i = Math.floor(fpos);
    const f1i = Math.min(nFrames - 1, f0i + 1);
    const t = fpos - f0i;
    for (let i = 1; i <= p; i++) kInterp[i] = ks[f0i][i] * (1 - t) + ks[f1i][i] * t;
    const a = new Float64Array(p + 1);
    reflectionToDirect(kInterp, p, a);
    coeffs.push(a);
  }

  // 4. Inverse filter → residual.
  const e = new Float32Array(L);
  for (let n = 0; n < L; n++) {
    const a = coeffs[Math.floor(n / sub)];
    let acc = xp[n];
    const m = Math.min(p, n);
    for (let j = 1; j <= m; j++) acc += a[j] * xp[n - j];
    e[n] = acc;
  }

  // 5. Shift the residual. f0 comes from the original signal (more reliable).
  let eShift: Float32Array;
  if ((opts.residualShifter ?? 'psola') === 'pv') {
    eShift = pvShift(e, sampleRate, ratio, opts.pv);
  } else {
    const track = opts.psola?.f0Track ?? smoothF0(yin(x, sampleRate, opts.yin));
    // marks: 'residual' leaves `marks` undefined, so psolaShift places them on e.
    const hopU = Math.max(8, Math.round((opts.psola?.unvoicedHop ?? 0.005) * sampleRate));
    let marks = opts.psola?.marks;
    if (!marks && (opts.marks ?? 'signal') === 'signal') {
      marks = findPitchMarks(x, sampleRate, f0PerSample(track, L), hopU);
      alignMarksToResidual(marks, e);
    }
    eShift = psolaShift(e, sampleRate, ratio, { ...opts.psola, f0Track: track, marks });
  }

  // 6. Synthesis filter 1/A(z), then de-emphasis 1/(1 − a z⁻¹).
  const yp = new Float64Array(L);
  for (let n = 0; n < L; n++) {
    const a = coeffs[Math.floor(n / sub)];
    let acc = eShift[n];
    const m = Math.min(p, n);
    for (let j = 1; j <= m; j++) acc -= a[j] * yp[n - j];
    yp[n] = acc;
  }
  const y = new Float32Array(L);
  let prev = 0;
  for (let n = 0; n < L; n++) {
    prev = yp[n] + pre * prev;
    y[n] = prev;
  }
  return y;
}
