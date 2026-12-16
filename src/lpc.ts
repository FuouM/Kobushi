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

import { psolaShift, findPitchMarks, psolaMarkOptions, type PsolaOptions, type PitchMarks } from './psola.ts';
import { pvShift, type PhaseVocoderOptions } from './phaseVocoder.ts';
import { wsolaShift, type WsolaOptions } from './wsola.ts';
import { resampleByStep } from './resample.ts';
import { makeWindow, type WindowShape } from './windows.ts';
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
  /**
   * How to shift the residual. Default 'psola'. The residual is close to
   * white, so shifters that move formants are fine here: 'pv' (phase
   * vocoder), 'pghi' (phase vocoder with PGHI phases) and 'wsola' all work.
   */
  residualShifter?: 'psola' | 'pv' | 'pghi' | 'wsola';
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
  wsola?: WsolaOptions;
  yin?: YinOptions;
  /** Analysis window. Default 'hann'. */
  window?: WindowShape;
  /** White-noise correction added to r[0] (relative), for conditioning. Default 1e-6 (−60 dB). */
  noiseFloor?: number;
  /**
   * Gaussian lag window on the autocorrelation, bandwidth in Hz (as in speech
   * codecs): smooths sharp formant peaks and very narrow resonances. Default 0 (off).
   */
  lagWindowHz?: number;
  /**
   * Bandwidth expansion γ: a_k ← γ^k·a_k on both filters, which widens every
   * resonance (softer, less "ringing" formants). Default 1 (off); 0.98–0.995 is typical.
   */
  bandwidthExpansion?: number;
  /**
   * Formant shift as a frequency ratio: the synthesis filter is estimated
   * on the input resampled by this factor, so its resonances move by it
   * (1.2 ≈ formants up 3 st). Default 1 (the input's filter).
   */
  formantShift?: number;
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

/**
 * LPC analysis of one windowed frame. `noiseFloor` is the white-noise
 * correction (default 1e-6, −60 dB); `lagWindow`, if given, multiplies
 * r[1..order] (e.g. a Gaussian lag window).
 */
export function lpcFrame(frame: Float64Array, order: number, noiseFloor = 1e-6, lagWindow?: Float64Array): LevinsonResult {
  const r = new Float64Array(order + 1);
  autocorrelation(frame, order, r);
  r[0] *= 1 + noiseFloor; // white-noise correction for conditioning
  if (lagWindow) for (let i = 1; i <= order; i++) r[i] *= lagWindow[i];
  return levinson(r, order);
}

/** Gaussian lag window exp(−½(2π·bw·i/sr)²), i = 0..order. */
function gaussianLagWindow(order: number, bandwidthHz: number, sampleRate: number): Float64Array {
  const w = new Float64Array(order + 1);
  for (let i = 0; i <= order; i++) {
    const a = (2 * Math.PI * bandwidthHz * i) / sampleRate;
    w[i] = Math.exp(-0.5 * a * a);
  }
  return w;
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
  const noiseFloor = opts.noiseFloor ?? 1e-6;
  const lagWin = opts.lagWindowHz ? gaussianLagWindow(p, opts.lagWindowHz, sampleRate) : undefined;
  const gamma = opts.bandwidthExpansion ?? 1;
  const formantShift = opts.formantShift ?? 1;
  const win = makeWindow(opts.window ?? 'hann', N, false);
  const nFrames = Math.floor(L / hop) + 1;
  const preEmphasise = (s: ArrayLike<number>): Float64Array => {
    const out = new Float64Array(s.length);
    for (let i = 0; i < s.length; i++) out[i] = s[i] - (i > 0 ? pre * s[i - 1] : 0);
    return out;
  };
  /** Reflection coefficients of frames centred on f·hop·scale of `sig`. */
  const analyseFrames = (sig: Float64Array, scale: number): Float64Array[] => {
    const Ls = sig.length;
    const ks: Float64Array[] = [];
    const frame = new Float64Array(N);
    for (let f = 0; f < nFrames; f++) {
      // Keep the window inside the signal at the edges (zero-padded edge frames
      // give abrupt coefficient changes that the synthesis filter turns into clicks).
      const c = scale === 1 ? f * hop : Math.round(f * hop * scale);
      const start = Ls > N ? Math.max(0, Math.min(Ls - N, c - N / 2)) : c - N / 2;
      for (let i = 0; i < N; i++) {
        const j = start + i;
        frame[i] = j >= 0 && j < Ls ? sig[j] * win[i] : 0;
      }
      ks.push(lpcFrame(frame, p, noiseFloor, lagWin).k);
    }
    return ks;
  };
  /** Direct-form coefficients per sub-block, interpolated in the reflection domain. */
  const blockCoefficients = (ks: Float64Array[]): Float64Array[] => {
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
      if (gamma !== 1) {
        let g = 1;
        for (let i = 1; i <= p; i++) a[i] *= g *= gamma;
      }
      coeffs.push(a);
    }
    return coeffs;
  };

  // 1. Pre-emphasis.
  const xp = preEmphasise(x);

  // 2. Frame-wise reflection coefficients; frame f centred on f*hop.
  // 3. Interpolated direct-form coefficients per sub-block.
  const coeffs = blockCoefficients(analyseFrames(xp, 1));
  // Synthesis filter: the input's, or with formantShift the filter of the
  // input read formantShift× faster (every resonance × formantShift), frame f
  // centred on f·hop/formantShift there.
  const coeffsSyn =
    formantShift === 1
      ? coeffs
      : blockCoefficients(analyseFrames(preEmphasise(resampleByStep(x, formantShift, Math.ceil(L / formantShift))), 1 / formantShift));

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
  const residualShifter = opts.residualShifter ?? 'psola';
  if (residualShifter === 'pv') {
    eShift = pvShift(e, sampleRate, ratio, opts.pv);
  } else if (residualShifter === 'pghi') {
    eShift = pvShift(e, sampleRate, ratio, { ...opts.pv, phase: 'pghi', preserveFormants: false });
  } else if (residualShifter === 'wsola') {
    eShift = wsolaShift(e, sampleRate, ratio, opts.wsola);
  } else {
    const track = opts.psola?.f0Track ?? smoothF0(yin(x, sampleRate, opts.yin));
    // marks: 'residual' leaves `marks` undefined, so psolaShift places them on e.
    const hopU = Math.max(8, Math.round((opts.psola?.unvoicedHop ?? 0.005) * sampleRate));
    let marks = opts.psola?.marks;
    if (!marks && (opts.marks ?? 'signal') === 'signal') {
      marks = findPitchMarks(x, sampleRate, f0PerSample(track, L), hopU, psolaMarkOptions(opts.psola ?? {}));
      alignMarksToResidual(marks, e);
    }
    eShift = psolaShift(e, sampleRate, ratio, { ...opts.psola, f0Track: track, marks });
  }

  // 6. Synthesis filter 1/A(z), then de-emphasis 1/(1 − a z⁻¹).
  const yp = new Float64Array(L);
  for (let n = 0; n < L; n++) {
    const a = coeffsSyn[Math.floor(n / sub)];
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
