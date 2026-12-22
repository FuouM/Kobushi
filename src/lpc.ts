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
import { getFFT } from './fft.ts';
import { makeWindow, type WindowShape } from './windows.ts';
import { f0PerSample, type F0Track } from './yin.ts';
import { trackF0 } from './f0.ts';
import { withArena } from './wasm/signal.ts';

export interface LpcOptions {
  /**
   * Predictor order. Default 16 at every sample rate: with more poles (the
   * textbook sampleRate/1000 + 4) single harmonics of high voices get their
   * own pole, the residual loses its periodicity and the output breaks up
   * into gross pitch errors. A higher rate adds no harmonics where that
   * happens, so the order does not grow with it.
   */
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
   * Formant shift as a frequency ratio (1.2 ≈ formants up 3 st). Per frame,
   * the all-pole model's power spectrum is read at f/formantShift and a new
   * all-pole model of order max(order, round(sampleRate/1000) + 4) is fitted
   * to it (its autocorrelation → Levinson–Durbin; a low order would merge the
   * moved formants, and the smooth model has no harmonics to lock onto); that
   * model is the synthesis filter, and the residual
   * is rescaled so each frame keeps its energy. Default 1 (the input's filter).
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
  withArena((m) => {
    const f = m.f64(frame);
    const n = frame.length;
    for (let lag = 0; lag <= p; lag++) r[lag] = lag < n ? m.dot64(f, lag, f, 0, n - lag) : 0;
  });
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

/**
 * Fit an order-q all-pole model to the power spectrum of `model` (order p, error/|A|²)
 * read at f/factor (held above the top). Returns the new reflection
 * coefficients and error, and both models' zero-lag autocorrelations (r0, r0w)
 * computed the same way, for the gain.
 */
function warpAllPole(model: LevinsonResult, p: number, q: number, factor: number, nfft: number): { k: Float64Array; error: number; r0: number; r0w: number } {
  const half = nfft >> 1;
  const fft = getFFT(nfft);
  const re = new Float64Array(nfft);
  const im = new Float64Array(nfft);
  for (let i = 0; i <= p; i++) re[i] = model.a[i];
  fft.forward(re, im);
  const P = new Float64Array(half + 1);
  for (let b = 0; b <= half; b++) P[b] = model.error / Math.max(1e-30, re[b] * re[b] + im[b] * im[b]);
  const autocorr = (spec: (b: number) => number): Float64Array => {
    re.fill(0);
    im.fill(0);
    for (let b = 0; b <= half; b++) re[b] = spec(b);
    for (let b = 1; b < half; b++) re[nfft - b] = re[b];
    fft.inverse(re, im);
    return re.slice(0, q + 1);
  };
  const r0 = autocorr((b) => P[b])[0];
  const rw = autocorr((b) => {
    const src = b / factor;
    const i0 = Math.floor(src);
    if (i0 >= half) return P[half];
    const t = src - i0;
    return P[i0] + t * (P[i0 + 1] - P[i0]);
  });
  rw[0] *= 1 + 1e-9;
  const fit = levinson(rw, q);
  return { k: fit.k, error: fit.error, r0, r0w: rw[0] };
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
 * |residual| sample; each mark then moves by the median lag of its ±40
 * neighbours (≈ 0.15–0.3 s). The signal marks are already aligned period to
 * period (psola.ts), so a lag that changes slowly keeps them consistent; a
 * short median (±4) switches lag every few periods (melody retune of the real
 * take: Praat jitter 1.4 % against 1.2 %).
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
    for (let j = Math.max(0, i - 40); j <= Math.min(M - 1, i + 40); j++) if (marks.voiced[j]) win.push(lag[j]);
    win.sort((a, b) => a - b);
    out[i] = P[i] + win[win.length >> 1];
  }
  for (let i = 1; i < M; i++) if (out[i] <= out[i - 1]) out[i] = out[i - 1] + 1;
  P.set(out);
}

/**
 * Runs the predictor Σ_{j=1..p} a[j]·s[n − j] over s, whose coefficients
 * change every `sub` samples, and hands each value to `use`, which may write
 * the current sample (`past[n]`, the signal the predictor reads). Returns the
 * signal.
 */
function predict(
  s: Float64Array,
  coeffs: Float64Array[],
  sub: number,
  p: number,
  use: (n: number, prediction: number, past: Float64Array) => void,
): Float64Array {
  const L = s.length;
  return withArena((m) => {
    // p zeros before the signal, so every sample sees p predecessors.
    const padded = m.f64(p + L);
    const reversed = m.f64(p);
    padded.data.set(s, p);
    const signal = padded.data.subarray(p);
    for (let n = 0; n < L; n++) {
      if (n % sub === 0) {
        const a = coeffs[n / sub];
        for (let j = 1; j <= p; j++) reversed.data[p - j] = a[j];
      }
      use(n, m.dot64(reversed, 0, padded, n, p), signal);
    }
    return signal.slice();
  });
}

/** `noiseFloor`'s default (−60 dB). */
export const LPC_NOISE_FLOOR = 1e-6;

/** lpcShift's frames (window length, centred on multiples of the hop) and coefficient blocks for a signal of `length` samples. */
export interface LpcLayout {
  order: number;
  frame: number;
  hop: number;
  subBlock: number;
  preEmphasis: number;
  frames: number;
  blocks: number;
}

export function lpcLayout(length: number, sampleRate: number, opts: LpcOptions = {}): LpcLayout {
  let frame = Math.round((opts.frameSeconds ?? 0.025) * sampleRate);
  if (frame % 2) frame++;
  const hop = Math.max(1, Math.round((opts.hopSeconds ?? 0.005) * sampleRate));
  const subBlock = Math.max(1, opts.subBlock ?? 32);
  return {
    order: opts.order ?? 16,
    frame,
    hop,
    subBlock,
    preEmphasis: opts.preEmphasis ?? 0.97,
    frames: Math.floor(length / hop) + 1,
    blocks: Math.ceil(length / subBlock),
  };
}

/**
 * Frame f's first sample in a signal of `length` samples: centred on f·hop,
 * but kept inside the signal at the edges (zero-padded edge frames give
 * abrupt coefficient changes that the synthesis filter turns into clicks).
 */
export function lpcFrameStart(f: number, length: number, layout: LpcLayout): number {
  const { frame: N, hop } = layout;
  return length > N ? Math.max(0, Math.min(length - N, f * hop - N / 2)) : f * hop - N / 2;
}

/** Coefficient block b's place between the frames: its coefficients are frame f0's times (1 − t) plus frame f1's times t (reflection domain). */
export function lpcBlockFrames(b: number, layout: LpcLayout): { f0: number; f1: number; t: number } {
  const { frames, hop, subBlock: sub } = layout;
  const fpos = Math.min(frames - 1, (b * sub + sub / 2) / hop);
  const f0 = Math.floor(fpos);
  return { f0, f1: Math.min(frames - 1, f0 + 1), t: fpos - f0 };
}

/** Step 2: each frame's all-pole model (frame f centred on f·hop) of the pre-emphasised signal. */
export function lpcFrames(xp: Float64Array, sampleRate: number, layout: LpcLayout, opts: LpcOptions = {}): LevinsonResult[] {
  const { order: p, frame: N } = layout;
  const noiseFloor = opts.noiseFloor ?? LPC_NOISE_FLOOR;
  const lagWin = opts.lagWindowHz ? gaussianLagWindow(p, opts.lagWindowHz, sampleRate) : undefined;
  const win = makeWindow(opts.window ?? 'hann', N, false);
  const frame = new Float64Array(N);
  const out: LevinsonResult[] = [];
  for (let f = 0; f < layout.frames; f++) {
    const start = lpcFrameStart(f, xp.length, layout);
    for (let i = 0; i < N; i++) {
      const j = start + i;
      frame[i] = j >= 0 && j < xp.length ? xp[j] * win[i] : 0;
    }
    out.push(lpcFrame(frame, p, noiseFloor, lagWin));
  }
  return out;
}

/** Step 3: direct-form coefficients per block, the frames' reflection coefficients `ks` interpolated (lpcBlockFrames), with bandwidth expansion `gamma`. */
export function lpcBlockCoefficients(ks: Float64Array[], layout: LpcLayout, gamma = 1): Float64Array[] {
  const p = layout.order;
  const coeffs: Float64Array[] = [];
  const kInterp = new Float64Array(p + 1);
  for (let b = 0; b < layout.blocks; b++) {
    const { f0, f1, t } = lpcBlockFrames(b, layout);
    for (let i = 1; i <= p; i++) kInterp[i] = ks[f0][i] * (1 - t) + ks[f1][i] * t;
    const a = new Float64Array(p + 1);
    reflectionToDirect(kInterp, p, a);
    if (gamma !== 1) {
      let g = 1;
      for (let i = 1; i <= p; i++) a[i] *= g *= gamma;
    }
    coeffs.push(a);
  }
  return coeffs;
}

/** Pre-emphasis 1 − a·z⁻¹. */
export function preEmphasise(s: ArrayLike<number>, a: number): Float64Array {
  const out = new Float64Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s[i] - (i > 0 ? a * s[i - 1] : 0);
  return out;
}

/**
 * The pitch marks the PSOLA residual shifter uses: with `marks: 'signal'`
 * (the default), found on the input and moved onto the residual's
 * excitation pulses; with 'residual', none (PSOLA finds them on the residual).
 */
export function lpcResidualMarks(x: Float32Array, e: Float32Array, sampleRate: number, track: F0Track, opts: LpcOptions = {}): PitchMarks | undefined {
  const given = opts.psola?.marks;
  if (given || (opts.marks ?? 'signal') !== 'signal') return given;
  const hopU = Math.max(8, Math.round((opts.psola?.unvoicedHop ?? 0.005) * sampleRate));
  const marks = findPitchMarks(x, sampleRate, f0PerSample(track, x.length), hopU, psolaMarkOptions(opts.psola ?? {}));
  alignMarksToResidual(marks, e);
  return marks;
}

/** Step 6: the shifted residual through the synthesis filter 1/A(z) (coefficients per block, `gain` per sample if given), then de-emphasis. */
export function lpcSynthesise(eShift: Float32Array, coeffs: Float64Array[], layout: LpcLayout, gain: Float64Array | null): Float32Array {
  const L = eShift.length;
  const yp = predict(new Float64Array(L), coeffs, layout.subBlock, layout.order, (n, prediction, past) => {
    past[n] = (gain ? eShift[n] * gain[n] : eShift[n]) - prediction;
  });
  const y = new Float32Array(L);
  let prev = 0;
  for (let n = 0; n < L; n++) {
    prev = yp[n] + layout.preEmphasis * prev;
    y[n] = prev;
  }
  return y;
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
  const layout = lpcLayout(L, sampleRate, opts);
  const { order: p, hop, subBlock: sub, frames: nFrames } = layout;
  const gamma = opts.bandwidthExpansion ?? 1;
  const formantShift = opts.formantShift ?? 1;

  // 1. Pre-emphasis.
  const xp = preEmphasise(x, layout.preEmphasis);

  // 2. Frame-wise reflection coefficients; frame f centred on f*hop. With
  // formantShift also those of the warped synthesis models and the per-frame
  // residual gain √(r0·err_w / (err·r0_w)): the residual has power ≈ err, and
  // 1/A_w turns power err_w into r0_w.
  const frames = lpcFrames(xp, sampleRate, layout, opts);
  const ks = frames.map((res) => res.k);
  const ksSyn: Float64Array[] = [];
  const frameGain: number[] = [];
  const synLayout = formantShift === 1 ? layout : { ...layout, order: Math.max(p, Math.round(sampleRate / 1000) + 4) };
  if (formantShift !== 1) {
    const nfftWarp = Math.max(512, 1 << Math.ceil(Math.log2(8 * synLayout.order)));
    for (const res of frames) {
      const w = warpAllPole(res, p, synLayout.order, formantShift, nfftWarp);
      ksSyn.push(w.k);
      const g2 = res.error > 0 && w.r0w > 0 ? (w.r0 * w.error) / (res.error * w.r0w) : 1;
      frameGain.push(Math.sqrt(Math.max(0, g2)));
    }
  }
  // 3. Interpolated direct-form coefficients per sub-block.
  const coeffs = lpcBlockCoefficients(ks, layout, gamma);
  // Synthesis filter: the input's, or the warped models' with formantShift.
  const coeffsSyn = formantShift === 1 ? coeffs : lpcBlockCoefficients(ksSyn, synLayout, gamma);
  let synGain: Float64Array | null = null;
  if (formantShift !== 1) {
    const g = frameGain;
    synGain = new Float64Array(L);
    for (let n = 0; n < L; n++) {
      const fpos = Math.min(nFrames - 1, n / hop);
      const f0i = Math.floor(fpos);
      const t = fpos - f0i;
      synGain[n] = g[f0i] * (1 - t) + g[Math.min(nFrames - 1, f0i + 1)] * t;
    }
  }

  // 4. Inverse filter → residual.
  const e = new Float32Array(L);
  predict(xp, coeffs, sub, p, (n, prediction) => {
    e[n] = xp[n] + prediction;
  });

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
    const track = opts.psola?.f0Track ?? trackF0(x, sampleRate);
    // marks: 'residual' leaves `marks` undefined, so psolaShift places them on e.
    eShift = psolaShift(e, sampleRate, ratio, { ...opts.psola, f0Track: track, marks: lpcResidualMarks(x, e, sampleRate, track, opts) });
  }

  // 6. Synthesis filter 1/A(z), then de-emphasis 1/(1 − a z⁻¹).
  return lpcSynthesise(eShift, coeffsSyn, synLayout, synGain);
}
