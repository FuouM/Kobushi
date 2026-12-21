/**
 * whisp.ts — WHiSP: Warped Harmonics with Source Phase.
 *
 * A pitch shifter designed for this library, aimed at the weak spots of the
 * other methods on singing voice. It is a harmonic + residual model like HNM
 * (Stylianou 2001), with three changes (and a fourth as an option), each taken
 * from or inspired by prior work but not, to our knowledge, combined before:
 *
 *   1. Chirp-warped, pitch-synchronous analysis. Each frame is resampled onto a
 *      grid uniform in the phase of the fundamental, θ(t) = 2π(f0·t + α·t²/2),
 *      with S samples per period (fan-chirp transform: Weruaga & Képesi 2007;
 *      the adaptive quasi-harmonic model of Pantazis, Rosec & Stylianou 2011
 *      tracks the same chirp). In that grid every harmonic of a gliding or
 *      vibrato note is an exact DFT bin: with a Hann window over P periods,
 *      harmonic k sits on bin P·k and leaks only into P·k ± 1. HNM's plain
 *      windows smear high harmonics of a 5.5 Hz vibrato by half a harmonic
 *      spacing; here they stay put. The f0 is refined per frame from the
 *      harmonics' bin offsets (one iteration), then the chirp rate is re-taken
 *      from the refined track.
 *
 *   2. Soft per-harmonic voicing instead of a maximum voiced frequency. The
 *      bins between harmonics (P·k ± 2 … for P ≥ 4) hold only aperiodic energy
 *      in the warped grid, so each harmonic's periodic share is estimated by
 *      spectral subtraction, g_k = √max(0, 1 − 3·N_k / E_k). Nothing is cut
 *      at a hard frequency.
 *
 *   3. Source phase by harmonic number. A harmonic's phase relative to the
 *      fundamental, ψ_k = φ_k − k·φ_1, sets the shape of each period. HNM
 *      gives new harmonic k the ψ of the analysed harmonic nearest in
 *      frequency (option phase: 'nearest' here), which re-indexes the pulse
 *      shape and smears it when the ratio changes. Here new harmonic k keeps
 *      ψ_k of analysed harmonic k, as the glottal pulse scales with the
 *      period (the "relative phase shift" view of Saratxaga et al. 2009 and
 *      Degottex & Erro 2014); above the analysed set the nearest harmonic is
 *      used. Option phase: 'source-filter' also moves the vocal tract's
 *      minimum phase θ_V (cepstral folding of the harmonic envelope, Oppenheim
 *      & Schafer) from the old frequency to the new one, ψ'_k = ψ_k −
 *      θ_V(k·f0) + θ_V(k·f0'), smoothed over ±2 frames. It is the physically
 *      motivated split, but on this library's benchmarks it measured the same
 *      as 'source' and is slower, so it is not the default.
 *   4. Optionally (residual: 'pitch-sync'), the residual moves with the
 *      pitch. r(n) = x(n) − h(n) is re-timed by pitch-synchronous overlap-add
 *      whose marks are where the model's own fundamental phase crosses 2π·m
 *      (no peak picking, so no mark jitter; the code is shared with hnm,
 *      retime.ts). Kept in place, harmonic energy the analysis missed stays
 *      behind as a faint voice at the old pitch; this carries it to the new
 *      pitch, and breath keeps its pulsing in step with the new periods. Unvoiced
 *      stretches pass through untouched. It gives a cleaner harmonics-to-noise
 *      ratio on large upward shifts of a real take, but scored slightly worse
 *      on the ground-truth and retune benchmarks than keeping the residual
 *      (default 'keep'), so it is an option.

 * The shifted harmonic part uses the analysed fundamental phase scaled by the
 * ratio, Φ'(n) = Σ r(m)·ΔΦ(m), so micro-variations of the pitch (jitter) are
 * kept, and at ratio 1 the method reconstructs its input exactly (h' = h;
 * with 'pitch-sync' the marks coincide and the overlap-add is the identity).
 * Amplitudes at the new harmonics come from the log-amplitude harmonic
 * envelope (linear in frequency, as HNM), times the voicing gain read at the
 * new frequency, times √ratio for equal loudness (as pv-formant and hnm).
 * Output length = input length by construction (every sample is synthesised
 * on the input's time axis).
 *
 * References:
 *   L. Weruaga, M. Képesi, "The fan-chirp transform for non-stationary harmonic
 *     signals," Signal Processing 87(6):1504–1522, 2007.
 *   Y. Pantazis, O. Rosec, Y. Stylianou, "Adaptive AM–FM signal decomposition
 *     with application to speech analysis," IEEE Trans. ASLP 19(2):290–300, 2011.
 *   I. Saratxaga, I. Hernaez, D. Erro, E. Navas, J. Sanchez, "Simple
 *     representation of signal phase for harmonic speech models," Electronics
 *     Letters 45(7):381–383, 2009.
 *   G. Degottex, D. Erro, "A uniform phase representation for the harmonic
 *     model in speech synthesis applications," EURASIP J. Audio, Speech, and
 *     Music Processing 2014:38.
 *   Y. Stylianou, "Applying the harmonic plus noise model in concatenative
 *     speech synthesis," IEEE Trans. Speech Audio Process. 9(1):21–29, 2001.
 *   R. J. McAulay, T. F. Quatieri, "Speech analysis/synthesis based on a
 *     sinusoidal representation," IEEE Trans. ASSP 34(4):744–754, 1986.
 *   E. Moulines, F. Charpentier, "Pitch-synchronous waveform processing
 *     techniques for text-to-speech synthesis using diphones," Speech
 *     Communication 9(5–6):453–467, 1990.
 *   A. V. Oppenheim, R. W. Schafer, Discrete-Time Signal Processing, 3rd ed.,
 *     ch. 13 (cepstrum, minimum phase), 2010.
 */

import { getFFT, nextPowerOfTwo, princArg } from './fft.ts';
import { resampleAt } from './resample.ts';
import { retimeResidual } from './retime.ts';
import { f0PerSample, type F0Track } from './yin.ts';

export interface WhispOptions {
  /** f0 track (required; `pitchShift` supplies the default tracker's, SHS). */
  f0Track?: F0Track;
  /** Analysis hop, seconds. Default 0.005. */
  hopSeconds?: number;
  /** Analysis window, in (warped) pitch periods: 4 or 8 (the warped FFT needs a power of two). Default 8. */
  periods?: number;
  /**
   * How harmonic phases are carried to the new pitch.
   * 'source' (default): new harmonic k keeps the relative phase of analysed
   * harmonic k. 'source-filter': the same, plus the vocal tract's minimum
   * phase moved from the old frequency to the new one (slower). 'nearest':
   * each new harmonic takes the relative phase of the nearest analysed
   * harmonic in frequency (as hnm).
   */
  phase?: 'source' | 'source-filter' | 'nearest';
  /** Analyse along the f0 glide (chirp warping). Default true. */
  warp?: boolean;
  /** Refine the f0 per frame from the harmonics' bin offsets. Default true. */
  refineF0?: boolean;
  /**
   * Residual handling. 'keep' (default): added back unchanged.
   * 'pitch-sync': re-timed with the new periods in voiced stretches, so
   * harmonic energy the model missed moves to the new pitch too.
   */
  residual?: 'pitch-sync' | 'keep';
  /**
   * Window, in pitch periods, for the harmonics' amplitudes and phases: 2, 4
   * or 8 (never longer than `periods`). The f0 refinement and the voicing
   * gains always use `periods`, which need the bins between harmonics; a
   * shorter window here follows fast changes of level and timbre (speech)
   * that a long one averages over. With 2 periods each harmonic still sits on
   * its own bin and on its neighbours' nulls. Default 8.
   */
  detailPeriods?: number;
  /** Harmonics are modelled up to this frequency, Hz. Default 0.45·sampleRate. */
  maxHarmonicHz?: number;
  /** Multiply the harmonic part by √ratio. Default true. */
  loudnessCompensation?: boolean;
  /**
   * Formant shift as a frequency ratio: the new harmonics read the envelope at
   * f/formantShift (1.2 ≈ formants up 3 st). Default 1.
   */
  formantShift?: number;
}

const TWO_PI = 2 * Math.PI;
/** Cepstral grid for the minimum-phase envelope. */
const MP_SIZE = 1024;

/** One analysed frame (exported for bench/gpu/harmonic.ts). */
export interface Frame {
  voiced: boolean;
  /** Refined f0, Hz. */
  f0: number;
  /** f0 slope, Hz per second. */
  alpha: number;
  /** Harmonic amplitudes, phases at the frame centre, voicing gains; k = 1..K at index k − 1. */
  amp: Float64Array;
  phase: Float64Array;
  gain: Float64Array;
}

export interface Analysis {
  amp: Float64Array;
  phase: Float64Array;
  gain: Float64Array;
  /** Relative f0 error estimate (f0_true / f0 − 1). */
  epsilon: number;
}

const EMPTY = new Float64Array(0);

/** 4-point (cubic Lagrange) interpolation of x at fractional position t; 0 outside. */
function cubicAt(x: Float32Array, t: number): number {
  const i = Math.floor(t);
  const u = t - i;
  const n = x.length;
  const at = (j: number) => (j >= 0 && j < n ? x[j] : 0);
  const xm = at(i - 1);
  const x0 = at(i);
  const x1 = at(i + 1);
  const x2 = at(i + 2);
  return (
    x0 +
    u * ((x1 - xm) / 2 + u * (xm - (5 * x0) / 2 + 2 * x1 - x2 / 2 + u * ((3 * (x0 - x1)) / 2 + (x2 - xm) / 2)))
  );
}

/** Time (s, from the centre) at which the chirp phase reaches u periods. */
function chirpTime(u: number, f0: number, alpha: number): number {
  // f0·t + α·t²/2 = u, stable root.
  const disc = f0 * f0 + 2 * alpha * u;
  return (2 * u) / (f0 + Math.sqrt(Math.max(disc, 1e-6 * f0 * f0)));
}

/** One frame's harmonics in the chirp-warped grid (exported for bench/gpu/check-harmonic.ts). */
export function analyseFrame(
  x: Float32Array,
  sr: number,
  centre: number,
  f0: number,
  alpha: number,
  P: number,
  maxHz: number,
  coarse = false,
): Analysis {
  // Samples per warped period: enough for every harmonic below Nyquist; the
  // coarse pass (f0 refinement, harmonics ≤ 16 only) uses at most 128 and
  // cubic interpolation.
  const S = coarse ? Math.min(128, nextPowerOfTwo(Math.ceil(sr / f0))) : nextPowerOfTwo(Math.ceil(sr / f0));
  const M = P * S;
  let seg: Float32Array;
  if (coarse) {
    seg = new Float32Array(M);
    for (let j = 0; j < M; j++) seg[j] = cubicAt(x, centre + sr * chirpTime((j - M / 2) / S, f0, alpha));
  } else {
    const tau = new Float64Array(M + 1);
    for (let j = 0; j <= M; j++) tau[j] = centre + sr * chirpTime((j - M / 2) / S, f0, alpha);
    seg = resampleAt(x, tau, M, { halfWidth: 8 });
  }
  const re = new Float64Array(M);
  const im = new Float64Array(M);
  for (let j = 0; j < M; j++) re[j] = seg[j] * (0.5 - 0.5 * Math.cos((TWO_PI * j) / M));
  getFFT(M).forward(re, im);
  const pw = (b: number) => re[b] * re[b] + im[b] * im[b];
  const K = Math.max(0, Math.min(coarse ? 16 : Math.floor(maxHz / f0), Math.floor(S / 2) - 1));
  const amp = new Float64Array(K);
  const phase = new Float64Array(K);
  const gain = new Float64Array(K);
  let num = 0;
  let den = 0;
  for (let k = 1; k <= K; k++) {
    const b = P * k;
    const p0 = pw(b);
    const eh = pw(b - 1) + p0 + pw(b + 1);
    // Aperiodic power per bin from the bins between harmonics.
    let ns = 0;
    let nc = 0;
    for (let d = 2; d <= P - 2; d++) {
      if (b - d > 0) {
        ns += pw(b - d);
        nc++;
      }
      if (b + d < M / 2) {
        ns += pw(b + d);
        nc++;
      }
    }
    const noise = nc ? ns / nc : 0;
    amp[k - 1] = (4 * Math.sqrt(p0)) / M;
    // Phase at the centre sample j = M/2: e^{iπb}.
    phase[k - 1] = princArg(Math.atan2(im[b], re[b]) + Math.PI * b);
    gain[k - 1] = eh > 0 ? Math.sqrt(Math.max(0, 1 - (3 * noise) / eh)) : 0;
    // f0 refinement: Gaussian (log-parabolic) peak offset, weighted by energy × k².
    if (k <= 16 && gain[k - 1] > 0.7) {
      const a = Math.log(pw(b - 1) + 1e-30);
      const c = Math.log(p0 + 1e-30);
      const d = Math.log(pw(b + 1) + 1e-30);
      const q = a - 2 * c + d;
      if (q < 0) {
        const delta = Math.max(-0.5, Math.min(0.5, (0.5 * (a - d)) / q));
        const w = p0 * k * k;
        num += (w * delta) / b;
        den += w;
      }
    }
  }
  return { amp, phase, gain, epsilon: den > 0 ? num / den : 0 };
}

/** f0 slope (Hz/s) around `centre` from a per-sample f0 (0 = unvoiced). */
export function slopeAt(f0s: Float32Array, centre: number, span: number, sr: number): number {
  const n = f0s.length;
  const a = Math.max(0, Math.round(centre - span / 2));
  const b = Math.min(n - 1, Math.round(centre + span / 2));
  const fa = f0s[a];
  const fb = f0s[b];
  const fc = f0s[Math.min(n - 1, Math.max(0, Math.round(centre)))];
  if (fa > 0 && fb > 0 && b > a) return ((fb - fa) * sr) / (b - a);
  if (fa > 0 && fc > 0 && centre > a) return ((fc - fa) * sr) / (centre - a);
  if (fb > 0 && fc > 0 && b > centre) return ((fb - fc) * sr) / (b - centre);
  return 0;
}

/** Keep the chirp's f0 above half (and below 1.5×) its centre value across the window. */
export function clampSlope(alpha: number, f0: number, P: number): number {
  const halfWin = P / (2 * f0);
  const lim = (0.3 * f0) / halfWin;
  return Math.max(-lim, Math.min(lim, alpha));
}

function analyse(x: Float32Array, sr: number, f0Track: F0Track, opts: Required<Omit<WhispOptions, 'f0Track'>>): { frames: Frame[]; hop: number } {
  const n = x.length;
  const hop = Math.max(1, Math.round(opts.hopSeconds * sr));
  const P = opts.periods >= 8 ? 8 : 4;
  const Pd = Math.min(P, opts.detailPeriods >= 8 ? 8 : opts.detailPeriods >= 4 ? 4 : 2);
  const f0s = f0PerSample(f0Track, n);
  const nf = Math.floor((n - 1) / hop) + 2;
  const frames: Frame[] = [];
  const f0r = new Float64Array(nf);
  for (let l = 0; l < nf; l++) {
    const c = l * hop;
    const f = c < n ? f0s[c] : 0;
    f0r[l] = f >= 40 && f <= 2000 ? f : 0;
  }
  // Pass 1: refine f0 from the harmonics' bin offsets.
  if (opts.refineF0) {
    for (let l = 0; l < nf; l++) {
      const f = f0r[l];
      if (!f) continue;
      const alpha = opts.warp ? clampSlope(slopeAt(f0s, l * hop, (P * sr) / f, sr), f, P) : 0;
      const a = analyseFrame(x, sr, l * hop, f, alpha, P, opts.maxHarmonicHz, true);
      if (Math.abs(a.epsilon) < 0.04) f0r[l] = f * (1 + a.epsilon);
    }
  }
  // Pass 2: chirp rate from the refined track, final analysis.
  for (let l = 0; l < nf; l++) {
    const f = f0r[l];
    if (!f) {
      frames.push({ voiced: false, f0: 0, alpha: 0, amp: EMPTY, phase: EMPTY, gain: EMPTY });
      continue;
    }
    let alpha = 0;
    if (opts.warp) {
      const fp = l > 0 ? f0r[l - 1] : 0;
      const fn = l + 1 < nf ? f0r[l + 1] : 0;
      const dt = hop / sr;
      alpha = fp && fn ? (fn - fp) / (2 * dt) : fp ? (f - fp) / dt : fn ? (fn - f) / dt : 0;
      alpha = clampSlope(alpha, f, P);
    }
    const a = analyseFrame(x, sr, l * hop, f, alpha, P, opts.maxHarmonicHz);
    const d = Pd < P ? analyseFrame(x, sr, l * hop, f, alpha, Pd, opts.maxHarmonicHz) : a;
    frames.push({ voiced: true, f0: f, alpha, amp: d.amp, phase: d.phase, gain: a.gain });
  }
  return { frames, hop };
}

/**
 * Fundamental phase per sample. Within voiced stretches: McAulay–Quatieri cubic
 * phase through the measured fundamental phases and frequencies; next to a
 * voiced frame on one side only, a straight line from that frame. `active`
 * marks samples within (or next to) a voiced frame.
 */
export function fundamentalPhase(frames: Frame[], hop: number, n: number, sr: number): { phi: Float64Array; active: Uint8Array } {
  const phi = new Float64Array(n);
  const active = new Uint8Array(n);
  let anchor = 0; // unwrapped phase at the left frame of the current voiced segment
  let inRun = false;
  for (let l = 0; l * hop < n; l++) {
    const s0 = l * hop;
    const s1 = Math.min(n, s0 + hop);
    const L = frames[l];
    const R = frames[l + 1];
    const vL = L.voiced;
    const vR = R !== undefined && R.voiced;
    if (vL) {
      if (!inRun) anchor = L.phase[0];
      inRun = true;
    } else {
      inRun = false;
    }
    const wL = vL ? (TWO_PI * L.f0) / sr : 0;
    if (vL && vR) {
      const wR = (TWO_PI * R.f0) / sr;
      const T = hop;
      const th0 = anchor;
      const th1 = R.phase[0];
      const Mm = Math.round(((th0 + wL * T - th1) + ((wR - wL) * T) / 2) / TWO_PI);
      const e = th1 + TWO_PI * Mm - th0 - wL * T;
      const a = (3 / (T * T)) * e - (wR - wL) / T;
      const b = (-2 / (T * T * T)) * e + (wR - wL) / (T * T);
      for (let s = s0; s < s1; s++) {
        const t = s - s0;
        phi[s] = th0 + wL * t + a * t * t + b * t * t * t;
        active[s] = 1;
      }
      anchor = th1 + TWO_PI * Mm;
    } else if (vL) {
      for (let s = s0; s < s1; s++) {
        phi[s] = anchor + wL * (s - s0);
        active[s] = 1;
      }
    } else if (vR) {
      const wR = (TWO_PI * R.f0) / sr;
      const sR = s0 + hop;
      for (let s = s0; s < s1; s++) {
        phi[s] = R.phase[0] - wR * (sR - s);
        active[s] = 1;
      }
    }
  }
  return { phi, active };
}

/** Per-frame harmonic parameters for synthesis (amplitude and phase relative to the fundamental). */
interface SynthFrame {
  amp: Float64Array;
  rel: Float64Array;
}

/**
 * Additive synthesis on per-sample fundamental phase `phi`: harmonic k is
 * a_k(n)·cos(k·phi(n) + ψ_k(n)), a and ψ linear between frame centres.
 */
function synthesise(sf: SynthFrame[], phi: Float64Array, active: Uint8Array, hop: number, n: number): Float64Array {
  const out = new Float64Array(n);
  for (let l = 0; l * hop < n; l++) {
    const A = sf[l];
    const B = sf[l + 1] ?? { amp: EMPTY, rel: EMPTY };
    const K = Math.max(A.amp.length, B.amp.length);
    if (K === 0) continue;
    const s0 = l * hop;
    const s1 = Math.min(n, s0 + hop);
    const a0 = new Float64Array(K);
    const da = new Float64Array(K);
    const er = new Float64Array(K);
    const ei = new Float64Array(K);
    const rr = new Float64Array(K);
    const ri = new Float64Array(K);
    for (let k = 0; k < K; k++) {
      const hasA = k < A.amp.length;
      const hasB = k < B.amp.length;
      const aA = hasA ? A.amp[k] : 0;
      const aB = hasB ? B.amp[k] : 0;
      const pA = hasA ? A.rel[k] : B.rel[k];
      const pB = hasB ? B.rel[k] : pA;
      const dp = princArg(pB - pA) / hop;
      a0[k] = aA;
      da[k] = (aB - aA) / hop;
      er[k] = Math.cos(pA);
      ei[k] = Math.sin(pA);
      rr[k] = Math.cos(dp);
      ri[k] = Math.sin(dp);
    }
    for (let s = s0; s < s1; s++) {
      const t = s - s0;
      const on = active[s] === 1;
      const zr = on ? Math.cos(phi[s]) : 1;
      const zi = on ? Math.sin(phi[s]) : 0;
      // e^{ik·phi} by recursion; each harmonic's e^{iψ_k} rotates one step per sample.
      let kr = 1;
      let ki = 0;
      let acc = 0;
      for (let k = 0; k < K; k++) {
        const nr = kr * zr - ki * zi;
        ki = kr * zi + ki * zr;
        kr = nr;
        const e0 = er[k];
        const e1 = ei[k];
        acc += (a0[k] + da[k] * t) * (kr * e0 - ki * e1);
        er[k] = e0 * rr[k] - e1 * ri[k];
        ei[k] = e0 * ri[k] + e1 * rr[k];
      }
      if (on) out[s] = acc;
    }
  }
  return out;
}

/** Log-amplitude harmonic envelope (linear in frequency) and its voicing gain at `hz`. */
export function envelopeAt(fr: Frame, hz: number): { logA: number; g: number } {
  const K = fr.amp.length;
  const pos = hz / fr.f0 - 1; // harmonic index (0-based, fractional)
  if (pos <= 0) return { logA: Math.log(fr.amp[0] + 1e-12), g: fr.gain[0] };
  if (pos >= K - 1) return { logA: Math.log(fr.amp[K - 1] + 1e-12), g: fr.gain[K - 1] };
  const i = Math.floor(pos);
  const u = pos - i;
  return {
    logA: (1 - u) * Math.log(fr.amp[i] + 1e-12) + u * Math.log(fr.amp[i + 1] + 1e-12),
    g: (1 - u) * fr.gain[i] + u * fr.gain[i + 1],
  };
}

/** Minimum-phase response of the frame's harmonic envelope on a grid of MP_SIZE/2 + 1 bins. */
function minimumPhase(fr: Frame, sr: number): Float64Array {
  const N = MP_SIZE;
  const re = new Float64Array(N);
  const im = new Float64Array(N);
  for (let b = 0; b <= N / 2; b++) re[b] = envelopeAt(fr, (b * sr) / N).logA;
  for (let b = 1; b < N / 2; b++) re[N - b] = re[b];
  const fft = getFFT(N);
  fft.inverse(re, im); // real cepstrum
  const qMax = Math.max(2, Math.min(N / 2 - 1, Math.floor((0.5 * sr) / fr.f0)));
  for (let q = 1; q < N; q++) {
    if (q < qMax) re[q] *= 2;
    else re[q] = 0;
    im[q] = 0;
  }
  im[0] = 0;
  fft.forward(re, im);
  const ph = new Float64Array(N / 2 + 1);
  for (let b = 0; b <= N / 2; b++) ph[b] = im[b];
  return ph;
}

function phaseAt(ph: Float64Array, hz: number, sr: number): number {
  const pos = Math.max(0, Math.min(ph.length - 1, (hz * MP_SIZE) / sr));
  const i = Math.min(ph.length - 2, Math.floor(pos));
  const u = pos - i;
  return (1 - u) * ph[i] + u * ph[i + 1];
}

type Resolved = Required<Omit<WhispOptions, 'f0Track'>>;

function withDefaults(opts: WhispOptions, sr: number): Resolved {
  return {
    hopSeconds: opts.hopSeconds ?? 0.005,
    periods: opts.periods ?? 8,
    phase: opts.phase ?? 'source',
    warp: opts.warp ?? true,
    refineF0: opts.refineF0 ?? true,
    residual: opts.residual ?? 'keep',
    detailPeriods: opts.detailPeriods ?? 8,
    maxHarmonicHz: Math.min(opts.maxHarmonicHz ?? 0.45 * sr, 0.49 * sr),
    loudnessCompensation: opts.loudnessCompensation ?? true,
    formantShift: opts.formantShift ?? 1,
  };
}

/** The harmonic part at the original pitch, from the analysed frames. */
function resynthesise(frames: Frame[], hop: number, n: number, sr: number) {
  const { phi, active } = fundamentalPhase(frames, hop, n, sr);
  const sf: SynthFrame[] = frames.map((fr) => {
    if (!fr.voiced) return { amp: EMPTY, rel: EMPTY };
    const K = fr.amp.length;
    const amp = new Float64Array(K);
    const rel = new Float64Array(K);
    for (let k = 0; k < K; k++) {
      amp[k] = fr.amp[k] * fr.gain[k];
      rel[k] = princArg(fr.phase[k] - (k + 1) * fr.phase[0]);
    }
    return { amp, rel };
  });
  return { phi, active, harmonic: synthesise(sf, phi, active, hop, n) };
}

/** Analysis, fundamental phase and the harmonic part at the original pitch. */
function model(x: Float32Array, sr: number, f0Track: F0Track, o: Resolved) {
  const { frames, hop } = analyse(x, sr, f0Track, o);
  return { frames, hop, ...resynthesise(frames, hop, x.length, sr) };
}

/**
 * Split a voice into WHiSP's harmonic part and the residual (breath,
 * consonants, and whatever the harmonic model missed); harmonic + residual =
 * input. `voiced[s]` is 1 where sample s lies within or next to a voiced frame.
 */
export function whispDecompose(
  input: Float32Array,
  sampleRate: number,
  opts: WhispOptions = {},
): { harmonic: Float32Array; residual: Float32Array; voiced: Uint8Array } {
  if (!opts.f0Track) throw new Error('whispDecompose: f0Track is required');
  const n = input.length;
  const harmonic = new Float32Array(n);
  const residual = new Float32Array(n);
  if (n === 0) return { harmonic, residual, voiced: new Uint8Array(0) };
  const m = model(input, sampleRate, opts.f0Track, withDefaults(opts, sampleRate));
  for (let s = 0; s < n; s++) {
    harmonic[s] = m.harmonic[s];
    residual[s] = input[s] - m.harmonic[s];
  }
  return { harmonic, residual, voiced: m.active };
}

/**
 * WHiSP pitch shift. `ratio` is a constant or a per-sample pitch curve
 * (frequency multipliers). Output length = input length.
 */
export function whispShift(input: Float32Array, sampleRate: number, ratio: number | Float32Array, opts: WhispOptions = {}): Float32Array {
  if (!opts.f0Track) throw new Error('whispShift: f0Track is required');
  const n = input.length;
  const sr = sampleRate;
  const o = withDefaults(opts, sr);
  if (n === 0) return new Float32Array(0);
  const rAt = typeof ratio === 'number' ? () => ratio : (s: number) => ratio[Math.min(ratio.length - 1, Math.max(0, s))];

  const { frames, hop, phi, active, harmonic: h } = model(input, sr, opts.f0Track, o);
  const res = new Float64Array(n);
  for (let s = 0; s < n; s++) res[s] = input[s] - h[s];

  // Shifted fundamental phase: the analysed phase increments × ratio.
  const phiS = new Float64Array(n);
  for (let s = 0; s < n; s++) {
    if (!active[s]) continue;
    if (s === 0 || !active[s - 1]) phiS[s] = phi[s];
    else phiS[s] = phiS[s - 1] + rAt(s - 1) * (phi[s] - phi[s - 1]);
  }

  // Shifted harmonic parameters per frame. Relative phases are kept apart as
  // (measured phase of the source harmonic) + (vocal-tract correction D) so the
  // correction, an estimate, can be smoothed over time without touching the
  // measured part (at ratio 1, D = 0 and the input is rebuilt exactly).
  const sfNew: SynthFrame[] = [];
  const corr: Float64Array[] = [];
  for (let l = 0; l < frames.length; l++) {
    const fr = frames[l];
    if (!fr.voiced) {
      sfNew.push({ amp: EMPTY, rel: EMPTY });
      corr.push(EMPTY);
      continue;
    }
    const r = rAt(Math.min(n - 1, l * hop));
    const f0n = fr.f0 * r;
    const K = fr.amp.length;
    const Kn = Math.max(0, Math.floor(o.maxHarmonicHz / f0n));
    const amp = new Float64Array(Kn);
    const rel = new Float64Array(Kn);
    const d = new Float64Array(Kn);
    const loud = o.loudnessCompensation ? Math.sqrt(r) : 1;
    const byNumber = o.phase !== 'nearest';
    const sf = o.phase === 'source-filter';
    const ph = sf ? minimumPhase(fr, sr) : EMPTY;
    for (let k = 1; k <= Kn; k++) {
      const hz = k * f0n;
      const e = envelopeAt(fr, o.formantShift === 1 ? hz : hz / o.formantShift);
      amp[k - 1] = Math.exp(e.logA) * e.g * loud;
      const near = Math.max(1, Math.min(K, Math.round(hz / fr.f0)));
      // 'source' / 'source-filter': harmonic k keeps the relative phase of
      // analysed harmonic k (the source phase follows the harmonic number);
      // beyond the analysed set, the harmonic nearest in frequency is used.
      // 'source-filter' adds the vocal-tract minimum phase moved from the old
      // frequency to the new one. 'nearest': the harmonic nearest in frequency.
      const ks = byNumber && k <= K ? k : near;
      rel[k - 1] = fr.phase[ks - 1] - ks * fr.phase[0];
      if (sf) d[k - 1] = phaseAt(ph, hz, sr) - phaseAt(ph, ks * fr.f0, sr);
    }
    sfNew.push({ amp, rel });
    corr.push(d);
  }
  // Smooth the vocal-tract correction over ±2 frames (triangular weights).
  const W = [1, 2, 3, 2, 1];
  for (let l = 0; o.phase === 'source-filter' && l < frames.length; l++) {
    const rel = sfNew[l].rel;
    for (let k = 0; k < rel.length; k++) {
      let num = 0;
      let den = 0;
      for (let j = -2; j <= 2; j++) {
        const c = corr[l + j];
        if (c === undefined || k >= c.length) continue;
        num += W[j + 2] * c[k];
        den += W[j + 2];
      }
      rel[k] = princArg(rel[k] + (den > 0 ? num / den : 0));
    }
  }
  const hNew = synthesise(sfNew, phiS, active, hop, n);

  // Residual: re-timed with the new periods where voiced, untouched elsewhere.
  let resOut: Float64Array = res;
  if (o.residual === 'pitch-sync') {
    const moved = retimeResidual(res, phi, phiS, active, n);
    resOut = new Float64Array(n);
    for (let s = 0; s < n; s++) {
      // Voicing weight: linear between frame flags (the harmonic amplitudes ramp the same way).
      const l = Math.floor(s / hop);
      const u = s / hop - l;
      const vA = frames[l].voiced ? 1 : 0;
      const vB = frames[l + 1]?.voiced ? 1 : 0;
      const v = (1 - u) * vA + u * vB;
      resOut[s] = v * moved[s] + (1 - v) * res[s];
    }
  }

  const out = new Float32Array(n);
  for (let s = 0; s < n; s++) out[s] = hNew[s] + resOut[s];
  return out;
}
