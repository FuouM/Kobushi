/**
 * hnm.ts — Harmonic + Noise Model pitch shifting.
 *
 * Model (Stylianou):
 *   Y. Stylianou, "Applying the harmonic plus noise model in concatenative
 *   speech synthesis," IEEE Trans. Speech and Audio Processing 9(1):21–29,
 *   2001; Y. Stylianou, J. Laroche and E. Moulines, "High-quality speech
 *   modification based on a harmonic + noise model," Proc. Eurospeech 1995.
 * Sinusoidal synthesis with cubic phase interpolation:
 *   R. J. McAulay and T. F. Quatieri, "Speech analysis/synthesis based on a
 *   sinusoidal representation," IEEE Trans. ASSP 34(4):744–754, 1986.
 * Independent implementation from the papers, simplified as follows.
 *
 * Analysis (frames every `hopSeconds`, f0 from the track):
 *   1. voiced frame: Hann window of `periods` pitch periods; each harmonic's
 *      amplitude and phase is the window-normalised projection of the frame
 *      onto e^{−iωk n} at k·f0 (Stylianou fits all harmonics jointly by least
 *      squares; with ≥ 4 periods the harmonic projections are nearly
 *      orthogonal, so they are taken one by one);
 *   2. maximum voiced frequency Fm: harmonics are scanned upward; harmonic k
 *      is voiced when the energy within ±1 window bin of k·f0 is at least
 *      `voicingRatio` (0.6) of the energy in its band [(k−½)f0, (k+½)f0]; Fm
 *      ends after two unvoiced harmonics in a row (on the real take Fm is
 *      1.5–7 kHz, median 4.7 kHz);
 *   3. harmonic part h(n): additive synthesis of the measured harmonics below
 *      Fm, phases from McAulay–Quatieri cubic interpolation of the measured
 *      fundamental phase (harmonic k uses k·Φ₁(n) plus its measured phase
 *      offset θ_k − k·θ₁), amplitudes interpolated linearly;
 *   4. noise part: r(n) = x(n) − h(n), kept as a waveform.
 * Pitch shift: the harmonic part is resynthesised at f0·ratio with Φ₁
 * integrated from the shifted f0, each new harmonic's amplitude read from the
 * frame's harmonic envelope (log-amplitude, linear in frequency) at its new
 * frequency (formants stay put), scaled by √ratio to keep the loudness (as
 * 'pv-formant'), and its phase offset taken from the nearest analysed
 * harmonic. Harmonics stay below Fm. In voiced stretches the noise part is
 * re-timed pitch-synchronously with the new periods (retime.ts; the role of
 * Stylianou's pitch-synchronous noise envelope), elsewhere added back
 * unchanged. Kept in place, its pulse bursts above Fm sat between the new
 * pulses and crackled.
 */

import { getFFT, hann, nextPowerOfTwo } from './fft.ts';
import { retimeResidual } from './retime.ts';
import type { F0Track } from './yin.ts';

export interface HnmOptions {
  /** Analysis hop, seconds. Default 0.005. */
  hopSeconds?: number;
  /** Analysis window length in pitch periods. Default 4. */
  periods?: number;
  /** Share of a harmonic band's energy within ±1 window bin of the harmonic needed to call it voiced. Default 0.6. */
  voicingRatio?: number;
  /** Upper limit for the maximum voiced frequency, Hz. Default 0.45·sampleRate. */
  maxVoicedFrequency?: number;
  /** f0 track (required). */
  f0Track?: F0Track;
  /** Unvoiced harmonics in a row that end the voiced band (fix Fm). Default 2. */
  voicingMisses?: number;
  /**
   * Formant shift as a frequency ratio: the new harmonics read the envelope
   * at f/formantShift (1.2 ≈ formants up 3 st). Default 1.
   */
  formantShift?: number;
  /** Gain on the (shifted) harmonic part. Default 1. */
  harmonicGain?: number;
  /** Gain on the noise part (breath, consonants, everything above Fm). Default 1; 0 gives a purely harmonic voice. */
  noiseGain?: number;
  /**
   * Phases of the new harmonics. 'measured' (default): each takes the phase
   * offset of the nearest analysed harmonic, keeping the pulse shape. 'zero':
   * all harmonics in phase (a sharper, buzzier pulse).
   */
  phase?: 'measured' | 'zero';
  /** Scale the harmonic amplitudes by √ratio so the loudness matches the input. Default true. */
  loudnessCompensation?: boolean;
  /**
   * Noise part in voiced stretches. 'pitch-sync' (default): re-timed with the
   * new periods (retime.ts), so the pulse bursts above the maximum voiced
   * frequency follow the new pulses. 'keep': added back unchanged, as in
   * Stylianou's model without its pitch-synchronous noise envelope.
   */
  residual?: 'pitch-sync' | 'keep';
}

export interface AnalysisConfig {
  periods: number;
  voicingRatio: number;
  maxVoicedFrequency: number;
  voicingMisses: number;
}

/** One analysed frame (exported for bench/gpu/harmonic.ts). */
export interface Frame {
  f0: number;
  /** Harmonic amplitudes / phases, k = 1..K (index k − 1); K = 0 when unvoiced. */
  amp: Float64Array;
  phase: Float64Array;
}

const TWO_PI = 2 * Math.PI;

/** One voiced frame's harmonics up to its maximum voiced frequency (exported for bench/gpu/check-harmonic.ts). */
export function analyse(x: Float32Array, sr: number, centre: number, f0: number, opts: AnalysisConfig): Frame {
  const len = Math.max(16, Math.round((opts.periods * sr) / f0)) | 1;
  const half = len >> 1;
  const w = hann(len, false);
  let wsum = 0;
  for (let i = 0; i < len; i++) wsum += w[i];
  const seg = new Float64Array(len);
  for (let i = 0; i < len; i++) {
    const j = centre - half + i;
    seg[i] = j >= 0 && j < x.length ? x[j] * w[i] : 0;
  }
  // Band energies from a zero-padded spectrum.
  const N = nextPowerOfTwo(len * 2);
  const re = new Float64Array(N);
  const im = new Float64Array(N);
  re.set(seg);
  getFFT(N).forward(re, im);
  const binHz = sr / N;
  const p = (b: number) => (b >= 0 && b <= N / 2 ? re[b] * re[b] + im[b] * im[b] : 0);
  // ±1 window bin, in FFT bins. The band [(k−½)f0, (k+½)f0] is ±2 window bins
  // wide (the window spans `periods` = 4 periods), so a harmonic puts nearly
  // all of its energy in the ±1 core and noise about half.
  const lobe = N / len;
  const fmCap = Math.min(opts.maxVoicedFrequency, 0.45 * sr);
  const kMax = Math.floor(fmCap / f0 - 0.5);
  let lastVoiced = 0;
  let misses = 0;
  for (let k = 1; k <= kMax; k++) {
    const c = (k * f0) / binHz;
    const b0 = Math.ceil(((k - 0.5) * f0) / binHz);
    const b1 = Math.floor(((k + 0.5) * f0) / binHz);
    let band = 0;
    let peak = 0;
    for (let b = b0; b <= b1; b++) {
      const e = p(b);
      band += e;
      if (Math.abs(b - c) <= lobe) peak += e;
    }
    if (band > 0 && peak >= opts.voicingRatio * band) {
      lastVoiced = k;
      misses = 0;
    } else if (++misses === opts.voicingMisses) {
      break;
    }
  }
  const K = lastVoiced;
  const amp = new Float64Array(K);
  const phase = new Float64Array(K);
  for (let k = 1; k <= K; k++) {
    const omega = (TWO_PI * k * f0) / sr;
    // e^{−iω(i − half)} by complex rotation (rounding drift is negligible over one window).
    const dr = Math.cos(omega);
    const di = -Math.sin(omega);
    let er = Math.cos(omega * half);
    let ei = Math.sin(omega * half);
    let cr = 0;
    let ci = 0;
    for (let i = 0; i < len; i++) {
      cr += seg[i] * er;
      ci += seg[i] * ei;
      const t = er * dr - ei * di;
      ei = er * di + ei * dr;
      er = t;
    }
    amp[k - 1] = (2 * Math.hypot(cr, ci)) / wsum;
    phase[k - 1] = Math.atan2(ci, cr);
  }
  return { f0, amp, phase };
}

/** Log-amplitude of the frame's harmonic envelope at frequency f (−∞ above the last harmonic). */
export function envelopeAt(fr: Frame, f: number): number {
  const K = fr.amp.length;
  if (K === 0) return -Infinity;
  const pos = f / fr.f0;
  if (pos > K + 0.5) return -Infinity;
  const la = (k: number) => Math.log(fr.amp[k - 1] + 1e-12);
  if (pos <= 1) return la(1);
  if (pos >= K) return la(K);
  const k = Math.floor(pos);
  const t = pos - k;
  return la(k) * (1 - t) + la(k + 1) * t;
}

const wrap = (a: number) => a - TWO_PI * Math.round(a / TWO_PI);

/**
 * Additive synthesis between frame centres c_i = i·hop. `phase1(i)` gives the
 * fundamental phase track for segment [c_i, c_{i+1}) via `fund`, harmonic k
 * amplitude/offset per frame via `params`.
 */
function synthesise(
  L: number,
  hop: number,
  nFrames: number,
  fund: (i: number, n: number) => number,
  params: (i: number) => { amp: Float64Array; offset: Float64Array },
): Float64Array {
  const y = new Float64Array(L);
  // Per-harmonic state for one frame: amplitude ramp and the rotating phasor
  // e^{i(o0 + dO·t)}, advanced by e^{i·dO/hop} each sample.
  let cap = 0;
  let a0 = new Float64Array(0);
  let da = new Float64Array(0);
  let cr = new Float64Array(0);
  let ci = new Float64Array(0);
  let rr = new Float64Array(0);
  let ri = new Float64Array(0);
  let cur = params(0);
  for (let i = 0; i + 1 < nFrames; i++) {
    const next = params(i + 1);
    const K = Math.max(cur.amp.length, next.amp.length);
    const start = i * hop;
    const end = Math.min(L, start + hop);
    if (K > cap) {
      cap = K;
      a0 = new Float64Array(K);
      da = new Float64Array(K);
      cr = new Float64Array(K);
      ci = new Float64Array(K);
      rr = new Float64Array(K);
      ri = new Float64Array(K);
    }
    let kMax = 0;
    for (let k = 1; k <= K; k++) {
      const A0 = k <= cur.amp.length ? cur.amp[k - 1] : 0;
      const A1 = k <= next.amp.length ? next.amp[k - 1] : 0;
      const o0 = k <= cur.offset.length ? cur.offset[k - 1] : k <= next.offset.length ? next.offset[k - 1] : 0;
      const o1 = k <= next.offset.length ? next.offset[k - 1] : o0;
      const dO = wrap(o1 - o0);
      a0[k - 1] = A0;
      da[k - 1] = (A1 - A0) / hop;
      cr[k - 1] = Math.cos(o0);
      ci[k - 1] = Math.sin(o0);
      rr[k - 1] = Math.cos(dO / hop);
      ri[k - 1] = Math.sin(dO / hop);
      if (A0 !== 0 || A1 !== 0) kMax = k;
    }
    if (kMax === 0) {
      cur = next;
      continue;
    }
    for (let n = start; n < end; n++) {
      const t = n - start;
      const phi = fund(i, t);
      // cos(kφ + θk) summed over k, with e^{ikφ} by repeated rotation.
      const c1 = Math.cos(phi);
      const s1 = Math.sin(phi);
      let ck = c1;
      let sk = s1;
      let acc = 0;
      for (let k = 0; k < kMax; k++) {
        const amp = a0[k] + da[k] * t;
        acc += amp * (ck * cr[k] - sk * ci[k]);
        const c = ck * c1 - sk * s1;
        sk = sk * c1 + ck * s1;
        ck = c;
        const r = cr[k] * rr[k] - ci[k] * ri[k];
        ci[k] = ci[k] * rr[k] + cr[k] * ri[k];
        cr[k] = r;
      }
      y[n] += acc;
    }
    cur = next;
  }
  return y;
}

export function hnmShift(x: Float32Array, sampleRate: number, ratio: number | Float32Array, opts: HnmOptions = {}): Float32Array {
  const L = x.length;
  if (typeof ratio !== 'number' && ratio.length !== L) throw new Error('ratio curve must match input length');
  if (!opts.f0Track) throw new Error('hnm: an f0 track is required');
  const track = opts.f0Track;
  const cfg = {
    hopSeconds: opts.hopSeconds ?? 0.005,
    periods: opts.periods ?? 4,
    voicingRatio: opts.voicingRatio ?? 0.6,
    maxVoicedFrequency: opts.maxVoicedFrequency ?? 0.45 * sampleRate,
    voicingMisses: Math.max(1, Math.round(opts.voicingMisses ?? 2)),
  };
  const formantShift = opts.formantShift ?? 1;
  const harmonicGain = opts.harmonicGain ?? 1;
  const noiseGain = opts.noiseGain ?? 1;
  const zeroPhase = opts.phase === 'zero';
  const loudness = opts.loudnessCompensation ?? true;
  const hop = Math.max(1, Math.round(cfg.hopSeconds * sampleRate));
  const nFrames = Math.ceil(L / hop) + 1;
  const empty = new Float64Array(0);
  const frames: Frame[] = [];
  for (let i = 0; i < nFrames; i++) {
    const c = i * hop;
    const ti = Math.min(track.f0.length - 1, Math.round(c / track.hop));
    const f0 = track.f0[ti];
    frames.push(track.voiced[ti] && f0 > 0 ? analyse(x, sampleRate, c, f0, cfg) : { f0: f0 > 0 ? f0 : 100, amp: empty, phase: empty });
  }

  // Harmonic part at the original pitch: cubic phase interpolation of θ₁.
  const theta1 = (fr: Frame) => (fr.phase.length ? fr.phase[0] : 0);
  const cubic: { a: number; b: number; th: number; w: number }[] = [];
  for (let i = 0; i + 1 < nFrames; i++) {
    const f0 = frames[i];
    const f1 = frames[i + 1];
    const w0 = (TWO_PI * f0.f0) / sampleRate;
    const w1 = (TWO_PI * f1.f0) / sampleRate;
    const th0 = theta1(f0);
    const th1 = theta1(f1);
    const T = hop;
    const M = Math.round((th0 + w0 * T - th1 + ((w1 - w0) * T) / 2) / TWO_PI);
    const d = th1 - th0 - w0 * T + TWO_PI * M;
    cubic.push({ a: (3 / (T * T)) * d - (w1 - w0) / T, b: (-2 / (T * T * T)) * d + (w1 - w0) / (T * T), th: th0, w: w0 });
  }
  const offsets = frames.map((fr) => {
    const o = new Float64Array(fr.amp.length);
    for (let k = 1; k <= o.length; k++) o[k - 1] = wrap(fr.phase[k - 1] - k * fr.phase[0]);
    return o;
  });
  const h = synthesise(
    L,
    hop,
    nFrames,
    (i, t) => {
      const c = cubic[i];
      return c.th + c.w * t + c.a * t * t + c.b * t * t * t;
    },
    (i) => ({ amp: frames[i].amp, offset: offsets[i] }),
  );
  let noise: Float64Array = new Float64Array(L);
  for (let n = 0; n < L; n++) noise[n] = x[n] - h[n];

  // Shifted harmonic part: Φ₁ integrated from f0·ratio (linear within a segment).
  const ratioAt = (n: number) => (typeof ratio === 'number' ? ratio : ratio[Math.max(0, Math.min(L - 1, n))]);
  const fShift = frames.map((fr, i) => fr.f0 * ratioAt(i * hop));
  const startPhase = new Float64Array(nFrames);
  for (let i = 1; i < nFrames; i++) startPhase[i] = startPhase[i - 1] + (Math.PI * hop * (fShift[i - 1] + fShift[i])) / sampleRate;
  const shiftedParams = (i: number) => {
    const fr = frames[i];
    if (fr.amp.length === 0) return { amp: empty, offset: empty };
    const f1 = fShift[i];
    const fm = (fr.amp.length + 0.5) * fr.f0;
    const K = Math.floor(fm / f1 - 0.5);
    const amp = new Float64Array(Math.max(0, K));
    const offset = new Float64Array(amp.length);
    const gain = loudness ? Math.sqrt(f1 / fr.f0) : 1;
    for (let k = 1; k <= amp.length; k++) {
      const e = envelopeAt(fr, formantShift === 1 ? k * f1 : (k * f1) / formantShift);
      amp[k - 1] = Number.isFinite(e) ? Math.exp(e) * gain : 0;
      const src = Math.min(fr.amp.length, Math.max(1, Math.round((k * f1) / fr.f0)));
      offset[k - 1] = zeroPhase ? 0 : offsets[i][src - 1];
    }
    return { amp, offset };
  };
  const hs = synthesise(
    L,
    hop,
    nFrames,
    (i, t) => {
      const w0 = (TWO_PI * fShift[i]) / sampleRate;
      const w1 = (TWO_PI * fShift[i + 1]) / sampleRate;
      return startPhase[i] + w0 * t + ((w1 - w0) * t * t) / (2 * hop);
    },
    shiftedParams,
  );
  if ((opts.residual ?? 'pitch-sync') === 'pitch-sync') {
    // Fundamental phases per sample, unwrapped, where both frames of a
    // segment are voiced: the original one from the cubic segments, the
    // shifted one as synthesised.
    const phiA = new Float64Array(L);
    const phiS = new Float64Array(L);
    const active = new Uint8Array(L);
    let anchor = 0;
    for (let i = 0; i + 1 < nFrames; i++) {
      const start = i * hop;
      const end = Math.min(L, start + hop);
      if (frames[i].amp.length === 0 || frames[i + 1].amp.length === 0) continue;
      if (i === 0 || frames[i - 1].amp.length === 0) anchor = cubic[i].th;
      const c = cubic[i];
      const w0 = (TWO_PI * fShift[i]) / sampleRate;
      const w1 = (TWO_PI * fShift[i + 1]) / sampleRate;
      for (let n = start; n < end; n++) {
        const t = n - start;
        phiA[n] = anchor + c.w * t + c.a * t * t + c.b * t * t * t;
        phiS[n] = startPhase[i] + w0 * t + ((w1 - w0) * t * t) / (2 * hop);
        active[n] = 1;
      }
      anchor += c.w * hop + c.a * hop * hop + c.b * hop * hop * hop;
    }
    const moved = retimeResidual(noise, phiA, phiS, active, L);
    // Voicing weight, linear between frame flags (as the harmonic amplitudes).
    for (let n = 0; n < L; n++) {
      const i = Math.floor(n / hop);
      const u = n / hop - i;
      const v = (1 - u) * (frames[i].amp.length > 0 ? 1 : 0) + u * ((frames[i + 1]?.amp.length ?? 0) > 0 ? 1 : 0);
      moved[n] = v * moved[n] + (1 - v) * noise[n];
    }
    noise = moved;
  }
  const y = new Float32Array(L);
  if (harmonicGain === 1 && noiseGain === 1) for (let n = 0; n < L; n++) y[n] = hs[n] + noise[n];
  else for (let n = 0; n < L; n++) y[n] = harmonicGain * hs[n] + noiseGain * noise[n];
  return y;
}
