/**
 * bench/metrics.ts — objective metrics for pitch shifting, dependency-free.
 *
 * f0 accuracy (median cents, gross pitch error, V/UV error) follows the usual
 * pitch-tracking measures (e.g. as reported by Ellinas et al. 2025 and Liu &
 * Akama 2026). The round-trip test (shift up, shift back, compare with the
 * original) is the self-supervised set-up Liu & Akama 2026 use to build
 * training pairs; here it gives a reference-free quality score. The
 * harmonics-to-noise ratio (Boersma 1993) measures roughness: jittery
 * overlap-add lowers it.
 */

import { yin, smoothF0, type F0Track } from '../src/yin.ts';
import { rfft, hann, getFFT, nextPowerOfTwo } from '../src/fft.ts';

const LOG10 = Math.log(10);

/** The f0 range the outputs are measured over, Hz: the ceiling holds a 1 kHz voice shifted up an octave. */
export const F0_RANGE = { fmin: 40, fmax: 2000 };

export function f0Track(x: Float32Array, sampleRate: number, range: { fmin: number; fmax: number } = F0_RANGE): F0Track {
  return smoothF0(yin(x, sampleRate, range));
}

/** Resample a per-sample reference f0 (0 = unvoiced) onto a YIN frame grid. */
export function referenceToTrack(ref: Float32Array, like: F0Track): F0Track {
  const n = like.f0.length;
  const f0 = new Float32Array(n);
  const voiced = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const s = Math.min(ref.length - 1, i * like.hop);
    f0[i] = ref[s];
    voiced[i] = ref[s] > 0 ? 1 : 0;
  }
  return { f0, voiced, aperiodicity: new Float32Array(n), hop: like.hop, sampleRate: like.sampleRate };
}

export interface F0Scores {
  medianAbsCents: number;
  grossPitchErrorPct: number;
  vuvErrorPct: number;
}

/** Compare the output f0 with the expected one (input f0 × ratio). */
export function f0Scores(expectedIn: F0Track, out: F0Track, ratio: number): F0Scores {
  const n = Math.min(expectedIn.f0.length, out.f0.length);
  const cents: number[] = [];
  let vuvErr = 0;
  let gross = 0;
  for (let i = 0; i < n; i++) {
    const a = expectedIn.voiced[i] === 1;
    const b = out.voiced[i] === 1;
    if (a !== b) vuvErr++;
    if (a && b && expectedIn.f0[i] > 0 && out.f0[i] > 0) {
      const c = 1200 * Math.log2(out.f0[i] / (expectedIn.f0[i] * ratio));
      cents.push(Math.abs(c));
      if (Math.abs(c) > 50) gross++;
    }
  }
  cents.sort((x, y) => x - y);
  const median = cents.length ? cents[Math.floor(cents.length / 2)] : NaN;
  return {
    medianAbsCents: median,
    grossPitchErrorPct: cents.length ? (100 * gross) / cents.length : NaN,
    vuvErrorPct: n ? (100 * vuvErr) / n : NaN,
  };
}

interface Frames {
  /** Power spectra in dB, one Float64Array of size/2+1 per frame. */
  db: Float64Array[];
  energy: number[];
}

function powerFrames(x: Float32Array, size: number, hop: number): Frames {
  const w = hann(size);
  const db: Float64Array[] = [];
  const energy: number[] = [];
  const frame = new Float64Array(size);
  for (let start = 0; start + size <= x.length; start += hop) {
    let e = 0;
    for (let i = 0; i < size; i++) {
      frame[i] = x[start + i] * w[i];
      e += frame[i] * frame[i];
    }
    const { re, im } = rfft(frame, size);
    const half = size / 2 + 1;
    const d = new Float64Array(half);
    for (let k = 0; k < half; k++) d[k] = (10 * Math.log(re[k] * re[k] + im[k] * im[k] + 1e-12)) / LOG10;
    db.push(d);
    energy.push(e);
  }
  return { db, energy };
}

/** Frame length and hop of the spectral distances, samples. */
export const POWER_FRAME = 2048;
export const POWER_HOP = 512;

/**
 * The mean of `perFrame` over the active frames: those whose reference
 * `energy` is within 50 dB of the loudest frame's (NaN when there is none).
 * The last step of the spectral distances, shared with the GPU path
 * (bench/gpu/dsp.ts).
 */
export function meanOverActive(perFrame: ArrayLike<number>, energy: ArrayLike<number>): number {
  let max = 1e-20;
  for (let f = 0; f < energy.length; f++) max = Math.max(max, energy[f]);
  let sum = 0;
  let count = 0;
  for (let f = 0; f < perFrame.length; f++) {
    if (!(energy[f] > max * 1e-5)) continue;
    sum += perFrame[f];
    count++;
  }
  return count ? sum / count : NaN;
}

/** Mean per-frame RMS difference of dB spectra up to `maxHz`. */
function lsdFromDb(a: Frames, b: Frames, sampleRate: number, size: number, maxHz: number): number {
  const n = Math.min(a.db.length, b.db.length);
  const kMax = Math.min(size / 2, Math.floor((maxHz * size) / sampleRate));
  const perFrame = new Float64Array(n);
  for (let f = 0; f < n; f++) {
    let s = 0;
    for (let k = 1; k <= kMax; k++) {
      const d = a.db[f][k] - b.db[f][k];
      s += d * d;
    }
    perFrame[f] = Math.sqrt(s / kMax);
  }
  return meanOverActive(perFrame, a.energy);
}

/** Log-spectral distance (dB), 2048-point frames, up to `maxHz`. */
export function logSpectralDistance(ref: Float32Array, est: Float32Array, sampleRate: number, maxHz = 8000): number {
  const size = POWER_FRAME;
  return lsdFromDb(powerFrames(ref, size, POWER_HOP), powerFrames(est, size, POWER_HOP), sampleRate, size, maxHz);
}

/** Replace each frame's dB spectrum by its cepstrally smoothed envelope. */
function liftered(fr: Frames, size: number, sampleRate: number, lifterSeconds: number): Frames {
  const n0 = Math.max(4, Math.floor(lifterSeconds * sampleRate));
  const half = size / 2 + 1;
  const db = fr.db.map((d) => {
    // real cepstrum of the dB spectrum (even, so a real FFT of the mirrored log spectrum)
    const full = new Float64Array(size);
    for (let k = 0; k < half; k++) full[k] = d[k];
    for (let k = 1; k < size / 2; k++) full[size - k] = d[k];
    const c = rfft(full, size);
    for (let q = n0; q <= size - n0; q++) {
      c.re[q] = 0;
      c.im[q] = 0;
    }
    const back = rfft(c.re, size); // forward FFT of an even real sequence = size × inverse
    const out = new Float64Array(half);
    for (let k = 0; k < half; k++) out[k] = back.re[k] / size;
    return out;
  });
  return { db, energy: fr.energy };
}

/**
 * Envelope distance: LSD between cepstrally smoothed spectra (1.5 ms lifter,
 * i.e. detail finer than ~670 Hz is removed), 0–5 kHz. Measures how far the
 * formant envelope moved; the pitch itself is smoothed away.
 */
export function envelopeDistance(ref: Float32Array, est: Float32Array, sampleRate: number): number {
  const size = POWER_FRAME;
  const a = liftered(powerFrames(ref, size, POWER_HOP), size, sampleRate, 0.0015);
  const b = liftered(powerFrames(est, size, POWER_HOP), size, sampleRate, 0.0015);
  return lsdFromDb(a, b, sampleRate, size, 5000);
}

/**
 * Harmonic-band distance (dB) against a reference whose f0 is known per
 * sample. Each 2048-point frame is cut into bands [(k − ½)·f0, (k + ½)·f0),
 * one per harmonic up to `maxHz`; the score is the RMS difference of the band
 * energies in dB over the reference's audible bands (within `rangeDb` of the
 * frame's strongest), averaged over voiced frames, after removing one gain
 * for the whole clip (the mean difference), so absolute level does not count
 * but level changes over time do. Unlike `logSpectralDistance`, which
 * weighs every bin's dB equally, the depth of the valleys between harmonics
 * (70 dB down and inaudible) has no effect here.
 */
export function harmonicBandDistance(ref: Float32Array, est: Float32Array, refF0: Float32Array, sampleRate: number, maxHz = 8000, rangeDb = 50): number {
  const size = 2048;
  const hop = 512;
  const w = hann(size);
  const frame = new Float64Array(size);
  const power = (x: Float32Array, start: number): Float64Array => {
    for (let i = 0; i < size; i++) frame[i] = x[start + i] * w[i];
    const { re, im } = rfft(frame, size);
    const p = new Float64Array(size / 2 + 1);
    for (let k = 0; k < p.length; k++) p[k] = re[k] * re[k] + im[k] * im[k];
    return p;
  };
  const diffs: number[][] = [];
  let sum = 0;
  let count = 0;
  for (let start = 0; start + size <= Math.min(ref.length, est.length); start += hop) {
    const f0 = refF0[start + size / 2];
    // Voiced across the whole frame only.
    if (!(f0 > 0) || !(refF0[start] > 0) || !(refF0[start + size - 1] > 0)) continue;
    const pr = power(ref, start);
    const pe = power(est, start);
    const binsPerHarmonic = (f0 * size) / sampleRate;
    const K = Math.floor(maxHz / f0);
    const er = new Float64Array(K);
    const ee = new Float64Array(K);
    let top = 0;
    for (let k = 1; k <= K; k++) {
      const b0 = Math.max(1, Math.round((k - 0.5) * binsPerHarmonic));
      const b1 = Math.min(size / 2, Math.round((k + 0.5) * binsPerHarmonic));
      for (let b = b0; b < b1; b++) {
        er[k - 1] += pr[b];
        ee[k - 1] += pe[b];
      }
      top = Math.max(top, er[k - 1]);
    }
    const floor = top * Math.pow(10, -rangeDb / 10);
    const d: number[] = [];
    for (let k = 0; k < K; k++) {
      if (er[k] < floor) continue;
      const v = 10 * Math.log10((ee[k] + 1e-30) / (er[k] + 1e-30));
      d.push(v);
      sum += v;
      count++;
    }
    if (d.length) diffs.push(d);
  }
  if (!count) return NaN;
  const gain = sum / count;
  let total = 0;
  for (const d of diffs) {
    let s = 0;
    for (const v of d) s += (v - gain) * (v - gain);
    total += Math.sqrt(s / d.length);
  }
  return total / diffs.length;
}

/** Scale-invariant SDR (Le Roux et al. 2019), dB. */
export function siSdr(ref: Float32Array, est: Float32Array): number {
  const n = Math.min(ref.length, est.length);
  let dot = 0;
  let rr = 0;
  for (let i = 0; i < n; i++) {
    dot += ref[i] * est[i];
    rr += ref[i] * ref[i];
  }
  const a = rr > 0 ? dot / rr : 0;
  let s = 0;
  let e = 0;
  for (let i = 0; i < n; i++) {
    const t = a * ref[i];
    const d = est[i] - t;
    s += t * t;
    e += d * d;
  }
  return (10 * Math.log(s / (e + 1e-20) + 1e-20)) / LOG10;
}

export function peakAbs(x: Float32Array): number {
  let p = 0;
  for (let i = 0; i < x.length; i++) p = Math.max(p, Math.abs(x[i]));
  return p;
}

/** Pad with zeros or truncate so later metrics can still run on a wrong-length output. */
export function fitLength(x: Float32Array, n: number): Float32Array {
  if (x.length === n) return x;
  const y = new Float32Array(n);
  y.set(x.subarray(0, Math.min(n, x.length)));
  return y;
}

/**
 * Median harmonics-to-noise ratio (dB) over 40 ms frames, from the peak of the
 * normalised autocorrelation in the 70–800 Hz lag range (Boersma 1993's HNR
 * without the window correction). Frames that are silent or not periodic
 * (peak < 0.5) are skipped. Jittery overlap-add (grains placed off their
 * period) lowers it; a clean shifter stays near the input's value. The lagged
 * products Σ x[s+i]·x[s+i+l] come from one FFT cross-correlation per frame.
 */
export function harmonicsToNoise(x: Float32Array, sr: number): number {
  const { width: N, lo, hi, step } = hnrLayout(sr);
  const M = nextPowerOfTwo(N + hi + 1);
  const fft = getFFT(M);
  const aRe = new Float64Array(M);
  const aIm = new Float64Array(M);
  const bRe = new Float64Array(M);
  const bIm = new Float64Array(M);
  const cumE = new Float64Array(N + hi + 2);
  const peaks: number[] = [];
  const energies: number[] = [];
  for (let s = 0; s + N + hi < x.length; s += step) {
    let e0 = 0;
    for (let i = 0; i < N; i++) e0 += x[s + i] * x[s + i];
    if (e0 / N < 1e-4) continue;
    aRe.fill(0);
    aIm.fill(0);
    bRe.fill(0);
    bIm.fill(0);
    for (let i = 0; i < N; i++) aRe[i] = x[s + i];
    for (let i = 0; i <= N + hi; i++) {
      bRe[i] = x[s + i];
      cumE[i + 1] = cumE[i] + x[s + i] * x[s + i];
    }
    fft.forward(aRe, aIm);
    fft.forward(bRe, bIm);
    for (let k = 0; k < M; k++) {
      // conj(A) · B
      const re = aRe[k] * bRe[k] + aIm[k] * bIm[k];
      bIm[k] = aRe[k] * bIm[k] - aIm[k] * bRe[k];
      bRe[k] = re;
    }
    fft.inverse(bRe, bIm);
    let best = 0;
    for (let l = lo; l <= hi; l++) {
      const e1 = cumE[l + N] - cumE[l];
      const r = bRe[l] / Math.sqrt(e0 * e1 + 1e-30);
      if (r > best) best = r;
    }
    peaks.push(best);
    energies.push(e0);
  }
  return hnrFromPeaks(peaks, energies, sr);
}

/**
 * Frame layout of `harmonicsToNoise`, samples: 40 ms frames every 10 ms, lags
 * `lo`..`hi` (800 down to 70 Hz); a frame and its longest lag take `segment`.
 */
export function hnrLayout(sr: number): { width: number; lo: number; hi: number; step: number; segment: number } {
  const width = Math.round(0.04 * sr);
  const hi = Math.round(sr / 70);
  return { width, lo: Math.round(sr / 800), hi, step: Math.round(0.01 * sr), segment: width + hi + 1 };
}

/**
 * The last step of `harmonicsToNoise`, shared with the GPU path
 * (bench/gpu/dsp.ts): from each 40 ms frame's peak normalised autocorrelation
 * and energy, skip silent (mean square < 1e-4) and non-periodic (peak ≤ 0.5)
 * frames and return the median HNR in dB (NaN when none is left).
 */
export function hnrFromPeaks(peak: ArrayLike<number>, energy: ArrayLike<number>, sr: number): number {
  const N = hnrLayout(sr).width;
  const vals: number[] = [];
  for (let i = 0; i < peak.length; i++) {
    if (energy[i] / N < 1e-4 || !(peak[i] > 0.5)) continue;
    vals.push(10 * Math.log10(peak[i] / Math.max(1e-9, 1 - peak[i])));
  }
  vals.sort((a, b) => a - b);
  return vals.length ? vals[vals.length >> 1] : NaN;
}
