/**
 * shs.ts — subharmonic-summation pitch tracker after
 *   D. J. Hermes, "Measurement of pitch by subharmonic summation,"
 *   J. Acoust. Soc. Am. 83(1):257–264 (1988).
 * Independent implementation from the paper (Praat's "To Pitch (shs)" uses
 * the same parameters).
 *
 * Per frame (40 ms, Hann window, signal band-limited to maxFrequency):
 *   1. amplitude spectrum; keep only the main lobes of its peaks (bins more
 *      than two bins from a local maximum are zeroed) and smooth with a
 *      3-point Hann kernel;
 *   2. resample onto a log2 frequency axis (48 points per octave) and weight
 *      with the auditory sensitivity A(s) = 0.5 + atan(3·(s − log2 65))/π;
 *   3. H(s) = Σ_{n=1..N} hⁿ⁻¹ · P(s + log2 n), compression h = 0.84,
 *      N = 15 subharmonics;
 *   4. the maxima of H in [fmin, fmax] are the pitch candidates, refined by a
 *      parabola. A candidate's strength is its H relative to the frame's best,
 *      times the normalised cross-correlation of the frame with itself one
 *      candidate period later (SHS alone cannot tell noise from voice: the
 *      subharmonic sum of a noise spectrum is nearly as peaked), times a level
 *      factor that fades out frames more than `silenceDb` below the loudest.
 *      A Viterbi path (f0-path.ts) picks the track; the unvoiced candidate
 *      scores `voicingThreshold`.
 */

import { getFFT, hann, nextPowerOfTwo } from './fft.ts';
import { viterbiPath, type PathCosts, type PitchCandidate } from './f0-path.ts';
import { resampleRate } from './resample.ts';
import type { F0Track } from './yin.ts';

export interface ShsOptions extends PathCosts {
  /** Hz. Default 50. */
  fmin?: number;
  /** Hz. Default 1000. */
  fmax?: number;
  /** Frame hop, seconds. Default 0.005. */
  hopSeconds?: number;
  /** Highest spectral component used, Hz. Default 1250 (Hermes); raised to 1.25·fmax when needed. */
  maxFrequency?: number;
  /** Subharmonics summed. Default 15. */
  subharmonics?: number;
  /** Compression factor h. Default 0.84. */
  compression?: number;
  /** Frame level (dB re. the loudest frame) below which a frame is unvoiced. Default −40. */
  silenceDb?: number;
  /** Candidate strength below which unvoiced wins. Default 0.5. */
  voicingThreshold?: number;
}

const POINTS_PER_OCTAVE = 48;

export function shsPitch(x: Float32Array, sampleRate: number, opts: ShsOptions = {}): F0Track {
  const fmin = opts.fmin ?? 50;
  const fmax = opts.fmax ?? 1000;
  const maxF = Math.max(opts.maxFrequency ?? 1250, 1.25 * fmax);
  const N = opts.subharmonics ?? 15;
  const h = opts.compression ?? 0.84;
  const V = opts.voicingThreshold ?? 0.5;
  const silenceDb = opts.silenceDb ?? -40;
  const hopOut = Math.max(1, Math.round((opts.hopSeconds ?? 0.005) * sampleRate));

  // Band-limit by resampling to 2·maxF (rounded up to a whole rate).
  const sr = Math.min(sampleRate, Math.ceil(2 * maxF));
  const y = sr === sampleRate ? x : resampleRate(x, sampleRate, sr);
  const frameLen = Math.round(0.04 * sr);
  const nfft = nextPowerOfTwo(4 * frameLen);
  const fft = getFFT(nfft);
  const win = hann(frameLen, false);
  const half = nfft >> 1;
  const binHz = sr / nfft;

  // Log-frequency grid from fmin/2 (room for the parabola) to maxF.
  const sLo = Math.log2(fmin) - 1;
  const sHi = Math.log2(maxF);
  const K = Math.ceil((sHi - sLo) * POINTS_PER_OCTAVE) + 1;
  const sAt = (k: number) => sLo + k / POINTS_PER_OCTAVE;
  const weight = new Float64Array(K);
  for (let k = 0; k < K; k++) weight[k] = 0.5 + Math.atan(3 * (sAt(k) - Math.log2(65))) / Math.PI;
  const kMin = Math.ceil((Math.log2(fmin) - sLo) * POINTS_PER_OCTAVE);
  const kMax = Math.floor((Math.log2(fmax) - sLo) * POINTS_PER_OCTAVE);
  const shift = Array.from({ length: N }, (_, n) => Math.log2(n + 1) * POINTS_PER_OCTAVE);

  const nFrames = Math.floor(x.length / hopOut) + 1;
  const corrLen = Math.round(0.04 * sampleRate);
  const re = new Float64Array(nfft);
  const im = new Float64Array(nfft);
  const mag = new Float64Array(half + 1);
  const peaks = new Float64Array(half + 1);
  const P = new Float64Array(K);
  const H = new Float64Array(K);
  const levels = new Float64Array(nFrames);
  const spectra: { f: number; v: number }[][] = [];

  for (let fi = 0; fi < nFrames; fi++) {
    const centre = Math.round(((fi * hopOut) / sampleRate) * sr);
    re.fill(0);
    im.fill(0);
    let energy = 0;
    for (let i = 0; i < frameLen; i++) {
      const j = centre - (frameLen >> 1) + i;
      const v = j >= 0 && j < y.length ? y[j] : 0;
      energy += v * v;
      re[i] = v * win[i];
    }
    levels[fi] = energy / frameLen;
    fft.forward(re, im);
    for (let b = 0; b <= half; b++) mag[b] = Math.hypot(re[b], im[b]);
    // Keep peak lobes only, then smooth.
    peaks.fill(0);
    for (let b = 1; b < half; b++) {
      if (mag[b] > mag[b - 1] && mag[b] >= mag[b + 1]) {
        for (let d = -2; d <= 2; d++) if (b + d >= 0 && b + d <= half) peaks[b + d] = mag[b + d];
      }
    }
    for (let b = 1; b < half; b++) mag[b] = 0.25 * peaks[b - 1] + 0.5 * peaks[b] + 0.25 * peaks[b + 1];
    // Log-frequency spectrum.
    for (let k = 0; k < K; k++) {
      const pos = Math.pow(2, sAt(k)) / binHz;
      const b0 = Math.floor(pos);
      const t = pos - b0;
      P[k] = b0 + 1 <= half ? weight[k] * (mag[b0] * (1 - t) + mag[b0 + 1] * t) : 0;
    }
    // Subharmonic sum.
    let best = 0;
    for (let k = kMin; k <= kMax; k++) {
      let s = 0;
      let g = 1;
      for (let n = 0; n < N; n++) {
        const q = k + shift[n];
        const q0 = Math.floor(q);
        if (q0 + 1 >= K) break;
        s += g * (P[q0] + (q - q0) * (P[q0 + 1] - P[q0]));
        g *= h;
      }
      H[k] = s;
      if (s > best) best = s;
    }
    const cands: { f: number; v: number }[] = [];
    if (best > 0) {
      const frameStart = fi * hopOut - (corrLen >> 1);
      for (let k = kMin + 1; k < kMax; k++) {
        if (H[k] > H[k - 1] && H[k] >= H[k + 1] && H[k] > 0.3 * best) {
          const den = H[k - 1] - 2 * H[k] + H[k + 1];
          const d = den < 0 ? (0.5 * (H[k - 1] - H[k + 1])) / den : 0;
          const peak = H[k] - 0.25 * (H[k - 1] - H[k + 1]) * d;
          const f = Math.pow(2, sAt(k + d));
          cands.push({ f, v: (peak / best) * periodicity(x, frameStart, corrLen, Math.round(sampleRate / f)) });
        }
      }
    }
    spectra.push(cands);
  }

  const maxLevel = Math.max(...levels, 1e-20);
  const frames: PitchCandidate[][] = spectra.map((cands, fi) => {
    const db = 10 * Math.log10(levels[fi] / maxLevel + 1e-20);
    // Loud frames: candidate strength is its relative subharmonic sum; quiet ones lean unvoiced.
    const loud = Math.min(1, Math.max(0, (db - silenceDb) / 20));
    const out: PitchCandidate[] = [{ f: 0, strength: V }];
    for (const c of cands) out.push({ f: c.f, strength: c.v * loud });
    return out;
  });
  return viterbiPath(frames, hopOut, sampleRate, opts);
}

/** Normalised cross-correlation of x[start, start+len) with x[start+lag, start+lag+len), clamped to ≥ 0. */
function periodicity(x: Float32Array, start: number, len: number, lag: number): number {
  let xy = 0;
  let xx = 0;
  let yy = 0;
  const lo = Math.max(0, -start);
  const hi = Math.min(len, x.length - start - lag);
  for (let i = lo; i < hi; i++) {
    const a = x[start + i];
    const b = x[start + i + lag];
    xy += a * b;
    xx += a * a;
    yy += b * b;
  }
  return xx > 0 && yy > 0 ? Math.max(0, xy / Math.sqrt(xx * yy)) : 0;
}
