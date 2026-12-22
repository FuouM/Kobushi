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
import { withArena, type Arena, type Block32 } from './wasm/signal.ts';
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

/** The sizes and grids `shsPitch` works on for a sample rate and options. */
export interface ShsGrid {
  fmin: number;
  fmax: number;
  /** Rate the signal is band-limited to, Hz. */
  rate: number;
  /** Analysis frame at `rate`, samples, and its FFT size. */
  frameLen: number;
  nfft: number;
  /** Points of the log2-frequency axis, which starts at `sLo` (log2 Hz). */
  K: number;
  sLo: number;
  /** First and last axis points of the candidate range [fmin, fmax]. */
  kMin: number;
  kMax: number;
  /** Frame hop and periodicity window at the input rate, samples. */
  hop: number;
  corrLen: number;
}

export function shsGrid(sampleRate: number, opts: ShsOptions = {}): ShsGrid {
  const fmin = opts.fmin ?? 50;
  const fmax = opts.fmax ?? 1000;
  const maxF = Math.max(opts.maxFrequency ?? 1250, 1.25 * fmax);
  // Band-limit by resampling to 2·maxF (rounded up to a whole rate).
  const rate = Math.min(sampleRate, Math.ceil(2 * maxF));
  const frameLen = Math.round(0.04 * rate);
  // Log-frequency grid from fmin/2 (room for the parabola) to maxF.
  const sLo = Math.log2(fmin) - 1;
  return {
    fmin,
    fmax,
    rate,
    frameLen,
    nfft: nextPowerOfTwo(4 * frameLen),
    K: Math.ceil((Math.log2(maxF) - sLo) * POINTS_PER_OCTAVE) + 1,
    sLo,
    kMin: Math.ceil((Math.log2(fmin) - sLo) * POINTS_PER_OCTAVE),
    kMax: Math.floor((Math.log2(fmax) - sLo) * POINTS_PER_OCTAVE),
    hop: Math.max(1, Math.round((opts.hopSeconds ?? 0.005) * sampleRate)),
    corrLen: Math.round(0.04 * sampleRate),
  };
}

/** A pitch candidate of one frame: frequency and strength before the level weighting. */
export interface ShsCandidate {
  f: number;
  v: number;
}

/**
 * The last step of `shsPitch`, shared with the GPU path (bench/gpu/dsp.ts):
 * weight each frame's candidates by its level (mean square, relative to the
 * loudest frame) and pick the track with the Viterbi path.
 */
export function shsTrack(candidates: ShsCandidate[][], levels: ArrayLike<number>, hop: number, sampleRate: number, opts: ShsOptions = {}): F0Track {
  const V = opts.voicingThreshold ?? 0.5;
  const silenceDb = opts.silenceDb ?? -40;
  let maxLevel = 1e-20;
  for (let i = 0; i < levels.length; i++) maxLevel = Math.max(maxLevel, levels[i]);
  const frames: PitchCandidate[][] = candidates.map((cands, fi) => {
    const db = 10 * Math.log10(levels[fi] / maxLevel + 1e-20);
    // Loud frames: candidate strength is its relative subharmonic sum; quiet ones lean unvoiced.
    const loud = Math.min(1, Math.max(0, (db - silenceDb) / 20));
    const out: PitchCandidate[] = [{ f: 0, strength: V }];
    for (const c of cands) out.push({ f: c.f, strength: c.v * loud });
    return out;
  });
  return viterbiPath(frames, hop, sampleRate, opts);
}

export function shsPitch(x: Float32Array, sampleRate: number, opts: ShsOptions = {}): F0Track {
  const { candidates, levels, hop } = shsCandidates(x, sampleRate, opts);
  return shsTrack(candidates, levels, hop, sampleRate, opts);
}

/** A candidate with its subharmonic sum relative to the frame's best (`v` is that times the periodicity). */
export interface ShsScored extends ShsCandidate {
  h: number;
}

/** Steps 1 to 4 without the path: every frame's candidates and its level (mean square). */
export function shsCandidates(x: Float32Array, sampleRate: number, opts: ShsOptions = {}): { candidates: ShsScored[][]; levels: Float64Array; hop: number } {
  return withArena((m) => candidatesIn(m, x, sampleRate, opts));
}

function candidatesIn(m: Arena, x: Float32Array, sampleRate: number, opts: ShsOptions): { candidates: ShsScored[][]; levels: Float64Array; hop: number } {
  const N = opts.subharmonics ?? 15;
  const h = opts.compression ?? 0.84;
  const grid = shsGrid(sampleRate, opts);
  const { rate: sr, frameLen, nfft, K, sLo, kMin, kMax, hop: hopOut, corrLen } = grid;
  const y = sr === sampleRate ? x : resampleRate(x, sampleRate, sr);
  const loaded = m.f32(x);
  const fft = getFFT(nfft);
  const win = hann(frameLen, false);
  const half = nfft >> 1;
  const sAt = (k: number) => sLo + k / POINTS_PER_OCTAVE;
  const sum = subharmonicSummer(grid, N, h);

  const nFrames = Math.floor(x.length / hopOut) + 1;
  const re = new Float64Array(nfft);
  const im = new Float64Array(nfft);
  const mag = new Float64Array(half + 1);
  const peaks = new Float64Array(half + 1);
  const H = new Float64Array(K);
  const levels = new Float64Array(nFrames);
  const candidates: ShsScored[][] = [];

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
    for (let b = 0; b <= half; b++) mag[b] = Math.sqrt(re[b] * re[b] + im[b] * im[b]);
    // Keep peak lobes only, then smooth.
    peaks.fill(0);
    for (let b = 1; b < half; b++) {
      if (mag[b] > mag[b - 1] && mag[b] >= mag[b + 1]) {
        for (let d = -2; d <= 2; d++) if (b + d >= 0 && b + d <= half) peaks[b + d] = mag[b + d];
      }
    }
    for (let b = 1; b < half; b++) mag[b] = 0.25 * peaks[b - 1] + 0.5 * peaks[b] + 0.25 * peaks[b + 1];
    const best = sum(mag, H);
    const cands: ShsScored[] = [];
    if (best > 0) {
      const frameStart = fi * hopOut - (corrLen >> 1);
      for (let k = kMin + 1; k < kMax; k++) {
        if (H[k] > H[k - 1] && H[k] >= H[k + 1] && H[k] > 0.3 * best) {
          const den = H[k - 1] - 2 * H[k] + H[k + 1];
          const d = den < 0 ? (0.5 * (H[k - 1] - H[k + 1])) / den : 0;
          const peak = H[k] - 0.25 * (H[k - 1] - H[k + 1]) * d;
          const f = Math.pow(2, sAt(k + d));
          cands.push({ f, h: peak / best, v: (peak / best) * periodicityAt(m, loaded, frameStart, corrLen, Math.round(sampleRate / f)) });
        }
      }
    }
    candidates.push(cands);
  }

  return { candidates, levels, hop: hopOut };
}

/**
 * Steps 2 and 3 of a frame as a function: from the smoothed magnitudes `mag`
 * (bins 0..nfft/2) to the subharmonic sum H(s), written at `H[k]` for
 * k = kMin..kMax; returns the largest of them.
 */
function subharmonicSummer(grid: ShsGrid, subharmonics: number, compression: number): (mag: ArrayLike<number>, H: Float64Array) => number {
  const { rate, nfft, K, sLo, kMin, kMax } = grid;
  const half = nfft >> 1;
  const binHz = rate / nfft;
  const sAt = (k: number) => sLo + k / POINTS_PER_OCTAVE;
  const weight = new Float64Array(K);
  for (let k = 0; k < K; k++) weight[k] = 0.5 + Math.atan(3 * (sAt(k) - Math.log2(65))) / Math.PI;
  const shift = Array.from({ length: subharmonics }, (_, n) => Math.log2(n + 1) * POINTS_PER_OCTAVE);
  const P = new Float64Array(K);
  // Where each axis point reads the spectrum. Points past its end read bin
  // `half` twice with weight 0.
  const bin = new Int32Array(K);
  const binT = new Float64Array(K);
  for (let k = 0; k < K; k++) {
    const pos = Math.pow(2, sAt(k)) / binHz;
    bin[k] = Math.floor(pos);
    binT[k] = pos - bin[k];
    if (bin[k] + 1 > half) {
      bin[k] = half - 1;
      weight[k] = 0;
    }
  }
  // Subharmonic n reads P at k + ⌊shift⌋ with the same fraction for every k.
  const gain = Float64Array.from(shift, (_, n) => Math.pow(compression, n));
  return (mag, H) => {
    // Log-frequency spectrum.
    for (let k = 0; k < K; k++) {
      const b = bin[k];
      const t = binT[k];
      P[k] = weight[k] * (mag[b] * (1 - t) + mag[b + 1] * t);
    }
    // Subharmonic sum, one subharmonic at a time.
    for (let k = kMin; k <= kMax; k++) H[k] = 0;
    for (let n = 0; n < subharmonics; n++) {
      const s = Math.floor(shift[n]);
      const t1 = gain[n] * (shift[n] - s);
      const t0 = gain[n] - t1;
      const end = Math.min(kMax, K - 2 - s);
      for (let k = kMin; k <= end; k++) H[k] += t0 * P[k + s] + t1 * P[k + s + 1];
    }
    let best = 0;
    for (let k = kMin; k <= kMax; k++) if (H[k] > best) best = H[k];
    return best;
  };
}

/**
 * Steps 2 and 3 as the matrix they are (both are linear in the magnitudes):
 * H[kMin + r] = Σ_b matrix[r·(nfft/2 + 1) + b]·mag[b], rows r = 0..kMax − kMin.
 * Built with the tracker's own code, for implementations that apply it as one
 * product (the GPU graph of bench/gpu).
 */
export function shsSumMatrix(sampleRate: number, opts: ShsOptions = {}): Float64Array {
  const grid = shsGrid(sampleRate, opts);
  const bins = (grid.nfft >> 1) + 1;
  const rows = grid.kMax - grid.kMin + 1;
  const sum = subharmonicSummer(grid, opts.subharmonics ?? 15, opts.compression ?? 0.84);
  const matrix = new Float64Array(rows * bins);
  const unit = new Float64Array(bins);
  const H = new Float64Array(grid.K);
  for (let b = 0; b < bins; b++) {
    unit[b] = 1;
    sum(unit, H);
    unit[b] = 0;
    for (let r = 0; r < rows; r++) matrix[r * bins + b] = H[grid.kMin + r];
  }
  return matrix;
}

/** The same on a loaded signal. */
function periodicityAt(m: Arena, x: Block32, start: number, len: number, lag: number): number {
  const lo = Math.max(0, -start);
  const n = Math.min(len, x.data.length - start - lag) - lo;
  if (n <= 0) return 0;
  const a = start + lo;
  const xx = m.dot32(x, a, x, a, n);
  const yy = m.dot32(x, a + lag, x, a + lag, n);
  return xx > 0 && yy > 0 ? Math.max(0, m.dot32(x, a, x, a + lag, n) / Math.sqrt(xx * yy)) : 0;
}

/** Normalised cross-correlation of x[start, start+len) with x[start+lag, start+lag+len), clamped to ≥ 0. */
export function periodicity(x: Float32Array, start: number, len: number, lag: number): number {
  return withArena((m) => periodicityAt(m, m.f32(x), start, len, lag));
}
