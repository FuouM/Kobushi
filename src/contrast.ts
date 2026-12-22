/**
 * contrast.ts — warped harmonic contrast, a pitch tracker made for this
 * library.
 *
 * Subharmonic summation (shs.ts) finds good pitch candidates, but it judges
 * voicing by how well 40 ms of signal match themselves one period later, and
 * that drops when the pitch glides, when the timbre changes and when breath
 * sits on top of the voice. This tracker keeps SHS's candidates and asks each
 * one a different question: seen along its own pitch glide, is the energy on
 * the harmonics or between them?
 *
 *   1. SHS runs as usual; its track gives the local relative glide.
 *   2. For each candidate, four of its periods are resampled onto a time axis
 *      uniform in its phase, following that glide (WHiSP's chirp warp). With a
 *      Hann window over 4 periods, bin 4k is harmonic k and bin 4k + 2 lies
 *      exactly on the window's first null from both neighbours: whatever is
 *      there is not harmonic k's leakage.
 *   3. contrast = (on − between) / (on + between), from the summed magnitudes
 *      of up to 16 harmonics below 5 kHz. Right pitch: near 1. Noise: near 0.
 *      An octave too high: near 0 too, because the true odd harmonics fall
 *      between. An octave too low keeps a high contrast but its odd harmonics
 *      are empty, so it is scaled down when they hold under 15 % of the sum.
 *   4. strength = contrast × (subharmonic sum relative to the frame's best) ×
 *      SHS's level factor, and the same Viterbi path (f0-path.ts).
 *
 * The threshold and the two path costs were chosen on half of the bench's
 * vocadito and PTDB-TUG clips; the README has the scores on the other half.
 */

import { getFFT, hann, nextPowerOfTwo } from './fft.ts';
import { shsCandidates, shsTrack, type ShsOptions } from './shs.ts';
import { chirpTime, clampSlope, cubicAt, slopeAt } from './whisp.ts';
import { f0PerSample, type F0Track } from './yin.ts';

export interface ContrastOptions extends ShsOptions {
  /** Candidates kept per frame, best subharmonic sums first. Default 6. */
  candidates?: number;
}

/** Periods per warped frame; harmonic k is bin PERIODS·k. */
const PERIODS = 4;
const MAX_HARMONICS = 16;
const MAX_HZ = 5000;
/** Least share of the odd harmonics in a true pitch's sum. */
const ODD_SHARE = 0.15;

const windows = new Map<number, Float64Array>();

/**
 * Contrast of f0 candidate `f` (Hz) in x around sample `centre`, 0..1; the
 * pitch moves by `glide` (relative, 1/s) through the frame.
 */
export function harmonicContrast(x: Float32Array, sampleRate: number, centre: number, f: number, glide = 0): number {
  const S = Math.min(128, nextPowerOfTwo(Math.ceil(sampleRate / f)));
  const M = PERIODS * S;
  let win = windows.get(M);
  if (!win) windows.set(M, (win = hann(M)));
  const alpha = clampSlope(glide * f, f, PERIODS);
  const re = new Float64Array(M);
  const im = new Float64Array(M);
  for (let j = 0; j < M; j++) re[j] = win[j] * cubicAt(x, centre + sampleRate * chirpTime((j - M / 2) / S, f, alpha));
  getFFT(M).forward(re, im);
  const mag = (b: number) => Math.sqrt(re[b] * re[b] + im[b] * im[b]);
  const K = Math.min(MAX_HARMONICS, Math.floor(MAX_HZ / f), S / 2 - 1);
  let on = 0;
  let odd = 0;
  let between = 0;
  let below = mag(2);
  for (let k = 1; k <= K; k++) {
    const h = mag(PERIODS * k);
    const above = mag(PERIODS * k + 2);
    on += h;
    if (k & 1) odd += h;
    between += 0.5 * (below + above);
    below = above;
  }
  if (!(on > between)) return 0;
  return ((on - between) / (on + between)) * Math.min(1, odd / (ODD_SHARE * on));
}

export function contrastPitch(x: Float32Array, sampleRate: number, opts: ContrastOptions = {}): F0Track {
  const { candidates, levels, hop } = shsCandidates(x, sampleRate, opts);
  const keep = opts.candidates ?? 6;
  const first = f0PerSample(shsTrack(candidates, levels, hop, sampleRate, opts), x.length);
  const rescored = candidates.map((cands, i) => {
    const centre = i * hop;
    const f0 = first[Math.min(first.length - 1, centre)];
    const glide = f0 > 0 ? slopeAt(first, centre, 0.02 * sampleRate, sampleRate) / f0 : 0;
    return [...cands]
      .sort((a, b) => b.h - a.h)
      .slice(0, keep)
      .map((c) => ({ f: c.f, v: c.h * harmonicContrast(x, sampleRate, centre, c.f, glide) }));
  });
  return shsTrack(rescored, levels, hop, sampleRate, {
    ...opts,
    voicingThreshold: opts.voicingThreshold ?? 0.35,
    octaveJumpCost: opts.octaveJumpCost ?? 0.7,
    voicedUnvoicedCost: opts.voicedUnvoicedCost ?? 0.2,
  });
}
