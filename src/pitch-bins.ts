/**
 * pitch-bins.ts — pitch from a model's 360 pitch bins, 32.7–1975.5 Hz evenly
 * spaced in cents, as FCPE (fcpe.ts) and AstraF0 (astraf0.ts) report it:
 * the weighted mean of the 9 bins around the highest one, voiced where that
 * bin exceeds a threshold.
 */

import type { F0Track } from './yin.ts';

export const PITCH_BINS = 360;
const FMIN = 32.7;
const FMAX = 1975.5;
const REACH = 4;

export interface PitchBinOptions {
  /** Lowest pitch reported, Hz: bins below are ignored. Default 32.7. */
  fmin?: number;
  /** Highest pitch reported, Hz: bins above are ignored. Default 1975.5. */
  fmax?: number;
}

export interface PitchBinTrack extends F0Track {
  /** Height of each frame's highest pitch bin (0–1). */
  confidence: Float32Array;
}

const cents = (hz: number) => 1200 * Math.log2(hz / 10);
const CENTS_LO = cents(FMIN);
const CENTS_STEP = (cents(FMAX) - CENTS_LO) / (PITCH_BINS - 1);

/** First and last bin inside the search range. */
export function pitchBinRange(tracker: string, opts: PitchBinOptions): [lo: number, hi: number] {
  const fmin = Math.max(FMIN, opts.fmin ?? FMIN);
  const fmax = Math.min(FMAX, opts.fmax ?? FMAX);
  if (!(fmin < fmax)) throw new RangeError(`${tracker}: need fmin < fmax within ${FMIN}–${FMAX} Hz`);
  return [
    Math.max(0, Math.ceil((cents(fmin) - CENTS_LO) / CENTS_STEP - 1e-6)),
    Math.min(PITCH_BINS - 1, Math.floor((cents(fmax) - CENTS_LO) / CENTS_STEP + 1e-6)),
  ];
}

/**
 * Decode the first `frames` rows of `bins` (rows × 360, heights 0–1). Past
 * the first and last bin the mean repeats the edge bin (`repeatEdge`) or
 * stops there.
 */
export function decodePitchBins(
  bins: Float32Array,
  frames: number,
  [lo, hi]: readonly [number, number],
  threshold: number,
  repeatEdge: boolean,
): Pick<PitchBinTrack, 'f0' | 'voiced' | 'aperiodicity' | 'confidence'> {
  const f0 = new Float32Array(frames);
  const voiced = new Uint8Array(frames);
  const confidence = new Float32Array(frames);
  const aperiodicity = new Float32Array(frames);
  for (let i = 0; i < frames; i++) {
    const row = i * PITCH_BINS;
    let best = lo;
    for (let b = lo + 1; b <= hi; b++) if (bins[row + b] > bins[row + best]) best = b;
    let sum = 0;
    let weight = 0;
    for (let k = best - REACH; k <= best + REACH; k++) {
      const b = Math.max(0, Math.min(PITCH_BINS - 1, k));
      if (b !== k && !repeatEdge) continue;
      sum += bins[row + b] * b;
      weight += bins[row + b];
    }
    const bin = weight > 0 ? sum / weight : best;
    f0[i] = 10 * Math.pow(2, (CENTS_LO + CENTS_STEP * bin) / 1200);
    confidence[i] = bins[row + best];
    voiced[i] = confidence[i] > threshold ? 1 : 0;
    aperiodicity[i] = 1 - confidence[i];
  }
  return { f0, voiced, aperiodicity, confidence };
}
