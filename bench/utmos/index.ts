/**
 * UTMOS22 strong learner MOS predictor for the benchmarks, in TypeScript.
 *
 *   const mos = await loadUtmos();      // weights from .scratch/models/utmos22
 *   const score = mos(samples, 44100);  // ≈ 1 (bad) … 5 (excellent)
 *
 * Audio at other rates is resampled to 16 kHz with the library's
 * resampleRate, set up like the reference's torchaudio resampler (6 zero
 * crossings, cutoff 0.99 × 8 kHz): the score reacts to the 7.5–8 kHz band,
 * and the library default (cutoff 0.94) moves it by up to 0.016 MOS.
 * Weights: `node --experimental-strip-types bench/utmos/fetch.ts`.
 * Port of SpeechMOS `utmos22_strong` (github.com/tarepan/SpeechMOS, MIT);
 * weights from sarulab-speech/UTMOS22 (MIT). See model.ts for the network.
 */

import { fileURLToPath } from 'node:url';
import { resampleRate } from '../../src/index.ts';
import { UtmosModel } from './model.ts';
import { readWeights } from './weights.ts';

export const DEFAULT_MODEL_DIR = fileURLToPath(new URL('../../.scratch/models/utmos22/', import.meta.url));
const SR = 16000;

/** `x` at the model's 16 kHz rate. */
export function utmosInput(x: Float32Array, sampleRate: number): Float32Array {
  return sampleRate === SR ? x : resampleRate(x, sampleRate, SR, { halfWidth: 6, beta: 6, rolloff: 0.99 });
}

export async function loadUtmos(modelDir: string = DEFAULT_MODEL_DIR): Promise<(x: Float32Array, sampleRate: number) => number> {
  const model = new UtmosModel(readWeights(modelDir));
  return (x, sampleRate) => model.score(utmosInput(x, sampleRate));
}
