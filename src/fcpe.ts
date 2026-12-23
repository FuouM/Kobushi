/**
 * fcpe.ts — FCPE neural pitch tracker, run by the caller's ONNX runtime
 * (neural.ts). The model (10.8 M parameters, 43 MB) is not bundled:
 * scripts/export-fcpe.py writes it as ONNX from the MIT-licensed torchfcpe
 * package.
 *
 * Y. Luo et al., "FCPE: A Fast Context-based Pitch Estimation Model,"
 * arXiv:2509.15140 (2025); https://github.com/CNChTu/FCPE (MIT).
 *
 * Processing follows the package: 16 kHz, 128-band log-mel spectrogram every
 * 10 ms, 360 pitch bins from 32.7 to 1975.5 Hz, pitch = weighted mean of the
 * 9 bins around the highest one, voiced where that bin exceeds 0.006.
 */

import { logMel, type MelConfig } from './mel.ts';
import { modelOutput, type ModelRunner } from './neural.ts';
import { resampleRate } from './resample.ts';
import type { F0Track } from './yin.ts';

export const FCPE_FMIN = 32.7;
export const FCPE_FMAX = 1975.5;
const BINS = 360;
const REACH = 4;

/** The mel spectrogram FCPE reads. */
export const FCPE_MEL: MelConfig = {
  sampleRate: 16000,
  fftSize: 1024,
  hop: 160,
  bands: 128,
  fmin: 0,
  fmax: 8000,
  floor: 1e-5,
  powerFloor: 1e-9,
};

export interface FcpeOptions {
  /** Lowest pitch reported, Hz: bins below are ignored. Default 32.7. */
  fmin?: number;
  /** Highest pitch reported, Hz: bins above are ignored. Default 1975.5. */
  fmax?: number;
  /** A frame is voiced when its highest bin exceeds this. Default 0.006. */
  threshold?: number;
}

export interface FcpeTrack extends F0Track {
  /** Height of each frame's highest pitch bin (0–1). */
  confidence: Float32Array;
}

const cents = (hz: number) => 1200 * Math.log2(hz / 10);
const CENTS_LO = cents(FCPE_FMIN);
const CENTS_STEP = (cents(FCPE_FMAX) - CENTS_LO) / (BINS - 1);

/**
 * FCPE over a whole signal. Frame i is centred on input sample i·hop,
 * hop = sampleRate / 100. The model has the input "mel" [1, frames, 128] and
 * the output "latent" [1, frames, 360].
 */
export async function fcpe(x: Float32Array, sampleRate: number, run: ModelRunner, opts: FcpeOptions = {}): Promise<FcpeTrack> {
  const fmin = Math.max(FCPE_FMIN, opts.fmin ?? FCPE_FMIN);
  const fmax = Math.min(FCPE_FMAX, opts.fmax ?? FCPE_FMAX);
  if (!(fmin < fmax)) throw new RangeError(`fcpe: need fmin < fmax within ${FCPE_FMIN}–${FCPE_FMAX} Hz`);
  const threshold = opts.threshold ?? 0.006;
  const signal = resampleRate(x, sampleRate, FCPE_MEL.sampleRate);
  const mel = logMel(signal, FCPE_MEL);
  // The package reports one frame more than the spectrogram has, repeating the last.
  const n = mel.frames + 1;
  const bands = mel.bands;
  const input = new Float32Array(n * bands).fill(Math.log(FCPE_MEL.floor));
  input.set(mel.data);
  if (mel.frames > 0) input.copyWithin(mel.frames * bands, (mel.frames - 1) * bands, mel.frames * bands);
  const latent = modelOutput(await run({ mel: { data: input, dims: [1, n, bands] } }), 'latent', [1, n, BINS]).data;

  const lo = Math.max(0, Math.ceil((cents(fmin) - CENTS_LO) / CENTS_STEP - 1e-6));
  const hi = Math.min(BINS - 1, Math.floor((cents(fmax) - CENTS_LO) / CENTS_STEP + 1e-6));
  const f0 = new Float32Array(n);
  const voiced = new Uint8Array(n);
  const confidence = new Float32Array(n);
  const aperiodicity = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const row = i * BINS;
    let best = lo;
    for (let b = lo + 1; b <= hi; b++) if (latent[row + b] > latent[row + best]) best = b;
    let sum = 0;
    let weight = 0;
    for (let k = best - REACH; k <= best + REACH; k++) {
      // Past the ends the package repeats the edge bin.
      const b = Math.max(0, Math.min(BINS - 1, k));
      sum += latent[row + b] * b;
      weight += latent[row + b];
    }
    const bin = weight > 0 ? sum / weight : best;
    f0[i] = 10 * Math.pow(2, (CENTS_LO + CENTS_STEP * bin) / 1200);
    confidence[i] = latent[row + best];
    voiced[i] = confidence[i] > threshold ? 1 : 0;
    aperiodicity[i] = 1 - confidence[i];
  }
  return { f0, voiced, aperiodicity, confidence, hop: (FCPE_MEL.hop * sampleRate) / FCPE_MEL.sampleRate, sampleRate };
}
