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
 * 10 ms, then the pitch bins of pitch-bins.ts, voiced above 0.006.
 */

import { logMel, type MelConfig } from './mel.ts';
import { modelOutput, type ModelRunner } from './neural.ts';
import { decodePitchBins, pitchBinRange, PITCH_BINS, type PitchBinOptions, type PitchBinTrack } from './pitch-bins.ts';
import { resampleRate } from './resample.ts';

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

export interface FcpeOptions extends PitchBinOptions {
  /** A frame is voiced when its highest bin exceeds this. Default 0.006. */
  threshold?: number;
}

export type FcpeTrack = PitchBinTrack;

/**
 * FCPE over a whole signal. Frame i is centred on input sample i·hop,
 * hop = sampleRate / 100. The model has the input "mel" [1, frames, 128] and
 * the output "latent" [1, frames, 360].
 */
export async function fcpe(x: Float32Array, sampleRate: number, run: ModelRunner, opts: FcpeOptions = {}): Promise<FcpeTrack> {
  const range = pitchBinRange('fcpe', opts);
  const signal = resampleRate(x, sampleRate, FCPE_MEL.sampleRate);
  const mel = logMel(signal, FCPE_MEL);
  // The package reports one frame more than the spectrogram has, repeating the last.
  const n = mel.frames + 1;
  const bands = mel.bands;
  const input = new Float32Array(n * bands).fill(Math.log(FCPE_MEL.floor));
  input.set(mel.data);
  if (mel.frames > 0) input.copyWithin(mel.frames * bands, (mel.frames - 1) * bands, mel.frames * bands);
  const latent = modelOutput(await run({ mel: { data: input, dims: [1, n, bands] } }), 'latent', [1, n, PITCH_BINS]).data;
  return {
    ...decodePitchBins(latent, n, range, opts.threshold ?? 0.006, true),
    hop: (FCPE_MEL.hop * sampleRate) / FCPE_MEL.sampleRate,
    sampleRate,
  };
}
