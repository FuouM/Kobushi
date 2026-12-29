/**
 * astraf0.ts — AstraF0 neural pitch tracker, run by the caller's ONNX runtime
 * (neural.ts). The model (1.08 M parameters, 4.4 MB) is not bundled:
 * scripts/export-astraf0.py writes it as ONNX from the MIT-licensed astraf0
 * package.
 *
 * https://github.com/KdaiP/AstraF0 (MIT).
 *
 * Processing follows the package: 16 kHz, 128-band log-mel spectrogram every
 * 10 ms, then the pitch bins of pitch-bins.ts, voiced above 0.06. Its
 * optional period refinement (off by default there) is not included.
 */

import { logMel, type MelConfig } from './mel.ts';
import { modelOutput, type ModelRunner } from './neural.ts';
import { decodePitchBins, pitchBinRange, PITCH_BINS, type PitchBinOptions, type PitchBinTrack } from './pitch-bins.ts';
import { resampleRate } from './resample.ts';

/** The mel spectrogram AstraF0 reads. */
export const ASTRAF0_MEL: MelConfig = {
  sampleRate: 16000,
  fftSize: 1024,
  hop: 160,
  bands: 128,
  fmin: 20,
  fmax: 8000,
  floor: 1e-5,
  powerFloor: 1e-6,
  centred: true,
};

export interface AstraF0Options extends PitchBinOptions {
  /** A frame is voiced when its highest bin exceeds this. Default 0.06. */
  threshold?: number;
}

/**
 * AstraF0 over a whole signal. Frame i is centred on input sample i·hop,
 * hop = sampleRate / 100. The model has the input "mel" [1, frames, 128] and
 * the output "bins" [1, frames, 360], each 0–1.
 */
export async function astraF0(x: Float32Array, sampleRate: number, run: ModelRunner, opts: AstraF0Options = {}): Promise<PitchBinTrack> {
  const range = pitchBinRange('astraf0', opts);
  const { fftSize, hop } = ASTRAF0_MEL;
  let signal = resampleRate(x, sampleRate, ASTRAF0_MEL.sampleRate);
  const frames = Math.floor(signal.length / hop) + 1;
  // The package fills up a signal too short to mirror with silence.
  if (signal.length <= fftSize / 2) {
    const padded = new Float32Array(fftSize / 2 + 1);
    padded.set(signal);
    signal = padded;
  }
  const mel = logMel(signal, ASTRAF0_MEL);
  const outputs = await run({ mel: { data: mel.data, dims: [1, mel.frames, mel.bands] } });
  const bins = modelOutput(outputs, 'bins', [1, mel.frames, PITCH_BINS]).data;
  return {
    ...decodePitchBins(bins, frames, range, opts.threshold ?? 0.06, false),
    hop: (hop * sampleRate) / ASTRAF0_MEL.sampleRate,
    sampleRate,
  };
}
