/**
 * gpu.ts — UTMOS22 strong on the GPU, through ONNX Runtime.
 *
 *   const mos = await loadUtmosGpu();         // .scratch/models/utmos22/utmos22.{encoder,head}.onnx
 *   const score = await mos(utmosInput(samples, 44100));   // 16 kHz in
 *
 * The two ONNX files come from bench/utmos/export_onnx.py, built from the
 * same weights as the TypeScript model (model.ts), which stays the reference:
 * bench/utmos/gpu-check.ts compares the two.
 *
 * The encoder (wav2vec2: convolutions and transformer) is given DirectML as
 * its only provider. A build without that provider throws at session
 * creation ("backend not found") rather than scoring on the CPU under a GPU
 * label; ONNX Runtime still places the graph's shape arithmetic on the CPU,
 * as it does for any provider. The head (BLSTM, projection) runs on the CPU,
 * where a recurrent layer is fast; on DirectML it is slow to set up.
 *
 * Takes 16 kHz audio (`utmosInput`, the TypeScript scorer's resampling), so
 * callers can resample off the thread that owns the sessions. Measured on an
 * RTX 3060, per second of audio: encoder 5.9 ms, head 5.0 ms, against 546 ms
 * for the TypeScript model on one core; scores equal to 4 decimals
 * (gpu-check.ts). Needs the `onnxruntime-node` dev dependency, whose Windows
 * build bundles DirectML.
 */

import { join } from 'node:path';
import * as ort from 'onnxruntime-node';
import { DEFAULT_MODEL_DIR } from './index.ts';

const GPU_PROVIDER = 'dml';

/** MOS of 16 kHz mono audio. */
export type Wave16Scorer = (wave16: Float32Array) => Promise<number>;

export async function loadUtmosGpu(modelDir: string = DEFAULT_MODEL_DIR): Promise<Wave16Scorer> {
  if (!ort.listSupportedBackends().some((b) => b.name === GPU_PROVIDER)) {
    throw new Error(`this onnxruntime-node build has no '${GPU_PROVIDER}' provider (DirectML ships in its Windows build)`);
  }
  const encoder = await ort.InferenceSession.create(join(modelDir, 'utmos22.encoder.onnx'), { executionProviders: [GPU_PROVIDER] });
  const head = await ort.InferenceSession.create(join(modelDir, 'utmos22.head.onnx'), { executionProviders: ['cpu'] });
  return async (wave) => {
    const { ssl } = await encoder.run({ wave16: new ort.Tensor('float32', wave, [1, wave.length]) });
    const { score } = await head.run({ ssl });
    return (score.data as Float32Array)[0];
  };
}
