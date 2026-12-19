/**
 * gpu.ts — UTMOS22 strong through ONNX Runtime: the encoder on the GPU, the
 * head on the calling thread.
 *
 *   const { encode } = await loadUtmosEncoder();   // .scratch/models/utmos22/utmos22.encoder.fp16.onnx
 *   const head = await loadUtmosHead();        // utmos22.head.onnx
 *   const scores = await head(await encode(waves16, rows));   // 16 kHz in, row after row
 *
 * The two ONNX files come from bench/utmos/export_onnx.py, built from the
 * same weights as the TypeScript model (model.ts), which stays the reference:
 * bench/utmos/gpu-check.ts compares the two.
 *
 * The encoder (wav2vec2: convolutions and transformer) runs on the shared
 * device of bench/gpu/device.ts: DirectML as its only provider, so a build
 * without it throws at session creation ("backend not found") rather than
 * scoring on the CPU under a GPU label, and one run at a time with the other
 * GPU sessions. ONNX Runtime still places the graph's shape arithmetic on
 * the CPU, as it does for any provider. A batch is `rows` signals of one
 * length, so nothing is padded and each row scores as it would alone.
 *
 * The head (BLSTM, projection) is a recurrence, 13 ms per second of audio on
 * one core; DirectML's recurrent kernels are slow to set up and fail on long
 * sequences. It is a separate loader so that the bench's workers each run
 * their own, off the thread that owns the device.
 *
 * Takes 16 kHz audio (`utmosInput`, the TypeScript scorer's resampling).
 * Needs the `onnxruntime-node` dev dependency, whose Windows build bundles
 * DirectML.
 */

import { join } from 'node:path';
import * as ort from 'onnxruntime-node';
import { DEFAULT_MODEL_DIR } from './index.ts';
import { gpuSession, onDevice } from '../gpu/device.ts';

/** The encoder's activations of `rows` signals: rows × frames × width values. */
export interface Ssl {
  data: Float32Array;
  rows: number;
  frames: number;
}

export interface UtmosEncoder {
  /** `rows` signals of one length at 16 kHz, row after row, to their activations. */
  encode(waves16: Float32Array, rows: number): Promise<Ssl>;
  /** Release the session and its GPU memory. */
  close(): Promise<void>;
}

export async function loadUtmosEncoder(modelDir: string = DEFAULT_MODEL_DIR): Promise<UtmosEncoder> {
  const encoder = await gpuSession(join(modelDir, 'utmos22.encoder.fp16.onnx'));
  return {
    async encode(waves16, rows) {
      const { ssl } = await onDevice(() => encoder.run({ wave16: new ort.Tensor('float32', waves16, [rows, waves16.length / rows]) }));
      return { data: ssl.data as Float32Array, rows, frames: ssl.dims[1] };
    },
    close: () => encoder.release(),
  };
}

/** Activations to one MOS per row, on the calling thread's CPU. */
export async function loadUtmosHead(modelDir: string = DEFAULT_MODEL_DIR): Promise<(ssl: Ssl) => Promise<Float32Array>> {
  const head = await ort.InferenceSession.create(join(modelDir, 'utmos22.head.onnx'), { executionProviders: ['cpu'], intraOpNumThreads: 1, interOpNumThreads: 1 });
  return async ({ data, rows, frames }) => {
    const { score } = await head.run({ ssl: new ort.Tensor('float32', data, [rows, frames, data.length / rows / frames]) });
    return score.data as Float32Array;
  };
}
