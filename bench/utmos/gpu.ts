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
 * the CPU, as it does for any provider. The graph has a fixed shape (its
 * rows, 6 s at 16 kHz); `rows` signals of one length go in as many runs as
 * they fill, zeros after each signal and its length beside it, and each row
 * scores as it would alone (export_onnx.py's check 1).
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
import { frameCount } from './model.ts';
import { gpuSession, onDevice } from '../gpu/device.ts';

/** Values per frame of the encoder's activations. */
const WIDTH = 768;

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
  // The graph's fixed shape (export_onnx.py --rows, --samples).
  const [batch, capacity] = (encoder.inputMetadata[0] as ort.InferenceSession.TensorValueMetadata).shape as number[];
  return {
    async encode(waves16, rows) {
      const length = waves16.length / rows;
      if (length > capacity) throw new Error(`the UTMOS encoder takes up to ${capacity} samples at 16 kHz, got ${length}`);
      const frames = frameCount(length);
      const data = new Float32Array(rows * frames * WIDTH);
      for (let first = 0; first < rows; first += batch) {
        const count = Math.min(batch, rows - first);
        // Rows of zeros past the signal; the lengths tell the graph where each ends.
        const wave16 = new Float32Array(batch * capacity);
        for (let r = 0; r < count; r++) wave16.set(waves16.subarray((first + r) * length, (first + r + 1) * length), r * capacity);
        const lengths = new ort.Tensor('int64', new BigInt64Array(batch).fill(BigInt(length)), [batch]);
        const { ssl } = await onDevice('utmos_encoder', () => encoder.run({ wave16: new ort.Tensor('float32', wave16, [batch, capacity]), lengths }));
        const out = ssl.data as Float32Array;
        const stride = ssl.dims[1] * WIDTH;
        for (let r = 0; r < count; r++) data.set(out.subarray(r * stride, r * stride + frames * WIDTH), (first + r) * frames * WIDTH);
      }
      return { data, rows, frames };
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
