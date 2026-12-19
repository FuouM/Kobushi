/**
 * device.ts — the one GPU every session of the benchmark shares.
 *
 * `gpuSession` creates a session with DirectML as its only provider, so a
 * build without that provider throws at load. `onDevice` runs one thing at a
 * time on the device, across all sessions of the process: the analysis graphs
 * and the UTMOS encoder each keep their own pooled GPU memory, and two runs in
 * flight at once hold both peaks together. A full bench run that let the
 * encoder run beside the analysis graphs lost the device four minutes in
 * (DirectML reported that the GPU stopped responding to commands).
 */

import * as ort from 'onnxruntime-node';

const GPU_PROVIDER = 'dml';

export function gpuSession(file: string): Promise<ort.InferenceSession> {
  if (!ort.listSupportedBackends().some((b) => b.name === GPU_PROVIDER)) {
    throw new Error(`this onnxruntime-node build has no '${GPU_PROVIDER}' provider (DirectML ships in its Windows build)`);
  }
  // DirectML needs sequential execution without memory patterns (ONNX Runtime's DirectML notes).
  // One CPU thread: the graph runs on the device, and a session's idle pool threads spin beside the bench's workers.
  return ort.InferenceSession.create(file, {
    executionProviders: [GPU_PROVIDER],
    executionMode: 'sequential',
    enableMemPattern: false,
    intraOpNumThreads: 1,
    interOpNumThreads: 1,
  });
}

let queue: Promise<unknown> = Promise.resolve();
let busyMs = 0;

/** Run `work` once everything queued before it has finished. */
export function onDevice<T>(work: () => Promise<T>): Promise<T> {
  const result = queue.then(async () => {
    const t0 = performance.now();
    try {
      return await work();
    } finally {
      busyMs += performance.now() - t0;
    }
  });
  queue = result.catch(() => undefined);
  return result;
}

/** Time the device has spent running work so far, seconds. */
export const deviceSeconds = (): number => busyMs / 1000;
