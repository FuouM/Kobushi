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
/** Device time per label, ms, and its runs. */
const busyByLabel = new Map<string, { ms: number; runs: number }>();

/** Run `work` once everything queued before it has finished; its time counts under `label` (the graph's name). */
export function onDevice<T>(label: string, work: () => Promise<T>): Promise<T> {
  const result = queue.then(async () => {
    const t0 = performance.now();
    try {
      return await work();
    } finally {
      const ms = performance.now() - t0;
      busyMs += ms;
      const b = busyByLabel.get(label) ?? { ms: 0, runs: 0 };
      busyByLabel.set(label, { ms: b.ms + ms, runs: b.runs + 1 });
    }
  });
  queue = result.catch(() => undefined);
  return result;
}

/**
 * `session.run(feeds)` on the device once `loading` has resolved: a session
 * is created outside the queue (its graph compiles on the CPU), so a graph's
 * first use does not hold up the runs queued behind it.
 */
export async function runOnDevice(label: string, loading: Promise<ort.InferenceSession>, feeds: Record<string, ort.Tensor>): Promise<ort.InferenceSession.ReturnType> {
  const session = await loading;
  return onDevice(label, () => session.run(feeds));
}

/** Time the device has spent running work so far, seconds. */
export const deviceSeconds = (): number => busyMs / 1000;

/** Device time so far per label, seconds, and its runs; largest first. */
export const deviceSecondsByLabel = (): { label: string; seconds: number; runs: number }[] =>
  [...busyByLabel].map(([label, { ms, runs }]) => ({ label, seconds: ms / 1000, runs })).sort((a, b) => b.seconds - a.seconds);
