/**
 * device-thread.ts — the thread that owns the GPU's sessions (bench/gpu/device.ts
 * starts it and is its only client). Calls are answered one at a time, in order.
 */

import { parentPort } from 'node:worker_threads';
import * as ort from 'onnxruntime-node';
import type { DeviceAnswer, DeviceCall, WireTensor } from './device.ts';

const GPU_PROVIDER = 'dml';

const port = parentPort!;
const sessions = new Map<number, ort.InferenceSession>();
let nextSession = 0;

async function answer(call: DeviceCall): Promise<{ answer: DeviceAnswer; moved: ArrayBuffer[] }> {
  if (call.op === 'load') {
    if (!ort.listSupportedBackends().some((b) => b.name === GPU_PROVIDER)) {
      throw new Error(`this onnxruntime-node build has no '${GPU_PROVIDER}' provider (DirectML ships in its Windows build)`);
    }
    // DirectML needs sequential execution without memory patterns (ONNX Runtime's DirectML notes).
    // One CPU thread: the graph runs on the device, and a session's idle pool threads spin beside the bench's workers.
    const s = await ort.InferenceSession.create(call.file, {
      executionProviders: [GPU_PROVIDER],
      executionMode: 'sequential',
      enableMemPattern: false,
      intraOpNumThreads: 1,
      interOpNumThreads: 1,
    });
    const session = nextSession++;
    sessions.set(session, s);
    return { answer: { id: call.id, session, info: { inputNames: s.inputNames, outputNames: s.outputNames, inputMetadata: s.inputMetadata } }, moved: [] };
  }
  const s = sessions.get(call.session);
  if (!s) throw new Error(`no session ${call.session} on the device thread`);
  if (call.op === 'release') {
    sessions.delete(call.session);
    await s.release();
    return { answer: { id: call.id }, moved: [] };
  }
  const feeds: Record<string, ort.Tensor> = {};
  for (const [name, t] of Object.entries(call.feeds)) feeds[name] = new ort.Tensor(t.type, t.data, t.dims);
  const t0 = performance.now();
  const out = await s.run(feeds);
  const ms = performance.now() - t0;
  const outputs: Record<string, WireTensor> = {};
  // The outputs are the run's own: handed over, not copied.
  const moved = new Set<ArrayBuffer>();
  for (const [name, t] of Object.entries(out)) {
    outputs[name] = { type: t.type, data: t.data, dims: t.dims };
    if (ArrayBuffer.isView(t.data)) moved.add(t.data.buffer as ArrayBuffer);
  }
  return { answer: { id: call.id, outputs, ms }, moved: [...moved] };
}

// One call at a time: a run waits for the one before it.
let queue: Promise<void> = Promise.resolve();
port.on('message', (call: DeviceCall) => {
  queue = queue.then(() =>
    answer(call).then(
      ({ answer: a, moved }) => port.postMessage(a, moved),
      (e: Error) => port.postMessage({ id: call.id, error: e.message } satisfies DeviceAnswer),
    ),
  );
});
