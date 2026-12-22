/**
 * device.ts — the one GPU every session of the benchmark shares.
 *
 * Every session lives on one thread of its own (device-thread.ts), which
 * runs them one at a time, in the order asked: ONNX Runtime's run holds its
 * calling thread for the whole run, so on the thread that serves the bench's
 * workers it would also hold everything else that thread does (about a
 * sixth of a run's time went to that). One run at a time, because the
 * analysis graphs and the UTMOS encoder each keep their own pooled GPU
 * memory, and two runs in flight at once hold both peaks together: a full
 * bench run that let the encoder run beside the analysis graphs lost the
 * device four minutes in (DirectML reported that the GPU stopped responding
 * to commands).
 *
 * `gpuSession` loads a graph there with DirectML as its only provider, so a
 * build without that provider fails at load. A graph compiles on the device
 * thread, so its first load holds up the runs asked after it.
 */

import { Worker } from 'node:worker_threads';
import * as ort from 'onnxruntime-node';

/** A tensor as it crosses to and from the device thread. */
export interface WireTensor {
  type: ort.Tensor.Type;
  data: ort.Tensor.DataType;
  dims: readonly number[];
}

export interface SessionInfo {
  inputNames: readonly string[];
  outputNames: readonly string[];
  inputMetadata: readonly ort.InferenceSession.ValueMetadata[];
}

/** Main → device thread. */
export type DeviceCall = { id: number } & (
  | { op: 'load'; file: string }
  | { op: 'run'; session: number; feeds: Record<string, WireTensor> }
  | { op: 'release'; session: number }
);

/** Device thread → main: the answer to call `id`; `ms` the run's own time. */
export interface DeviceAnswer {
  id: number;
  error?: string;
  session?: number;
  info?: SessionInfo;
  outputs?: Record<string, WireTensor>;
  ms?: number;
}

/** A session on the device thread. */
export interface GpuSession extends SessionInfo {
  /** The outputs of one run; its time counts under `label` (the graph's name). */
  run(feeds: Record<string, ort.Tensor>, label: string): Promise<Record<string, ort.Tensor>>;
  release(): Promise<void>;
}

let thread: Worker | undefined;
let nextCall = 0;
const pending = new Map<number, { resolve: (a: DeviceAnswer) => void; reject: (e: Error) => void; label?: string }>();
let busyMs = 0;
/** Device time per label, ms, and its runs. */
const busyByLabel = new Map<string, { ms: number; runs: number }>();

function deviceThread(): Worker {
  if (thread) return thread;
  const t = new Worker(new URL('./device-thread.ts', import.meta.url));
  // The thread keeps the process alive only while it owes an answer.
  t.unref();
  t.on('message', (a: DeviceAnswer) => {
    const p = pending.get(a.id)!;
    pending.delete(a.id);
    if (pending.size === 0) t.unref();
    if (a.error !== undefined) return p.reject(new Error(a.error));
    if (p.label !== undefined) {
      busyMs += a.ms!;
      const b = busyByLabel.get(p.label) ?? { ms: 0, runs: 0 };
      busyByLabel.set(p.label, { ms: b.ms + a.ms!, runs: b.runs + 1 });
    }
    p.resolve(a);
  });
  const fail = (e: Error) => {
    for (const p of pending.values()) p.reject(e);
    pending.clear();
    thread = undefined;
  };
  t.on('error', fail);
  t.on('exit', (code) => fail(new Error(`the device thread exited with code ${code}`)));
  return (thread = t);
}

/** Send `call` to the device thread; `label` counts a run's time. */
function ask(call: DeviceCall, label?: string): Promise<DeviceAnswer> {
  const t = deviceThread();
  return new Promise((resolve, reject) => {
    pending.set(call.id, { resolve, reject, label });
    if (pending.size === 1) t.ref();
    t.postMessage(call);
  });
}

export async function gpuSession(file: string): Promise<GpuSession> {
  const loaded = await ask({ id: nextCall++, op: 'load', file });
  const session = loaded.session!;
  return {
    ...loaded.info!,
    async run(feeds, label) {
      const wire: Record<string, WireTensor> = {};
      for (const [name, t] of Object.entries(feeds)) wire[name] = { type: t.type, data: t.data, dims: t.dims };
      const { outputs } = await ask({ id: nextCall++, op: 'run', session, feeds: wire }, label);
      const out: Record<string, ort.Tensor> = {};
      for (const [name, t] of Object.entries(outputs!)) out[name] = new ort.Tensor(t.type, t.data, t.dims);
      return out;
    },
    async release() {
      await ask({ id: nextCall++, op: 'release', session });
    },
  };
}

/** `session.run(feeds)` once `loading` has resolved, its time under `label`. */
export async function runOnDevice(label: string, loading: Promise<GpuSession>, feeds: Record<string, ort.Tensor>): Promise<Record<string, ort.Tensor>> {
  return (await loading).run(feeds, label);
}

/** Time the device has spent running work so far, seconds. */
export const deviceSeconds = (): number => busyMs / 1000;

/** Device time so far per label, seconds, and its runs; largest first. */
export const deviceSecondsByLabel = (): { label: string; seconds: number; runs: number }[] =>
  [...busyByLabel].map(([label, { ms, runs }]) => ({ label, seconds: ms / 1000, runs })).sort((a, b) => b.seconds - a.seconds);
