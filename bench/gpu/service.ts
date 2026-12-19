/**
 * service.ts — GPU scoring for the benchmark's worker threads.
 *
 * The GPU sessions live in the main thread (`gpuService`); each worker gets a
 * `Scoring` (`gpuScoring`) that sends it a task's signals and finishes the
 * work on its own thread:
 *
 *   worker                                   main (one run at a time on the device)
 *   input(clip)       ── 'input' ──────────▶ analysis graph, picking, UTMOS; kept per clip key
 *   outputs(clip, ys) ── 'outputs' ────────▶ analysis + envelope graphs, UTMOS, as one batch
 *                     ◀── raw tensors ─────
 *     picks periods, smooths, gates (src/yin.ts, bench/metrics.ts) in the worker
 *   roundTrips(...)   ── 'lsd' ────────────▶ log-spectral distance graph
 *
 * The worker resamples to 16 kHz for UTMOS, and does the period picking, so
 * the main thread only drives the device.
 */

import type { MessagePort, Worker } from 'node:worker_threads';
import type { F0Track } from '../../src/yin.ts';
import type { Clip } from '../types.ts';
import { expectedTrack, type InputAnalysis, type Scoring } from '../scoring.ts';
import { utmosInput } from '../utmos/index.ts';
import type { Wave16Scorer } from '../utmos/gpu.ts';
import { analysisOf, type GpuDsp, type RawAnalysis } from './dsp.ts';

interface InputRequest {
  kind: 'input';
  key: string;
  sampleRate: number;
  x: Float32Array;
  /** The input at 16 kHz, when UTMOS is on. */
  wave16?: Float32Array;
}

interface OutputsRequest {
  kind: 'outputs';
  sampleRate: number;
  rows: number;
  x: Float32Array;
  /** `rows` outputs of x's length, row after row. */
  ys: Float32Array;
  /** The same outputs at 16 kHz, row after row, when UTMOS is on. */
  waves16?: Float32Array;
}

interface LsdRequest {
  kind: 'lsd';
  sampleRate: number;
  rows: number;
  x: Float32Array;
  ys: Float32Array;
}

/** Worker → main; `gpu` numbers the request within its worker. */
export type GpuRequest = { gpu: number } & (InputRequest | OutputsRequest | LsdRequest);

/** The input's own analysis (the worker applies the clip's reference f0). */
interface InputResult {
  track: F0Track;
  hnr: number;
  mos: number;
}

interface OutputsResult {
  raw: RawAnalysis;
  envelope: Float32Array;
  mos?: Float32Array;
}

/** Main → worker: the answer to request `gpuReply`, or why it failed. */
export interface GpuReply {
  gpuReply: number;
  result?: InputResult | OutputsResult | Float32Array;
  error?: string;
}

/**
 * Main thread: answers the workers' requests on the device. `mos`: the UTMOS
 * scorer, when it is on. `onFailure` gets the first request that fails: a
 * GPU failure is the run's, not the task's (after a lost device every later
 * request fails too), so the caller should stop.
 */
export function gpuService(dsp: GpuDsp, mos: Wave16Scorer | undefined, onFailure: (e: Error) => void): (worker: Worker, request: GpuRequest) => void {
  const inputs = new Map<string, Promise<InputResult>>();
  const rowsOf = (flat: Float32Array, rows: number): Float32Array[] => {
    const n = flat.length / rows;
    return Array.from({ length: rows }, (_, b) => flat.subarray(b * n, (b + 1) * n));
  };
  const scoreAll = async (waves: Float32Array[]): Promise<Float32Array> => {
    const scores = new Float32Array(waves.length);
    for (let b = 0; b < waves.length; b++) scores[b] = await mos!(waves[b]);
    return scores;
  };
  const answer = (r: GpuRequest): Promise<InputResult | OutputsResult | Float32Array> => {
    if (r.kind === 'lsd') return dsp.lsd(r.x, r.ys, r.rows, r.sampleRate);
    if (r.kind === 'outputs') {
      return (async () => {
        const raw = await dsp.analyseRaw(r.ys, r.rows, r.sampleRate);
        const envelope = await dsp.envelope(r.x, r.ys, r.rows, r.sampleRate);
        return { raw, envelope, mos: r.waves16 ? await scoreAll(rowsOf(r.waves16, r.rows)) : undefined };
      })();
    }
    let input = inputs.get(r.key);
    if (!input) {
      input = (async () => {
        const [a] = await dsp.analyse(r.x, 1, r.sampleRate);
        return { track: a.track, hnr: a.hnr, mos: r.wave16 ? (await scoreAll([r.wave16]))[0] : NaN };
      })();
      inputs.set(r.key, input);
    }
    return input;
  };
  return (worker, request) => {
    answer(request).then(
      (result) => worker.postMessage({ gpuReply: request.gpu, result } satisfies GpuReply),
      (e: Error) => {
        worker.postMessage({ gpuReply: request.gpu, error: e.message } satisfies GpuReply);
        onFailure(new Error(`GPU scoring failed (${request.kind}, ${request.sampleRate} Hz): ${e.message}`));
      },
    );
  };
}

/** Worker thread: a `Scoring` whose numbers come from the main thread's GPU service. */
export function gpuScoring(port: MessagePort, mos: boolean): { scoring: Scoring; onReply: (reply: GpuReply) => void } {
  const waiting = new Map<number, { resolve: (v: never) => void; reject: (e: Error) => void }>();
  let next = 0;
  // Executor form: Promise.withResolvers is ES2024, and the project's lib is ES2022.
  const ask = <T>(request: InputRequest | OutputsRequest | LsdRequest): Promise<T> =>
    new Promise<T>((resolve, reject) => {
      const gpu = next++;
      waiting.set(gpu, { resolve: resolve as (v: never) => void, reject });
      port.postMessage({ gpu, ...request } satisfies GpuRequest);
    });
  const concat = (parts: Float32Array[]): Float32Array => {
    const flat = new Float32Array(parts.reduce((n, p) => n + p.length, 0));
    let at = 0;
    for (const p of parts) {
      flat.set(p, at);
      at += p.length;
    }
    return flat;
  };
  const inputs = new Map<string, InputAnalysis>();
  const scoring: Scoring = {
    mos,
    async input(clip: Clip, key: string) {
      let a = inputs.get(key);
      if (!a) {
        const { signal: x, sampleRate } = clip;
        const r = await ask<InputResult>({ kind: 'input', key, sampleRate, x, wave16: mos ? utmosInput(x, sampleRate) : undefined });
        a = { track: expectedTrack(clip, r.track), hnr: r.hnr, mos: r.mos };
        inputs.set(key, a);
      }
      return a;
    },
    async outputs(clip, ys) {
      const { signal: x, sampleRate } = clip;
      const waves16 = mos ? concat(ys.map((y) => utmosInput(y, sampleRate))) : undefined;
      const r = await ask<OutputsResult>({ kind: 'outputs', sampleRate, rows: ys.length, x, ys: concat(ys), waves16 });
      return ys.map((_, b) => ({ ...analysisOf(r.raw, b, sampleRate), envelope: r.envelope[b], mos: r.mos ? r.mos[b] : NaN }));
    },
    async roundTrips(clip, backs) {
      const r = await ask<Float32Array>({ kind: 'lsd', sampleRate: clip.sampleRate, rows: backs.length, x: clip.signal, ys: concat(backs) });
      return Array.from(r);
    },
  };
  const onReply = (reply: GpuReply): void => {
    const w = waiting.get(reply.gpuReply)!;
    waiting.delete(reply.gpuReply);
    if (reply.error === undefined) w.resolve(reply.result as never);
    else w.reject(new Error(reply.error));
  };
  return { scoring, onReply };
}
