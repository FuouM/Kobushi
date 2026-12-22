/**
 * service.ts — GPU scoring for the benchmark's worker threads.
 *
 * The GPU sessions live in the main thread (`gpuService`); each worker gets a
 * `Scoring` (`gpuScoring`) that sends it a task's signals and finishes the
 * work on its own thread:
 *
 *   worker                                   main (one run at a time on the device)
 *   input(clip)       ── 'input' ──────────▶ analysis graph, picking, UTMOS; kept per clip key, with
 *                                            the input's side of the distances (reference graph)
 *   outputs(clip, ys) ── 'outputs' ────────▶ analysis graph, UTMOS, as one batch
 *                     ◀── raw tensors ─────
 *     picks periods, smooths, gates (src/yin.ts, bench/metrics.ts) in the worker
 *   roundTrips(...)   ── 'lsd' ────────────▶ log-spectral distance graph
 *   tracking.signals  ── 'shs' ────────────▶ SHS graph on a task's outputs (for the shift back);
 *                     ◀── candidates ──────   the Viterbi path runs in the worker (src/shs.ts)
 *   worldShift(x, st) ── 'world' ──────────▶ WORLD analysis of x (kept while the worker shifts the
 *     pulse plan in the worker                 same signal again) and synthesis (bench/gpu/world.ts)
 *   a shifter's device half ── 'device' ───▶ the named method of one of `Devices`: the worker runs
 *     (`remote`)                               the shifter's CPU stages around it (e.g. harvest.ts)
 *
 * The worker resamples to 16 kHz for UTMOS, runs its head on the encoder's
 * activations, and does the period picking, so the main thread only drives
 * the device.
 */

import type { MessagePort, Worker } from 'node:worker_threads';
import type { F0Track } from '../../src/yin.ts';
import type { Clip, PitchShifter } from '../types.ts';
import { expectedTrack, type InputAnalysis, type Scoring } from '../scoring.ts';
import { utmosInput } from '../utmos/index.ts';
import { loadUtmosHead, type Ssl, type UtmosEncoder } from '../utmos/gpu.ts';
import { analysisOf, shsTrackOf, type GpuDsp, type RawAnalysis, type RawShs, type Reference } from './dsp.ts';
import { harmonicOn, loadHarmonicDevice, type HarmonicDevice } from './harmonic.ts';
import { harvestOn, loadHarvestDevice, type HarvestDevice } from './harvest.ts';
import { loadLpcDevice, lpcOn, type LpcDevice } from './lpc.ts';
import { loadPsolaDevice, psolaOn, type PsolaDevice } from './psola.ts';
import { loadPvDevice, pvOn, type PvDevice } from './pv.ts';
import { loadSignalsmithDevice, signalsmithOn, type SignalsmithDevice } from './signalsmith.ts';
import { worldPlan, type GpuWorld, type WorldAnalysis, type WorldPlan } from './world.ts';
import { loadWsolaDevice, wsolaOn, type WsolaDevice } from './wsola.ts';

/** The device halves of the shifters' GPU ports: what a worker calls on the main thread by name. */
export interface Devices {
  harvest: HarvestDevice;
  pv: PvDevice;
  /** The phase vocoder's device again, for pghi's graphs alone: so they are released when pghi is done. */
  pghi: PvDevice;
  harmonic: HarmonicDevice;
  wsola: WsolaDevice;
  psola: PsolaDevice;
  lpc: LpcDevice;
  signalsmith: SignalsmithDevice;
}

/** The bench methods whose GPU ports run on each device half (bench/run.ts releases a half's sessions once none has tasks left). */
export const DEVICE_USERS: Record<keyof Devices, readonly string[]> = {
  harvest: ['world'],
  pv: ['pv', 'pv-formant'],
  pghi: ['pghi'],
  harmonic: ['whisp', 'hnm'],
  wsola: ['wsola'],
  psola: ['psola', 'lpc'],
  lpc: ['lpc'],
  signalsmith: ['signalsmith'],
};

export const loadDevices = async (): Promise<Devices> => ({
  harvest: await loadHarvestDevice(),
  pv: await loadPvDevice(),
  pghi: await loadPvDevice(),
  harmonic: await loadHarmonicDevice(),
  wsola: await loadWsolaDevice(),
  psola: await loadPsolaDevice(),
  lpc: await loadLpcDevice(),
  signalsmith: await loadSignalsmithDevice(),
});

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
  /** The clip's key: its input request came first. */
  key: string;
  sampleRate: number;
  rows: number;
  /** `rows` outputs of the input's length, row after row. */
  ys: Float32Array;
  /** The same outputs at 16 kHz, row after row, when UTMOS is on. */
  waves16?: Float32Array;
}

interface ShsRequest {
  kind: 'shs';
  sampleRate: number;
  rows: number;
  ys: Float32Array;
}

interface LsdRequest {
  kind: 'lsd';
  /** The clip's key: its input request came first. */
  key: string;
  sampleRate: number;
  rows: number;
  ys: Float32Array;
}

interface WorldRequest {
  kind: 'world';
  sampleRate: number;
  /** Names `x` within its worker: the same signal again reuses its analysis. */
  signal: number;
  x: Float32Array;
  plan: WorldPlan;
}

/** `method` of `Devices[device]` with `args`: plain typed arrays and numbers in, the same out. */
interface DeviceRequest {
  kind: 'device';
  device: keyof Devices;
  method: string;
  args: unknown[];
}

type Request = InputRequest | OutputsRequest | LsdRequest | ShsRequest | WorldRequest | DeviceRequest;

/** Worker → main; `gpu` numbers the request within its worker. */
export type GpuRequest = { gpu: number } & Request;

/** The input's own analysis (the worker applies the clip's reference f0). */
interface InputResult {
  track: F0Track;
  hnr: number;
  /** The UTMOS encoder's activations of the input, when UTMOS is on. */
  ssl?: Ssl;
  /** src/shs.ts shsPitch of the input, for the shifters that track with it, and the time it took, ms. */
  shs: F0Track;
  shsMs: number;
}

interface OutputsResult {
  raw: RawAnalysis;
  ssl?: Ssl;
}

/** Main → worker: the answer to request `gpuReply`, or why it failed. */
export interface GpuReply {
  gpuReply: number;
  result?: unknown;
  error?: string;
}

/**
 * Main thread: answers the workers' requests on the device. `encoder`: the UTMOS
 * encoder, when UTMOS is on. `onFailure` gets the first request that fails: a
 * GPU failure is the run's, not the task's (after a lost device every later
 * request fails too), so the caller should stop.
 */
export function gpuService(
  dsp: GpuDsp,
  world: GpuWorld,
  devices: Devices,
  encoder: UtmosEncoder | undefined,
  onFailure: (e: Error) => void,
): (worker: Worker, request: GpuRequest) => void {
  const inputs = new Map<string, Promise<InputResult>>();
  const references = new Map<string, Promise<Reference>>();
  const referenceOf = (key: string): Promise<Reference> => {
    const ref = references.get(key);
    if (!ref) throw new Error(`no input request for ${key} before its outputs`);
    return ref;
  };
  /** Each worker's latest WORLD analysis. */
  const analyses = new Map<Worker, { signal: number; analysis: Promise<WorldAnalysis> }>();
  const answer = (worker: Worker, r: GpuRequest): Promise<unknown> => {
    if (r.kind === 'device') {
      const methods = devices[r.device] as unknown as Record<string, (...args: unknown[]) => Promise<unknown>>;
      return methods[r.method](...r.args);
    }
    if (r.kind === 'world') {
      let kept = analyses.get(worker);
      if (kept?.signal !== r.signal) {
        kept = { signal: r.signal, analysis: world.analyse(r.x, r.sampleRate, r.plan.f0) };
        analyses.set(worker, kept);
      }
      return kept.analysis.then((a) => world.synthesise(a, r.sampleRate, r.plan, r.x.length));
    }
    if (r.kind === 'lsd') return referenceOf(r.key).then((ref) => dsp.lsd(ref, r.ys, r.rows));
    if (r.kind === 'shs') return dsp.shsRaw(r.ys, r.rows, r.sampleRate);
    if (r.kind === 'outputs') {
      return (async () => {
        const raw = await dsp.analyseRaw(await referenceOf(r.key), r.ys, r.rows);
        return { raw, ssl: r.waves16 ? await encoder!.encode(r.waves16, r.rows) : undefined };
      })();
    }
    let input = inputs.get(r.key);
    if (!input) {
      const reference = dsp.reference(r.x, r.sampleRate);
      references.set(r.key, reference);
      input = (async () => {
        const [a] = await dsp.analyse(await reference, r.x, 1);
        const t0 = performance.now();
        const [shs] = await dsp.shs(r.x, 1, r.sampleRate);
        const shsMs = performance.now() - t0;
        return { track: a.track, hnr: a.hnr, ssl: r.wave16 ? await encoder!.encode(r.wave16, 1) : undefined, shs, shsMs };
      })();
      inputs.set(r.key, input);
    }
    return input;
  };
  return (worker, request) => {
    answer(worker, request).then(
      // Moved, not copied: a copy costs this thread, which runs the device, as much again. An input's analysis is
      // kept here for the other workers on its clip; every other result is the request's own.
      (result) => worker.postMessage({ gpuReply: request.gpu, result } satisfies GpuReply, request.kind === 'input' ? [] : buffersOf(result)),
      (e: Error) => {
        worker.postMessage({ gpuReply: request.gpu, error: e.message } satisfies GpuReply);
        onFailure(new Error(`GPU request failed (${request.kind === 'device' ? `${request.device}.${request.method}` : `${request.kind}, ${request.sampleRate} Hz`}): ${e.message}`));
      },
    );
  };
}

/** The distinct buffers of the typed arrays in `value` (in arrays and plain objects, at any depth). */
function buffersOf(value: unknown, into = new Set<ArrayBuffer>()): ArrayBuffer[] {
  if (ArrayBuffer.isView(value)) into.add(value.buffer as ArrayBuffer);
  else if (Array.isArray(value)) for (const v of value) buffersOf(v, into);
  else if (value && typeof value === 'object') for (const v of Object.values(value)) buffersOf(v, into);
  return [...into];
}

/**
 * Worker thread: a `Scoring` whose numbers come from the main thread's GPU
 * service, and `shifts`: the built-in methods (by id) whose GPU port replaces
 * the library's `shift`, with their CPU stages here (for `world`, Harvest's
 * and the pulse plan, once per signal for the f0).
 */
export function gpuScoring(
  port: MessagePort,
  mos: boolean,
): { scoring: Scoring; shifts: Record<string, PitchShifter['shift']>; onReply: (reply: GpuReply) => void } {
  const waiting = new Map<number, { resolve: (v: never) => void; reject: (e: Error) => void }>();
  let next = 0;
  // Executor form: Promise.withResolvers is ES2024, and the project's lib is ES2022.
  /** `moved`: buffers made for this request, handed over instead of copied (the main thread runs the device). */
  const ask = <T>(request: Request, moved: ArrayBuffer[] = []): Promise<T> =>
    new Promise<T>((resolve, reject) => {
      const gpu = next++;
      waiting.set(gpu, { resolve: resolve as (v: never) => void, reject });
      port.postMessage({ gpu, ...request } satisfies GpuRequest, moved);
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
  const head = mos ? loadUtmosHead() : undefined;
  const scores = async (ssl: Ssl | undefined, rows: number): Promise<Float32Array> => (ssl ? (await head!)(ssl) : new Float32Array(rows).fill(NaN));
  const inputs = new Map<string, Promise<InputResult & { mos: number }>>();
  const inputOf = (clip: Clip, key: string): Promise<InputResult & { mos: number }> => {
    let r = inputs.get(key);
    if (!r) {
      const { signal: x, sampleRate } = clip;
      r = ask<InputResult>({ kind: 'input', key, sampleRate, x, wave16: mos ? utmosInput(x, sampleRate) : undefined }).then(async (a) => ({ ...a, mos: (await scores(a.ssl, 1))[0] }));
      inputs.set(key, r);
    }
    return r;
  };
  const scoring: Scoring = {
    mos,
    tracking: {
      async input(clip, key) {
        const r = await inputOf(clip, key);
        return { track: r.shs, ms: r.shsMs };
      },
      async signals(sampleRate, ys) {
        const flat = concat(ys);
        const raw = await ask<RawShs>({ kind: 'shs', sampleRate, rows: ys.length, ys: flat }, [flat.buffer as ArrayBuffer]);
        return ys.map((y, b) => shsTrackOf(raw, b, y, sampleRate));
      },
    },
    async input(clip: Clip, key: string): Promise<InputAnalysis> {
      const r = await inputOf(clip, key);
      return { track: expectedTrack(clip, r.track), hnr: r.hnr, mos: r.mos };
    },
    async outputs(clip, key, ys) {
      const { sampleRate } = clip;
      const waves16 = mos ? concat(ys.map((y) => utmosInput(y, sampleRate))) : undefined;
      const flat = concat(ys);
      const moved = waves16 ? [flat.buffer as ArrayBuffer, waves16.buffer as ArrayBuffer] : [flat.buffer as ArrayBuffer];
      const r = await ask<OutputsResult>({ kind: 'outputs', key, sampleRate, rows: ys.length, ys: flat, waves16 }, moved);
      const mosOf = await scores(r.ssl, ys.length);
      return ys.map((_, b) => ({ ...analysisOf(r.raw, b, sampleRate), mos: mosOf[b] }));
    },
    async roundTrips(clip, key, backs) {
      const flat = concat(backs);
      const r = await ask<Float32Array>({ kind: 'lsd', key, sampleRate: clip.sampleRate, rows: backs.length, ys: flat }, [flat.buffer as ArrayBuffer]);
      return Array.from(r);
    },
  };
  /** A device half as seen from here: every method is a request to the main thread. */
  const remote = <K extends keyof Devices>(device: K): Devices[K] =>
    new Proxy({}, { get: (_, method: string) => (...args: unknown[]) => ask({ kind: 'device', device, method, args }) }) as Devices[K];
  const harvest = harvestOn(remote('harvest'));
  const signals = new WeakMap<Float32Array, { signal: number; f0: Promise<Float64Array> }>();
  let nextSignal = 0;
  const worldShift = async (x: Float32Array, sampleRate: number, semitones: number): Promise<Float32Array> => {
    let s = signals.get(x);
    if (!s) {
      s = { signal: nextSignal++, f0: harvest(x, sampleRate) };
      signals.set(x, s);
    }
    return ask<Float32Array>({ kind: 'world', sampleRate, signal: s.signal, x, plan: worldPlan(x, sampleRate, await s.f0, Math.pow(2, semitones / 12)) });
  };
  const pv = pvOn(remote('pv'));
  const pghi = pvOn(remote('pghi'));
  const harmonic = harmonicOn(remote('harmonic'));
  const wsola = wsolaOn(remote('wsola'));
  const psola = psolaOn(remote('psola'));
  const lpc = lpcOn(remote('lpc'), remote('psola'));
  const signalsmith = signalsmithOn(remote('signalsmith'));
  /** whisp and hnm track with SHS (PitchShifter.tracker): the bench's tracking hands every shift its input's track. */
  const tracked = (id: string, f0: F0Track | undefined): F0Track => {
    if (!f0) throw new Error(`${id} on the GPU takes its f0 track from the bench's tracking; none was passed`);
    return f0;
  };
  const shifts: Record<string, PitchShifter['shift']> = {
    world: worldShift,
    pv: (x, sampleRate, semitones) => pv(x, sampleRate, semitones, 'pv'),
    'pv-formant': (x, sampleRate, semitones, f0) => pv(x, sampleRate, semitones, 'pv-formant', f0),
    pghi: (x, sampleRate, semitones, f0) => pghi(x, sampleRate, semitones, 'pghi', f0),
    wsola,
    psola: (x, sampleRate, semitones, f0) => psola(x, sampleRate, semitones, tracked('psola', f0)),
    lpc: (x, sampleRate, semitones, f0) => lpc(x, sampleRate, semitones, tracked('lpc', f0)),
    signalsmith: (x, sampleRate, semitones, f0) => signalsmith(x, sampleRate, semitones, tracked('signalsmith', f0)),
    whisp: (x, sampleRate, semitones, f0) => harmonic.whisp(x, sampleRate, semitones, tracked('whisp', f0)),
    hnm: (x, sampleRate, semitones, f0) => harmonic.hnm(x, sampleRate, semitones, tracked('hnm', f0)),
  };
  const onReply = (reply: GpuReply): void => {
    const w = waiting.get(reply.gpuReply)!;
    waiting.delete(reply.gpuReply);
    if (reply.error === undefined) w.resolve(reply.result as never);
    else w.reject(new Error(reply.error));
  };
  return { scoring, shifts, onReply };
}
