/**
 * world.ts — src/world's pitch shift with its analysis and synthesis on the
 * GPU (the graphs of bench/gpu/world_graphs.py).
 *
 *   const world = await loadGpuWorld();
 *   const plan = worldPlan(x, 48000, harvestRaw(x, 48000, { framePeriod: WORLD_FRAME_MS }).f0, ratio);
 *   const y = await world.shift(x, 48000, plan);
 *
 * Two halves, so that the bench's workers do theirs and the thread that owns
 * the device does only the runs:
 *
 *   worldPlan (any thread)   what the library computes sample by sample and
 *                            the graphs take as given: the f0 per frame, the
 *                            pulses of the shifted f0 (the library's own
 *                            getTimeBase) and the noise they draw from
 *                            (the library's generator, in its order)
 *   GpuWorld.shift (device)  CheapTrick and D4C of x at that f0, then one
 *                            synthesis run per WORLD_PULSES pulses, the
 *                            last one on the small graph when no more
 *                            than WORLD_PULSES_SMALL are left
 *
 * The result is worldShift's in float32 (bench/gpu/check-world.ts measures
 * the difference).
 */

import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import * as ort from 'onnxruntime-node';
import { MAX_SECONDS } from '../corpora/prepare.ts';
import { getFFTSizeForCheapTrick } from '../../src/world/cheaptrick.ts';
import { kPi, Randn } from '../../src/world/common.ts';
import { getTimeBase } from '../../src/world/synthesis.ts';
import { gpuSession, onDevice } from './device.ts';
import { DEFAULT_GRAPH_DIR } from './dsp.ts';
import { WORLD_CLASSES, WORLD_F0_CAP, WORLD_FRAME_MS, WORLD_PULSES, WORLD_PULSES_SMALL } from './world-shape.ts';

/** Values per pulse row: lo, hi, a, vuv, delay, noise start, noise size, index. */
const PULSE_WIDTH = 8;

export interface WorldPlan {
  /** f0 per frame of WORLD_FRAME_MS, Hz (0 = unvoiced): what the input is analysed with. */
  f0: Float32Array;
  /** Pulse rows per run: WORLD_PULSES, or WORLD_PULSES_SMALL in the last run (its unused rows have a zero noise size). */
  pulses: Float32Array[];
  /** The noise the pulses draw from, by sample. */
  noise: Float32Array;
}

/**
 * The plan for shifting `x` by `ratio` (a number, or a curve per sample) with
 * `f0` as its track (one value per WORLD_FRAME_MS, 0 = unvoiced).
 */
export function worldPlan(x: Float32Array, sampleRate: number, f0: ArrayLike<number>, ratio: number | Float32Array): WorldPlan {
  const frames = f0.length;
  const fftSize = getFFTSizeForCheapTrick(sampleRate);
  const shifted = new Float64Array(frames);
  for (let i = 0; i < frames; i++) {
    if (f0[i] > WORLD_F0_CAP) throw new Error(`the WORLD graphs take f0 up to ${WORLD_F0_CAP} Hz, frame ${i} has ${f0[i].toFixed(1)}`);
    const at = Math.min(x.length - 1, Math.round(((i * WORLD_FRAME_MS) / 1000) * sampleRate));
    shifted[i] = f0[i] * (typeof ratio === 'number' ? ratio : ratio[at]);
  }
  const fp = WORLD_FRAME_MS / 1000;
  const tb = getTimeBase(shifted, sampleRate, fp, x.length, Math.trunc(sampleRate / fftSize) + 1);
  for (let p = WORLD_CLASSES; p < tb.count; p++) {
    if (tb.index[p] - tb.index[p - WORLD_CLASSES] < fftSize) {
      throw new Error(`the WORLD synthesis graph needs ${WORLD_CLASSES} pulses to span ${fftSize} samples; they span ${tb.index[p] - tb.index[p - WORLD_CLASSES]} at sample ${tb.index[p]}`);
    }
  }
  // Unused rows land past the signal and add nothing.
  const maxSamples = Math.round(MAX_SECONDS * sampleRate);
  const dump = [0, 0, 0, 0, 0, 0, 0, maxSamples + fftSize - 1];
  const pulses: Float32Array[] = [];
  for (let first = 0, size = 0; first < Math.max(1, tb.count); first += size) {
    size = tb.count - first > WORLD_PULSES_SMALL ? WORLD_PULSES : WORLD_PULSES_SMALL;
    const slots = size / WORLD_CLASSES;
    const rows = new Float32Array(size * PULSE_WIDTH);
    for (let k = 0; k < size; k++) {
      const p = first + k;
      // The graph's rows are class by class: a class is every WORLD_CLASSES-th pulse.
      const r = (k % WORLD_CLASSES) * slots + Math.floor(k / WORLD_CLASSES);
      if (p >= tb.count) {
        rows.set(dump, r * PULSE_WIDTH);
        continue;
      }
      const t = tb.locations[p] / fp;
      const lo = Math.min(frames - 1, Math.floor(t));
      const hi = Math.min(frames - 1, Math.ceil(t));
      const index = tb.index[p];
      rows.set(
        [lo, hi, lo === hi ? 0 : t - lo, tb.vuv[index], (2 * kPi * tb.shift[p] * sampleRate) / fftSize, index - tb.index[0], tb.index[Math.min(tb.count - 1, p + 1)] - index, index],
        r * PULSE_WIDTH,
      );
    }
    pulses.push(rows);
  }
  // The library draws each pulse's noise in turn: one value per sample between the first pulse and the last.
  const noise = new Float32Array(maxSamples + fftSize);
  const randn = new Randn();
  const drawn = tb.count > 0 ? tb.index[tb.count - 1] - tb.index[0] : 0;
  for (let i = 0; i < drawn; i++) noise[i] = randn.next();
  return { f0: Float32Array.from(f0), pulses, noise };
}

/** CheapTrick's envelope and D4C's aperiodicity of a signal, as the synthesis graphs take them. */
export interface WorldAnalysis {
  /** frames × bins (fftSize / 2 + 1). */
  sp: ort.Tensor;
  /**
   * frames × (D4C's bands + 1): each band's aperiodicity in dB, then 1 where D4C calls the frame periodic.
   * d4c()'s value per bin is its interpolation over frequency, which the synthesis graphs do.
   */
  ap: ort.Tensor;
}

export interface GpuWorld {
  /** cheapTrick and d4c of `x` at `f0` (one value per WORLD_FRAME_MS, 0 = unvoiced). */
  analyse(x: Float32Array, sampleRate: number, f0: Float32Array): Promise<WorldAnalysis>;
  /** worldSynthesis of an analysis with a plan's pulses, `length` samples. */
  synthesise(analysis: WorldAnalysis, sampleRate: number, plan: WorldPlan, length: number): Promise<Float32Array>;
  /** worldShift(x, sampleRate, ratio) for the plan made with that ratio. */
  shift(x: Float32Array, sampleRate: number, plan: WorldPlan): Promise<Float32Array>;
  /** Release the sessions and their GPU memory (the graphs of a sample rate hold about 3 GB). */
  close(): Promise<void>;
}

export async function loadGpuWorld(dir: string = DEFAULT_GRAPH_DIR): Promise<GpuWorld> {
  const shapes = new Map<number, { maxSamples: number; frames: number }>();
  const shapeOf = (sampleRate: number): { maxSamples: number; frames: number } => {
    let s = shapes.get(sampleRate);
    if (!s) {
      const file = join(dir, `tables_${sampleRate}.json`);
      if (!existsSync(file)) throw new Error(`no GPU tables ${file}: run bench/gpu/tables.ts and bench/gpu/world_graphs.py with --rates ${sampleRate}`);
      const t = JSON.parse(readFileSync(file, 'utf8')) as { maxSamples: number; world: { frames: number } };
      shapes.set(sampleRate, (s = { maxSamples: t.maxSamples, frames: t.world.frames }));
    }
    return s;
  };
  const sessions = new Map<string, Promise<ort.InferenceSession>>();
  const session = (kind: string, sampleRate: number): Promise<ort.InferenceSession> => {
    const file = join(dir, `world_${kind}_${sampleRate}.onnx`);
    let s = sessions.get(file);
    if (!s) {
      if (!existsSync(file)) throw new Error(`no GPU graph ${file}: run bench/gpu/world_graphs.py --rates ${sampleRate}`);
      sessions.set(file, (s = gpuSession(file)));
    }
    return s;
  };

  const analyse = async (x: Float32Array, sampleRate: number, f0: Float32Array): Promise<WorldAnalysis> => {
    const { maxSamples, frames } = shapeOf(sampleRate);
    if (x.length > maxSamples) throw new Error(`the WORLD graphs take up to ${maxSamples} samples, got ${x.length}`);
    const padded = new Float32Array(maxSamples);
    padded.set(x);
    const track = new Float32Array(frames);
    track.set(f0);
    const feeds = {
      x: new ort.Tensor('float32', padded, [1, maxSamples]),
      length: new ort.Tensor('int64', BigInt64Array.of(BigInt(x.length)), []),
      f0: new ort.Tensor('float32', track, [frames]),
    };
    const { sp, ap } = await onDevice('world_analysis', async () => (await session('analysis', sampleRate)).run(feeds));
    return { sp, ap };
  };

  const synthesise = async (analysis: WorldAnalysis, sampleRate: number, plan: WorldPlan, length: number): Promise<Float32Array> => {
    const noise = new ort.Tensor('float32', plan.noise, [plan.noise.length]);
    let y: Float32Array | undefined;
    for (const rows of plan.pulses) {
      const size = rows.length / PULSE_WIDTH;
      const feeds = { ...analysis, noise, pulses: new ort.Tensor('float32', rows, [size, PULSE_WIDTH]) };
      const kind = size === WORLD_PULSES ? 'synth' : 'synth_small';
      const out = (await onDevice(`world_${kind}`, async () => (await session(kind, sampleRate)).run(feeds))).y.data as Float32Array;
      if (y) for (let i = 0; i < length; i++) y[i] += out[i];
      else y = out.subarray(0, length);
    }
    return y!;
  };

  return {
    analyse,
    synthesise,
    shift: async (x, sampleRate, plan) => synthesise(await analyse(x, sampleRate, plan.f0), sampleRate, plan, x.length),
    async close() {
      for (const s of sessions.values()) await (await s).release();
      sessions.clear();
    },
  };
}
