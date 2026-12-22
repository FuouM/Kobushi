/**
 * signalsmith.ts — src/signalsmith.ts's pitch shift (the bench's
 * `signalsmith`) on the GPU (the graphs of bench/gpu/signalsmith_graphs.py).
 *
 *   const shift = signalsmithOn(await loadSignalsmithDevice());
 *   const y = await shift(x, 48000, 7, track);
 *
 * Per shift: the graph computes, for every block, what the phase prediction
 * reads (the spectra, peaks, band map, formant envelope and twists: all from
 * the input); the CPU walks the prediction, a chain over blocks and, within
 * a block, over bands (the library's signalsmithPredict); the graph turns
 * the predicted spectra into the output.
 */

import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import * as ort from 'onnxruntime-node';
import { semitonesToRatio, type F0Track } from '../../src/index.ts';
import { SIGNALSMITH_NOISE_FLOOR, signalsmithPredict, type SignalsmithBlock } from '../../src/signalsmith.ts';
import { gpuSession, runOnDevice, type GpuSession } from './device.ts';
import { DEFAULT_GRAPH_DIR } from './dsp.ts';

/** The `signalsmith` section of tables_<sr>.json (bench/gpu/tables.ts signalsmithTables), without the window. */
interface SignalsmithShape {
  blockSize: number;
  interval: number;
  fftSize: number;
  longStep: number;
  firstBlock: number;
  blocks: number;
}

/** The analysis graph's inputs besides the signal (bench/gpu/signalsmith_graphs.py's names). */
export interface SignalsmithPlan {
  centre: Int32Array;
  mult: Float32Array;
  limit: Float32Array;
  base: Float32Array;
}

export interface SignalsmithDevice {
  /** Every block's SignalsmithBlock fields but `norm`, field after field, each [blocks, bands]. */
  analyse(x: Float32Array, sampleRate: number, plan: SignalsmithPlan): Promise<Float32Array>;
  /** The output from every block's spectrum ([blocks, bands] each): `length` samples. */
  synthesise(re: Float32Array, im: Float32Array, sampleRate: number, length: number): Promise<Float32Array>;
  close(): Promise<void>;
}

/** The library's default tonality limit, Hz (the command-line tool's). */
const TONALITY_HZ = 8000;

function shapes(dir: string): (sampleRate: number) => { maxSamples: number; signalsmith: SignalsmithShape } {
  const known = new Map<number, { maxSamples: number; signalsmith: SignalsmithShape }>();
  return (sampleRate) => {
    let s = known.get(sampleRate);
    if (!s) {
      const file = join(dir, `tables_${sampleRate}.json`);
      if (!existsSync(file)) throw new Error(`no GPU tables ${file}: run bench/gpu/tables.ts and bench/gpu/signalsmith_graphs.py with --rates ${sampleRate}`);
      const t = JSON.parse(readFileSync(file, 'utf8')) as { maxSamples: number; signalsmith?: SignalsmithShape };
      if (!t.signalsmith) throw new Error(`${file} has no signalsmith section: run bench/gpu/tables.ts and bench/gpu/signalsmith_graphs.py with --rates ${sampleRate}`);
      known.set(sampleRate, (s = { maxSamples: t.maxSamples, signalsmith: t.signalsmith }));
    }
    return s;
  };
}

export async function loadSignalsmithDevice(dir: string = DEFAULT_GRAPH_DIR): Promise<SignalsmithDevice> {
  const shapeOf = shapes(dir);
  const sessions = new Map<string, Promise<GpuSession>>();
  const session = (graph: string, sampleRate: number): Promise<GpuSession> => {
    const file = join(dir, `${graph}_${sampleRate}.onnx`);
    let s = sessions.get(file);
    if (!s) {
      if (!existsSync(file)) throw new Error(`no GPU graph ${file}: run bench/gpu/signalsmith_graphs.py --rates ${sampleRate}`);
      sessions.set(file, (s = gpuSession(file)));
    }
    return s;
  };
  return {
    async analyse(x, sampleRate, plan) {
      const { maxSamples, signalsmith: s } = shapeOf(sampleRate);
      if (x.length > maxSamples) throw new Error(`the Signalsmith graphs take up to ${maxSamples} samples, got ${x.length}`);
      const padded = new Float32Array(maxSamples);
      padded.set(x);
      const out = await runOnDevice('signalsmith_analysis', session('signalsmith_analysis', sampleRate), {
        x: new ort.Tensor('float32', padded, [maxSamples]),
        centre: new ort.Tensor('int32', plan.centre, [s.blocks + 1]),
        mult: new ort.Tensor('float32', plan.mult, [s.blocks]),
        limit: new ort.Tensor('float32', plan.limit, [s.blocks]),
        base: new ort.Tensor('float32', plan.base, [s.blocks]),
      });
      return out.blocks.data as Float32Array;
    },
    async synthesise(re, im, sampleRate, length) {
      const { signalsmith: s } = shapeOf(sampleRate);
      const dims = [s.blocks, s.fftSize / 2];
      const out = await runOnDevice('signalsmith_synthesis', session('signalsmith_synthesis', sampleRate), {
        re: new ort.Tensor('float32', re, dims),
        im: new ort.Tensor('float32', im, dims),
      });
      // A copy of its own length: a view would take the graph's whole output across a worker boundary.
      return (out.y.data as Float32Array).slice(0, length);
    },
    async close() {
      for (const s of sessions.values()) await (await s).release();
      sessions.clear();
    },
  };
}

/** pitchShift(x, sampleRate, semitones, { method: 'signalsmith', f0: track }) with the graphs run by `device`. */
export function signalsmithOn(
  device: Pick<SignalsmithDevice, 'analyse' | 'synthesise'>,
  dir: string = DEFAULT_GRAPH_DIR,
): (x: Float32Array, sampleRate: number, semitones: number, track: F0Track) => Promise<Float32Array> {
  const shapeOf = shapes(dir);
  return async (x, sampleRate, semitones, track) => {
    const L = x.length;
    const { maxSamples, signalsmith: s } = shapeOf(sampleRate);
    if (L > maxSamples) throw new Error(`the Signalsmith graphs take up to ${maxSamples} samples, got ${L}`);
    const { blockSize: B, interval: H, fftSize: N, longStep, firstBlock: first, blocks: J } = s;
    const bands = N >> 1;
    const ratio = semitonesToRatio(semitones);
    // The library's blocks first .. ceil((L + B) / H), centred on j H; the graph's are first .. first + J - 1.
    const used = Math.ceil((L + B) / H) - first + 1;
    const plan: SignalsmithPlan = { centre: new Int32Array(J + 1), mult: new Float32Array(J).fill(ratio), limit: new Float32Array(J), base: new Float32Array(J) };
    plan.centre[0] = (first - 1) * H;
    const limit = TONALITY_HZ / sampleRate / Math.sqrt(ratio);
    for (let j = 0; j < J; j++) {
      const c = (first + j) * H;
      plan.centre[j + 1] = c;
      plan.limit[j] = limit;
      // The f0 at the block's centre (clamped into the signal) as the formant base, in bands; 0: the library's estimate.
      const cc = Math.max(0, Math.min(L - 1, c));
      const baseHz = track.f0[Math.max(0, Math.min(track.f0.length - 1, Math.round(cc / track.hop)))];
      if (baseHz > 0) plan.base[j] = (baseHz / sampleRate) * N - 0.5;
    }
    const fields = await device.analyse(x, sampleRate, plan);
    const size = J * bands;
    const norm = new Float32Array(bands);
    let prevEnergy: Float32Array = new Float32Array(bands);
    /** Block j's SignalsmithBlock: the analysis graph's fields, and `norm` from this and the previous block's energy. Called block after block. */
    const block = (j: number): SignalsmithBlock => {
      const f = (i: number) => fields.subarray(i * size + j * bands, i * size + (j + 1) * bands);
      const predEnergy = f(2);
      for (let b = 0; b < bands; b++) norm[b] = Math.max(prevEnergy[b], predEnergy[b]) + SIGNALSMITH_NOISE_FLOOR;
      prevEnergy = predEnergy;
      return { predRe: f(0), predIm: f(1), predEnergy, twistRe: f(3), twistIm: f(4), norm, downRe: f(5), downIm: f(6), downLongRe: f(7), downLongIm: f(8) };
    };
    const advanceCos = new Float64Array(bands);
    const advanceSin = new Float64Array(bands);
    for (let b = 0; b < bands; b++) {
      const a = ((b + 0.5) / N) * 2 * Math.PI * H;
      advanceCos[b] = Math.cos(a);
      advanceSin[b] = Math.sin(a);
    }
    const outRe = new Float64Array(bands);
    const outIm = new Float64Array(bands);
    const re = new Float32Array(size);
    const im = new Float32Array(size);
    for (let j = 0; j < used; j++) {
      signalsmithPredict(outRe, outIm, advanceCos, advanceSin, block(j), longStep);
      re.set(outRe, j * bands);
      im.set(outIm, j * bands);
    }
    return device.synthesise(re, im, sampleRate, L);
  };
}
