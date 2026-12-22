/**
 * wsola.ts — src/wsola.ts's pitch shift (the bench's `wsola`) on the GPU
 * (the graphs of bench/gpu/wsola_graphs.py).
 *
 *   const device = await loadWsolaDevice();       // the thread that owns the GPU
 *   const shift = wsolaOn(device);                // any thread (device calls reached over its boundary)
 *   const y = await shift(x, 48000, 7);
 *
 * Each frame's segment is the best match, near its nominal position, with
 * the natural continuation of the previous frame's segment: a chain. Per
 * shift:
 *
 *   wsolaOn (any thread)      the chain, by the library's own walk
 *                             (wsolaPositions): one search per frame
 *   WsolaDevice.synthesise    the overlap-add and the resampler
 *
 * A graph that searched ahead of the walk would have to search for every
 * position the previous frame can take (2 delta + 1 of them), over a
 * thousand times the walk's own work; that made it the bench's costliest
 * graph, so the search stays with the walk. The result is wsolaShift's
 * but for float32 rounding in the synthesis (bench/gpu/check-wsola.ts).
 */

import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import * as ort from 'onnxruntime-node';
import { semitonesToRatio } from '../../src/index.ts';
import { wsolaPadded, wsolaPositions } from '../../src/wsola.ts';
import { gpuSession, runOnDevice, type GpuSession } from './device.ts';
import { DEFAULT_GRAPH_DIR } from './dsp.ts';

/** The `wsola` section of tables_<sr>.json (bench/gpu/tables.ts wsolaTables), without the window. */
export interface WsolaShape {
  frameSize: number;
  hop: number;
  delta: number;
  /** Samples of the padded signal the graphs take. */
  padded: number;
  /** Smallest first: a shift runs on the first whose maxRatio holds its ratio. */
  sizes: { name: string; maxRatio: number; stretched: number; frames: number }[];
}

export interface WsolaTables {
  maxSamples: number;
  wsola: WsolaShape;
  /** The resampler's rolloff (the phase vocoder's section). */
  rolloff: number;
}

export function wsolaShapes(dir: string = DEFAULT_GRAPH_DIR): (sampleRate: number) => WsolaTables {
  const shapes = new Map<number, WsolaTables>();
  return (sampleRate) => {
    let s = shapes.get(sampleRate);
    if (!s) {
      const file = join(dir, `tables_${sampleRate}.json`);
      if (!existsSync(file)) throw new Error(`no GPU tables ${file}: run bench/gpu/tables.ts and bench/gpu/wsola_graphs.py with --rates ${sampleRate}`);
      const t = JSON.parse(readFileSync(file, 'utf8')) as { maxSamples: number; wsola?: WsolaShape; pv?: { rolloff: number } };
      if (!t.wsola || !t.pv) throw new Error(`${file} has no wsola section: run bench/gpu/tables.ts and bench/gpu/wsola_graphs.py with --rates ${sampleRate}`);
      shapes.set(sampleRate, (s = { maxSamples: t.maxSamples, wsola: t.wsola, rolloff: t.pv.rolloff }));
    }
    return s;
  };
}

/** The overlap-add and resampler's inputs besides the signal (bench/gpu/wsola_graphs.py's names). */
export interface WsolaSynthesis {
  /** `wsola_<size>`. */
  graph: string;
  pos: Int32Array;
  length: number;
  base: Int32Array;
  frac: Float32Array;
  fc: number;
}

export interface WsolaDevice {
  /** The shifted signal, `length` samples; `xpad` the padded signal. */
  synthesise(xpad: Float32Array, sampleRate: number, plan: WsolaSynthesis, length: number): Promise<Float32Array>;
  close(): Promise<void>;
}

export async function loadWsolaDevice(dir: string = DEFAULT_GRAPH_DIR): Promise<WsolaDevice> {
  const shapeOf = wsolaShapes(dir);
  const sessions = new Map<string, Promise<GpuSession>>();
  const session = (graph: string, sampleRate: number): Promise<GpuSession> => {
    const file = join(dir, `${graph}_${sampleRate}.onnx`);
    let s = sessions.get(file);
    if (!s) {
      if (!existsSync(file)) throw new Error(`no GPU graph ${file}: run bench/gpu/wsola_graphs.py --rates ${sampleRate}`);
      sessions.set(file, (s = gpuSession(file)));
    }
    return s;
  };
  const signal = (xpad: Float32Array, w: WsolaShape): ort.Tensor => {
    if (xpad.length > w.padded) throw new Error(`the WSOLA graphs take up to ${w.padded} padded samples, got ${xpad.length}`);
    const data = new Float32Array(w.padded);
    data.set(xpad);
    return new ort.Tensor('float32', data, [w.padded]);
  };
  return {
    async synthesise(xpad, sampleRate, plan, length) {
      const { maxSamples, wsola: w } = shapeOf(sampleRate);
      const feeds = {
        x: signal(xpad, w),
        pos: new ort.Tensor('int32', plan.pos, [plan.pos.length]),
        length: new ort.Tensor('float32', Float32Array.of(plan.length), []),
        base: new ort.Tensor('int32', plan.base, [maxSamples]),
        frac: new ort.Tensor('float32', plan.frac, [maxSamples]),
        fc: new ort.Tensor('float32', Float32Array.of(plan.fc), []),
      };
      const out = await runOnDevice(plan.graph, session(plan.graph, sampleRate), feeds);
      // A copy of its own length: a view would take the graph's whole output across a worker boundary.
      return (out.y.data as Float32Array).slice(0, length);
    },
    async close() {
      for (const s of sessions.values()) await (await s).release();
      sessions.clear();
    },
  };
}

/** pitchShift(x, sampleRate, semitones, { method: 'wsola' }) with the graphs run by `device`. */
export function wsolaOn(device: Pick<WsolaDevice, 'synthesise'>, dir: string = DEFAULT_GRAPH_DIR): (x: Float32Array, sampleRate: number, semitones: number) => Promise<Float32Array> {
  const shapeOf = wsolaShapes(dir);
  return async (x, sampleRate, semitones) => {
    const ratio = semitonesToRatio(semitones);
    // wsolaShift: unity is a copy.
    if (ratio === 1) return new Float32Array(x);
    const { maxSamples, wsola: w, rolloff } = shapeOf(sampleRate);
    if (x.length > maxSamples) throw new Error(`the WSOLA graphs take up to ${maxSamples} samples, got ${x.length}`);
    const size = w.sizes.find((s) => ratio <= s.maxRatio);
    const largest = w.sizes[w.sizes.length - 1].maxRatio;
    if (!size || ratio < 1 / largest) throw new Error(`the WSOLA graphs take ratios ${1 / largest}..${largest}, got ${ratio}`);
    const { frameSize: N, hop: Hs, delta } = w;
    const xpad = wsolaPadded(x, N, delta);
    // wsolaStretch(x, sampleRate, ratio): frame k's nominal position k Hs / ratio.
    const Lo = Math.round(x.length * ratio);
    const Ha = Hs / ratio;
    const pos = new Int32Array(size.frames);
    pos.set(wsolaPositions(xpad, Math.ceil((Lo + N / 2) / Hs) + 1, (k) => k * Ha, { N, Hs, delta }));
    const baseAt = new Int32Array(maxSamples);
    const frac = new Float32Array(maxSamples);
    for (let m = 0; m < x.length; m++) {
      const at = m * ratio;
      baseAt[m] = Math.floor(at);
      frac[m] = at - baseAt[m];
    }
    const plan = { graph: `wsola_${size.name}`, pos, length: Lo, base: baseAt, frac, fc: Math.min(1, 1 / ratio) * rolloff };
    return device.synthesise(xpad, sampleRate, plan, x.length);
  };
}
