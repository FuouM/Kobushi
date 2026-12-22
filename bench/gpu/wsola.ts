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
 *   wsolaOn (any thread)      the frames' search ranges, in doubles
 *   WsolaDevice.coarse        the coarse search (every 4th lag on every 2nd
 *                             sample, the bulk of the search) for every
 *                             position the previous frame can have
 *   wsolaOn                   the walk along the chain: each frame looks up
 *                             its coarse winner for the previous frame's
 *                             position and refines it at full resolution
 *                             (9 lags) with the library's own Matcher
 *   WsolaDevice.synthesise    the overlap-add and the resampler
 *
 * The result is wsolaShift's but for winners decided below float32's
 * resolution (bench/gpu/check-wsola.ts measures the difference).
 */

import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import * as ort from 'onnxruntime-node';
import { semitonesToRatio } from '../../src/index.ts';
import { withArena } from '../../src/wasm/signal.ts';
import { Matcher, wsolaPadded } from '../../src/wsola.ts';
import { gpuSession, runOnDevice } from './device.ts';
import { DEFAULT_GRAPH_DIR } from './dsp.ts';

/** The `wsola` section of tables_<sr>.json (bench/gpu/tables.ts wsolaTables), without the window. */
export interface WsolaShape {
  frameSize: number;
  hop: number;
  delta: number;
  coarseLength: number;
  candidates: number;
  domain: number;
  /** Frames per coarse run. */
  chunk: number;
  /** Samples of the padded signal the graphs take. */
  padded: number;
  /** Smallest first: a shift runs on the first whose maxRatio holds its ratio. */
  sizes: { maxRatio: number; stretched: number; frames: number }[];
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

/** The coarse searches of one shift: per searched frame its first template, first candidate and candidate count. */
export interface WsolaSearch {
  tmpl: Int32Array;
  lo: Int32Array;
  count: Int32Array;
}

/** The overlap-add and resampler's inputs besides the signal (bench/gpu/wsola_graphs.py's names). */
export interface WsolaSynthesis {
  /** `wsola_r<maxRatio>`. */
  graph: string;
  pos: Int32Array;
  length: number;
  base: Int32Array;
  frac: Float32Array;
  fc: number;
}

export interface WsolaDevice {
  /** The coarse winners (candidate indices) of every search, D per search, search after search; `xpad` the padded signal. */
  coarse(xpad: Float32Array, sampleRate: number, search: WsolaSearch): Promise<Int32Array>;
  /** The shifted signal, `length` samples. */
  synthesise(xpad: Float32Array, sampleRate: number, plan: WsolaSynthesis, length: number): Promise<Float32Array>;
  close(): Promise<void>;
}

export async function loadWsolaDevice(dir: string = DEFAULT_GRAPH_DIR): Promise<WsolaDevice> {
  const shapeOf = wsolaShapes(dir);
  const sessions = new Map<string, Promise<ort.InferenceSession>>();
  const session = (graph: string, sampleRate: number): Promise<ort.InferenceSession> => {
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
    async coarse(xpad, sampleRate, search) {
      const { wsola: w } = shapeOf(sampleRate);
      const x = signal(xpad, w);
      const loading = session('wsola_coarse', sampleRate);
      const n = search.tmpl.length;
      const best = new Int32Array(n * w.domain);
      const chunk = (a: Int32Array, from: number): ort.Tensor => {
        const data = new Int32Array(w.chunk);
        data.set(a.subarray(from, Math.min(n, from + w.chunk)));
        return new ort.Tensor('int32', data, [w.chunk]);
      };
      for (let from = 0; from < n; from += w.chunk) {
        const out = await runOnDevice('wsola_coarse', loading, { x, tmpl: chunk(search.tmpl, from), lo: chunk(search.lo, from), count: chunk(search.count, from) });
        const got = out.best.data as Int32Array;
        best.set(got.subarray(0, Math.min(w.chunk, n - from) * w.domain), from * w.domain);
      }
      return best;
    },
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
export function wsolaOn(device: Pick<WsolaDevice, 'coarse' | 'synthesise'>, dir: string = DEFAULT_GRAPH_DIR): (x: Float32Array, sampleRate: number, semitones: number) => Promise<Float32Array> {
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
    const Lp = xpad.length;
    // wsolaStretch(x, sampleRate, ratio): frame k's nominal position k Hs / ratio.
    const Lo = Math.round(x.length * ratio);
    const K = Math.ceil((Lo + N / 2) / Hs) + 1;
    const Ha = Hs / ratio;
    const lo = new Int32Array(K);
    const hi = new Int32Array(K);
    /** A frame's lowest position: the search's first lag, or its only position (frame 0, and frames past the padded end). */
    const base = new Int32Array(K);
    /** Searched frames: their index into the coarse winners, or -1. */
    const searched = new Int32Array(K).fill(-1);
    const tmpl: number[] = [];
    const first: number[] = [];
    const count: number[] = [];
    for (let k = 1; k < K; k++) {
      const nominal = Math.round(k * Ha);
      lo[k] = Math.max(0, nominal - delta);
      hi[k] = Math.min(Lp - N, nominal + delta);
      if (hi[k] < lo[k]) {
        base[k] = Math.max(0, Math.min(Lp - N, nominal));
        continue;
      }
      base[k] = lo[k];
      searched[k] = tmpl.length;
      tmpl.push(base[k - 1] + Hs);
      first.push(lo[k]);
      count.push(Math.floor((hi[k] - lo[k]) / 4) + 1);
    }
    const winners = await device.coarse(xpad, sampleRate, { tmpl: Int32Array.from(tmpl), lo: Int32Array.from(first), count: Int32Array.from(count) });
    const pos = new Int32Array(size.frames);
    withArena((m) => {
      const matcher = new Matcher(m, xpad, 'ncc', false);
      let prev = 0;
      for (let k = 1; k < K; k++) {
        const s = searched[k];
        if (s < 0) pos[k] = base[k];
        else pos[k] = matcher.fine(prev + Hs, N - Hs, lo[k], hi[k], lo[k] + 4 * winners[s * w.domain + prev - base[k - 1]]);
        prev = pos[k];
      }
    });
    const baseAt = new Int32Array(maxSamples);
    const frac = new Float32Array(maxSamples);
    for (let m = 0; m < x.length; m++) {
      const at = m * ratio;
      baseAt[m] = Math.floor(at);
      frac[m] = at - baseAt[m];
    }
    const plan = { graph: `wsola_r${size.maxRatio}`, pos, length: Lo, base: baseAt, frac, fc: Math.min(1, 1 / ratio) * rolloff };
    return device.synthesise(xpad, sampleRate, plan, x.length);
  };
}
