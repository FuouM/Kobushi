/**
 * psola.ts — src/psola.ts's pitch shift (the bench's `psola`, and the
 * residual shift of its `lpc`) on the GPU (the graph of
 * bench/gpu/psola_graphs.py).
 *
 *   const device = await loadPsolaDevice();       // the thread that owns the GPU
 *   const y = await psolaOn(device)(x, 48000, 7, track);
 *
 * The pitch marks and the grains' layout are a chain from mark to mark
 * (each mark is aligned on the one before it), laid out on the CPU by the
 * library's own psolaGrains; the overlap-add, with its 16-tap interpolation
 * of every voiced sample, is the graph's.
 */

import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import * as ort from 'onnxruntime-node';
import { semitonesToRatio, type F0Track } from '../../src/index.ts';
import { GRAIN_PHASES, psolaGrains, type PsolaGrain, type PsolaGrains } from '../../src/psola.ts';
import { gpuSession, runOnDevice, type GpuSession } from './device.ts';
import { DEFAULT_GRAPH_DIR } from './dsp.ts';

/** The `psola` section of tables_<sr>.json (bench/gpu/tables.ts psolaTables), without the interpolator. */
export interface PsolaShape {
  voicedClasses: number;
  voicedGrains: number;
  unvoicedClasses: number;
  unvoicedGrains: number;
}

/** The graph's grain inputs (bench/gpu/psola_graphs.py's names), [classes, grains] each, row-major. */
export interface PsolaPlan {
  vstart: Int32Array;
  vend: Int32Array;
  vdst: Int32Array;
  vshift: Int32Array;
  vphase: Int32Array;
  vfrac: Float32Array;
  vleft: Float32Array;
  vright: Float32Array;
  vgain: Float32Array;
  ustart: Int32Array;
  uend: Int32Array;
  upos: Int32Array;
  uleft: Float32Array;
  uright: Float32Array;
}

export interface PsolaDevice {
  /** psolaRender(x, grains) from the plan: `x.length` samples. */
  render(x: Float32Array, sampleRate: number, plan: PsolaPlan): Promise<Float32Array>;
  close(): Promise<void>;
}

export function psolaShapes(dir: string = DEFAULT_GRAPH_DIR): (sampleRate: number) => { maxSamples: number; psola: PsolaShape } {
  const known = new Map<number, { maxSamples: number; psola: PsolaShape }>();
  return (sampleRate) => {
    let s = known.get(sampleRate);
    if (!s) {
      const file = join(dir, `tables_${sampleRate}.json`);
      if (!existsSync(file)) throw new Error(`no GPU tables ${file}: run bench/gpu/tables.ts and bench/gpu/psola_graphs.py with --rates ${sampleRate}`);
      const t = JSON.parse(readFileSync(file, 'utf8')) as { maxSamples: number; psola?: PsolaShape };
      if (!t.psola) throw new Error(`${file} has no psola section: run bench/gpu/tables.ts and bench/gpu/psola_graphs.py with --rates ${sampleRate}`);
      known.set(sampleRate, (s = { maxSamples: t.maxSamples, psola: t.psola }));
    }
    return s;
  };
}

export async function loadPsolaDevice(dir: string = DEFAULT_GRAPH_DIR): Promise<PsolaDevice> {
  const shapeOf = psolaShapes(dir);
  const sessions = new Map<number, Promise<GpuSession>>();
  return {
    async render(x, sampleRate, plan) {
      const { maxSamples, psola: p } = shapeOf(sampleRate);
      if (x.length > maxSamples) throw new Error(`the PSOLA graph takes up to ${maxSamples} samples, got ${x.length}`);
      let session = sessions.get(sampleRate);
      if (!session) {
        const file = join(dir, `psola_${sampleRate}.onnx`);
        if (!existsSync(file)) throw new Error(`no GPU graph ${file}: run bench/gpu/psola_graphs.py --rates ${sampleRate}`);
        sessions.set(sampleRate, (session = gpuSession(file)));
      }
      const padded = new Float32Array(maxSamples);
      padded.set(x);
      const voiced = [p.voicedClasses, p.voicedGrains];
      const unvoiced = [p.unvoicedClasses, p.unvoicedGrains];
      const feeds: Record<string, ort.Tensor> = {
        x: new ort.Tensor('float32', padded, [maxSamples]),
        length: new ort.Tensor('float32', Float32Array.of(x.length), []),
      };
      for (const [name, data] of Object.entries(plan) as [keyof PsolaPlan, Int32Array | Float32Array][]) {
        const dims = name.startsWith('v') ? voiced : unvoiced;
        feeds[name] = data instanceof Int32Array ? new ort.Tensor('int32', data, dims) : new ort.Tensor('float32', data, dims);
      }
      const out = await runOnDevice('psola', session, feeds);
      // A copy of its own length: a view would take the graph's whole output across a worker boundary.
      return (out.y.data as Float32Array).slice(0, x.length);
    },
    async close() {
      for (const s of sessions.values()) await (await s).release();
      sessions.clear();
    },
  };
}

/**
 * Grains in classes: each grain goes to the class whose last grain ended
 * earliest, and must start after that end (grains come in order of their
 * starts, so a class's grains stay in order). Grains that cover no sample are
 * left out (they add nothing).
 */
function classes(
  grains: PsolaGrain[],
  extent: (g: PsolaGrain) => [number, number],
  count: number,
  slots: number,
  kind: string,
  fill: (slot: number, g: PsolaGrain, start: number, end: number) => void,
  empty: (slot: number) => void,
): void {
  const ends = new Float64Array(count).fill(-1);
  const used = new Int32Array(count);
  for (const g of grains) {
    const [start, end] = extent(g);
    if (end < start) continue;
    let c = 0;
    for (let k = 1; k < count; k++) if (ends[k] < ends[c]) c = k;
    if (start <= ends[c]) throw new Error(`the PSOLA graph keeps ${count} ${kind} grains in flight; the grain at ${g.dst.toFixed(1)} overlaps ${count} others`);
    if (used[c] === slots) throw new Error(`the PSOLA graph holds ${slots * count} ${kind} grains, the shift needs more`);
    fill(c * slots + used[c]++, g, start, end);
    ends[c] = end;
  }
  for (let c = 0; c < count; c++) for (let s = used[c]; s < slots; s++) empty(c * slots + s);
}

/** The graph's inputs for psolaGrains' layout on `length` samples. */
export function psolaPlan(grains: PsolaGrains, length: number, p: PsolaShape): PsolaPlan {
  if (grains.shape !== 'hann' || grains.formant !== 1) throw new Error(`the PSOLA graph renders Hann grains with formants kept; got ${grains.shape}, formant ${grains.formant}`);
  const nv = p.voicedClasses * p.voicedGrains;
  const nu = p.unvoicedClasses * p.unvoicedGrains;
  const plan: PsolaPlan = {
    vstart: new Int32Array(nv),
    vend: new Int32Array(nv),
    vdst: new Int32Array(nv),
    vshift: new Int32Array(nv),
    vphase: new Int32Array(nv),
    vfrac: new Float32Array(nv),
    vleft: new Float32Array(nv).fill(1),
    vright: new Float32Array(nv).fill(1),
    vgain: new Float32Array(nv),
    ustart: new Int32Array(nu),
    uend: new Int32Array(nu),
    upos: new Int32Array(nu),
    uleft: new Float32Array(nu).fill(1),
    uright: new Float32Array(nu).fill(1),
  };
  // overlapAddGrain's reach for formant 1: fractional grains from ceil(dst - left) to floor(dst + right), whole ones (unvoiced: src = dst, whole) from dst - floor(left) to dst + floor(right).
  classes(
    grains.voiced,
    (g) => [Math.max(0, Math.ceil(g.dst - g.left)), Math.min(length - 1, Math.floor(g.dst + g.right))],
    p.voicedClasses,
    p.voicedGrains,
    'voiced',
    (s, g, start, end) => {
      const offset = g.src - g.dst;
      const whole = Math.floor(offset);
      plan.vstart[s] = start;
      plan.vend[s] = end;
      plan.vdst[s] = Math.floor(g.dst);
      plan.vfrac[s] = g.dst - plan.vdst[s];
      plan.vshift[s] = whole;
      plan.vphase[s] = Math.round((offset - whole) * GRAIN_PHASES);
      plan.vleft[s] = g.left;
      plan.vright[s] = g.right;
      plan.vgain[s] = g.gain;
    },
    (s) => {
      plan.vstart[s] = length;
      plan.vend[s] = -1;
    },
  );
  classes(
    grains.unvoiced,
    (g) => [Math.max(0, g.dst - Math.floor(g.left)), Math.min(length - 1, g.dst + Math.floor(g.right))],
    p.unvoicedClasses,
    p.unvoicedGrains,
    'unvoiced',
    (s, g, start, end) => {
      plan.ustart[s] = start;
      plan.uend[s] = end;
      plan.upos[s] = g.dst;
      plan.uleft[s] = g.left;
      plan.uright[s] = g.right;
    },
    (s) => {
      plan.ustart[s] = length;
      plan.uend[s] = -1;
    },
  );
  return plan;
}

/** pitchShift(x, sampleRate, semitones, { method: 'psola', f0: track }) with the overlap-add run by `device`. */
export function psolaOn(
  device: Pick<PsolaDevice, 'render'>,
  dir: string = DEFAULT_GRAPH_DIR,
): (x: Float32Array, sampleRate: number, semitones: number, track: F0Track) => Promise<Float32Array> {
  const shapeOf = psolaShapes(dir);
  return async (x, sampleRate, semitones, track) => {
    const grains = psolaGrains(x, sampleRate, semitonesToRatio(semitones), { f0Track: track });
    if (!grains) return new Float32Array(x);
    return device.render(x, sampleRate, psolaPlan(grains, x.length, shapeOf(sampleRate).psola));
  };
}
