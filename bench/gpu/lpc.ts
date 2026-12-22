/**
 * lpc.ts — src/lpc.ts's pitch shift (the bench's `lpc`) on the GPU (the
 * graphs of bench/gpu/lpc_graphs.py and bench/gpu/psola_graphs.py).
 *
 *   const shift = lpcOn(await loadLpcDevice(), await loadPsolaDevice());
 *   const y = await shift(x, 48000, 7, track);
 *
 * Per input signal (kept for every shift of it): the frames' all-pole
 * models and the blocks' coefficients in float64 on the CPU (the library's
 * lpcFrames and lpcBlockCoefficients: in float32 they move the output by up
 * to -25 dB), the inverse filter on the GPU, the pitch marks moved onto the
 * residual (a chain from mark to mark) on the CPU. Per shift: the residual's
 * PSOLA grains laid out on the CPU and overlap-added on the GPU, then the
 * synthesis filter 1/A(z), a recursion from sample to sample, on the CPU
 * (the library's lpcSynthesise).
 */

import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import * as ort from 'onnxruntime-node';
import { semitonesToRatio, type F0Track } from '../../src/index.ts';
import { lpcBlockCoefficients, lpcFrames, lpcLayout, lpcResidualMarks, lpcSynthesise, preEmphasise, type LpcLayout } from '../../src/lpc.ts';
import { psolaGrains, type PitchMarks } from '../../src/psola.ts';
import { gpuSession, runOnDevice, type GpuSession } from './device.ts';
import { DEFAULT_GRAPH_DIR } from './dsp.ts';
import { psolaPlan, psolaShapes, type PsolaDevice } from './psola.ts';

export interface LpcDevice {
  /** The residual of `xp` (the pre-emphasised signal) under the blocks' coefficients a[1..p], block after block: `xp.length` samples. */
  inverseFilter(xp: Float32Array, sampleRate: number, a: Float32Array): Promise<Float32Array>;
  close(): Promise<void>;
}

/** The `lpc` section of tables_<sr>.json (lpcLayout of the longest clip). */
interface LpcShape {
  blocks: number;
  order: number;
}

function lpcShapes(dir: string): (sampleRate: number) => { maxSamples: number; lpc: LpcShape } {
  const known = new Map<number, { maxSamples: number; lpc: LpcShape }>();
  return (sampleRate) => {
    let s = known.get(sampleRate);
    if (!s) {
      const file = join(dir, `tables_${sampleRate}.json`);
      if (!existsSync(file)) throw new Error(`no GPU tables ${file}: run bench/gpu/tables.ts and bench/gpu/lpc_graphs.py with --rates ${sampleRate}`);
      const t = JSON.parse(readFileSync(file, 'utf8')) as { maxSamples: number; lpc?: LpcShape };
      if (!t.lpc) throw new Error(`${file} has no lpc section: run bench/gpu/tables.ts and bench/gpu/lpc_graphs.py with --rates ${sampleRate}`);
      known.set(sampleRate, (s = { maxSamples: t.maxSamples, lpc: t.lpc }));
    }
    return s;
  };
}

export async function loadLpcDevice(dir: string = DEFAULT_GRAPH_DIR): Promise<LpcDevice> {
  const shapeOf = lpcShapes(dir);
  const sessions = new Map<number, Promise<GpuSession>>();
  return {
    async inverseFilter(xp, sampleRate, a) {
      const { maxSamples, lpc } = shapeOf(sampleRate);
      if (xp.length > maxSamples) throw new Error(`the LPC graph takes up to ${maxSamples} samples, got ${xp.length}`);
      let session = sessions.get(sampleRate);
      if (!session) {
        const file = join(dir, `lpc_${sampleRate}.onnx`);
        if (!existsSync(file)) throw new Error(`no GPU graph ${file}: run bench/gpu/lpc_graphs.py --rates ${sampleRate}`);
        sessions.set(sampleRate, (session = gpuSession(file)));
      }
      const padded = new Float32Array(maxSamples);
      padded.set(xp);
      const coeffs = new Float32Array(lpc.blocks * lpc.order);
      coeffs.set(a);
      const out = await runOnDevice('lpc', session, {
        xp: new ort.Tensor('float32', padded, [maxSamples]),
        a: new ort.Tensor('float32', coeffs, [lpc.blocks, lpc.order]),
      });
      // A copy of its own length: a view would take the graph's whole output across a worker boundary.
      return (out.e.data as Float32Array).slice(0, xp.length);
    },
    async close() {
      for (const s of sessions.values()) await (await s).release();
      sessions.clear();
    },
  };
}

/** What every shift of one input shares. */
interface Analysis {
  layout: LpcLayout;
  e: Float32Array;
  coeffs: Float64Array[];
  marks: PitchMarks | undefined;
}

/**
 * pitchShift(x, sampleRate, semitones, { method: 'lpc', f0: track }) with the graphs run by the devices.
 * The analysis of an input is kept (by the array) for its later shifts.
 */
export function lpcOn(
  device: Pick<LpcDevice, 'inverseFilter'>,
  psola: Pick<PsolaDevice, 'render'>,
  dir: string = DEFAULT_GRAPH_DIR,
): (x: Float32Array, sampleRate: number, semitones: number, track: F0Track) => Promise<Float32Array> {
  const psolaShapeOf = psolaShapes(dir);
  const analyses = new WeakMap<Float32Array, Promise<Analysis>>();
  const analyse = async (x: Float32Array, sampleRate: number, track: F0Track): Promise<Analysis> => {
    const layout = lpcLayout(x.length, sampleRate);
    const xp = preEmphasise(x, layout.preEmphasis);
    const coeffs = lpcBlockCoefficients(
      lpcFrames(xp, sampleRate, layout).map((res) => res.k),
      layout,
    );
    const p = layout.order;
    const a = new Float32Array(coeffs.length * p);
    coeffs.forEach((c, b) => a.set(c.subarray(1), b * p));
    const e = await device.inverseFilter(Float32Array.from(xp), sampleRate, a);
    return { layout, e, coeffs, marks: lpcResidualMarks(x, e, sampleRate, track) };
  };
  return async (x, sampleRate, semitones, track) => {
    if (x.length === 0) return new Float32Array(0);
    let kept = analyses.get(x);
    if (!kept) analyses.set(x, (kept = analyse(x, sampleRate, track)));
    const { layout, e, coeffs, marks } = await kept;
    const grains = psolaGrains(e, sampleRate, semitonesToRatio(semitones), { f0Track: track, marks });
    const eShift = grains ? await psola.render(e, sampleRate, psolaPlan(grains, e.length, psolaShapeOf(sampleRate).psola)) : new Float32Array(e);
    return lpcSynthesise(eShift, coeffs, layout, null);
  };
}
