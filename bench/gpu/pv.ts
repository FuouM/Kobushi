/**
 * pv.ts — src/phaseVocoder.ts's pitch shift (the bench's `pv`, `pv-formant`
 * and `pghi`) on the GPU (the graphs of bench/gpu/pv_graphs.py and
 * bench/gpu/pghi_graphs.py, which take the same inputs).
 *
 *   const device = await loadPvDevice();          // the thread that owns the GPU
 *   const shift = pvOn(device);                   // any thread (device.run reached over its boundary)
 *   const y = await shift(x, 48000, 7, 'pv-formant', track);
 *
 * Two halves, so that the bench's workers do theirs and the thread that owns
 * the device does only the run:
 *
 *   pvOn (any thread)       what float32 cannot hold, computed in doubles:
 *                           where each frame starts (round(k·Hs / ratio)),
 *                           where each output sample reads the stretched
 *                           signal (m·ratio, whole and fraction apart), per
 *                           frame the f0 in bins as the bounds of the
 *                           harmonic search, per bin where ratio·b reads the
 *                           envelope
 *   PvDevice.run (device)   one run of the graph per shift: the frames'
 *                           spectra, the peaks and their regions, the phase
 *                           propagation, the envelope correction, the
 *                           overlap-add and the resampler
 *
 * The result is pvShift's in float32 (bench/gpu/check-pv.ts measures the
 * difference).
 */

import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import * as ort from 'onnxruntime-node';
import { semitonesToRatio, type F0Track } from '../../src/index.ts';
import { gpuSession, runOnDevice } from './device.ts';
import { DEFAULT_GRAPH_DIR } from './dsp.ts';

/** The `pv` section of tables_<sr>.json (bench/gpu/tables.ts pvTables), without the tables only the graph reads. */
export interface PvShape {
  fftSize: number;
  hop: number;
  /** The graphs' sizes, smallest first: a shift runs on the first whose maxRatio holds its ratio. */
  sizes: { maxRatio: number; frames: number }[];
  rolloff: number;
  harmonicReach: number;
  harmonicLevels: number;
}

export interface PvTables {
  maxSamples: number;
  pv: PvShape;
}

/** The fixed shapes of a sample rate's graph, read once per rate. */
export function pvShapes(dir: string = DEFAULT_GRAPH_DIR): (sampleRate: number) => PvTables {
  const shapes = new Map<number, PvTables>();
  return (sampleRate) => {
    let s = shapes.get(sampleRate);
    if (!s) {
      const file = join(dir, `tables_${sampleRate}.json`);
      if (!existsSync(file)) throw new Error(`no GPU tables ${file}: run bench/gpu/tables.ts and bench/gpu/pv_graphs.py with --rates ${sampleRate}`);
      const t = JSON.parse(readFileSync(file, 'utf8')) as { maxSamples: number; pv?: PvShape };
      if (!t.pv) throw new Error(`${file} has no pv section: run bench/gpu/tables.ts and bench/gpu/pv_graphs.py with --rates ${sampleRate}`);
      shapes.set(sampleRate, (s = { maxSamples: t.maxSamples, pv: t.pv }));
    }
    return s;
  };
}

/**
 * The graph's inputs besides the signal, by the names bench/gpu/pv_graphs.py
 * documents them under: typed arrays of the graph's fixed sizes and numbers,
 * so a plan crosses a worker boundary by structured clone.
 */
export interface PvPlan {
  /** The graph's name without the sample rate: `pv_r<maxRatio>` or `pghi_r<maxRatio>`. */
  graph: string;
  pos: Int32Array;
  ha: Float32Array;
  length: number;
  base: Int32Array;
  frac: Float32Array;
  fc: number;
  voiced: Float32Array;
  left: Int32Array;
  right: Int32Array;
  last: Float32Array;
  lo: Int32Array;
  hi: Int32Array;
  t: Float32Array;
  gain: Float32Array;
}

export interface PvDevice {
  /** One run of the plan's graph on `x` (padded to the graph's length here): the shifted signal, `x.length` samples. */
  run(x: Float32Array, sampleRate: number, plan: PvPlan): Promise<Float32Array>;
  /** Release the sessions and their GPU memory. */
  close(): Promise<void>;
}

export async function loadPvDevice(dir: string = DEFAULT_GRAPH_DIR): Promise<PvDevice> {
  const shapeOf = pvShapes(dir);
  const sessions = new Map<string, Promise<ort.InferenceSession>>();
  const session = (graph: string, sampleRate: number): Promise<ort.InferenceSession> => {
    const file = join(dir, `${graph}_${sampleRate}.onnx`);
    let s = sessions.get(file);
    if (!s) {
      if (!existsSync(file)) throw new Error(`no GPU graph ${file}: run bench/gpu/pv_graphs.py and bench/gpu/pghi_graphs.py --rates ${sampleRate}`);
      sessions.set(file, (s = gpuSession(file)));
    }
    return s;
  };
  return {
    async run(x, sampleRate, plan) {
      const { maxSamples, pv } = shapeOf(sampleRate);
      if (x.length > maxSamples) throw new Error(`the phase-vocoder graph takes up to ${maxSamples} samples, got ${x.length}`);
      const padded = new Float32Array(maxSamples);
      padded.set(x);
      const frames = [plan.pos.length];
      const bins = [pv.fftSize / 2 + 1];
      const feeds = {
        x: new ort.Tensor('float32', padded, [1, maxSamples]),
        pos: new ort.Tensor('int32', plan.pos, frames),
        ha: new ort.Tensor('float32', plan.ha, frames),
        length: new ort.Tensor('float32', Float32Array.of(plan.length), []),
        base: new ort.Tensor('int32', plan.base, [maxSamples]),
        frac: new ort.Tensor('float32', plan.frac, [maxSamples]),
        fc: new ort.Tensor('float32', Float32Array.of(plan.fc), []),
        voiced: new ort.Tensor('float32', plan.voiced, frames),
        left: new ort.Tensor('int32', plan.left, frames),
        right: new ort.Tensor('int32', plan.right, frames),
        last: new ort.Tensor('float32', plan.last, frames),
        lo: new ort.Tensor('int32', plan.lo, bins),
        hi: new ort.Tensor('int32', plan.hi, bins),
        t: new ort.Tensor('float32', plan.t, bins),
        gain: new ort.Tensor('float32', plan.gain, bins),
      };
      const out = await runOnDevice(plan.graph, session(plan.graph, sampleRate), feeds);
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
 * The plan of pvShift(x, sampleRate, ratio, { preserveFormants: track !== undefined, f0Track: track, phase })
 * for `length` samples.
 */
export function pvPlan(
  length: number,
  sampleRate: number,
  ratio: number,
  track: F0Track | undefined,
  phase: 'vocoder' | 'pghi',
  maxSamples: number,
  p: PvShape,
): PvPlan {
  const { fftSize: N, hop: Hs } = p;
  const size = p.sizes.find((s) => ratio <= s.maxRatio);
  const largest = p.sizes[p.sizes.length - 1].maxRatio;
  if (!size || ratio < 1 / largest) throw new Error(`the phase-vocoder graphs take ratios ${1 / largest}..${largest}, got ${ratio}`);
  const { frames } = size;
  const half = N >> 1;
  const bins = half + 1;
  const stretched = Math.round(length * ratio);
  /** pvStretchMapped's K; the graph's frames past it analyse the start again and land beyond `stretched`. */
  const used = Math.ceil((stretched + N) / Hs) + 1;
  const pos = new Int32Array(frames);
  const ha = new Float32Array(frames).fill(Hs);
  for (let k = 0; k < used; k++) {
    pos[k] = Math.round((k * Hs) / ratio);
    if (k > 0) ha[k] = Math.max(1, pos[k] - pos[k - 1]);
  }
  const base = new Int32Array(maxSamples);
  const frac = new Float32Array(maxSamples);
  for (let m = 0; m < length; m++) {
    const at = m * ratio;
    base[m] = Math.floor(at);
    frac[m] = at - base[m];
  }

  const voiced = new Float32Array(frames);
  const left = new Int32Array(frames);
  const right = new Int32Array(frames);
  const last = new Float32Array(frames).fill(-1);
  const lo = new Int32Array(bins);
  const hi = new Int32Array(bins);
  const t = new Float32Array(bins);
  const gain = new Float32Array(bins);
  if (!track) {
    // No envelope correction: the envelope read where it is, a gain of exactly 1.
    for (let b = 0; b < bins; b++) lo[b] = hi[b] = b;
    gain.fill(1);
  } else {
    /** Bins per table of running maxima in the graph. */
    const width = bins + p.harmonicReach;
    for (let k = 0; k < used; k++) {
      const i = Math.max(0, Math.min(track.f0.length - 1, Math.round(pos[k] / track.hop)));
      const f0 = track.voiced[i] ? track.f0[i] : 0;
      if (!(f0 > 0)) continue;
      // harmonicEnvelope's search after a peak at bin b: bins b + from .. b + to.
      const f0Bins = (f0 * N) / sampleRate;
      const w = Math.max(1, Math.round(0.3 * f0Bins));
      const from = Math.round(f0Bins - w);
      const to = Math.round(f0Bins + w);
      if (from < 1 || to > p.harmonicReach || f0Bins >= half - 1) {
        throw new Error(`the phase-vocoder graph searches harmonics 1..${p.harmonicReach} bins apart; frame ${k} has f0 ${f0.toFixed(1)} Hz (${from}..${to})`);
      }
      const level = 31 - Math.clz32(to - from + 1);
      if (level >= p.harmonicLevels) throw new Error(`the phase-vocoder graph holds ${p.harmonicLevels} window sizes; frame ${k} (f0 ${f0.toFixed(1)} Hz) needs ${level + 1}`);
      voiced[k] = 1;
      left[k] = level * width + from;
      right[k] = level * width + to - (1 << level) + 1;
      // The search goes on while peak + f0Bins < half − 1.
      let b = Math.ceil(half - 1 - f0Bins);
      while (b + f0Bins >= half - 1) b--;
      last[k] = b;
    }
    const loudness = Math.sqrt(ratio);
    for (let b = 0; b < bins; b++) {
      const src = b * ratio;
      if (src >= half) continue;
      lo[b] = Math.floor(src);
      hi[b] = Math.min(half, lo[b] + 1);
      t[b] = src - lo[b];
      gain[b] = loudness;
    }
  }
  const graph = `${phase === 'pghi' ? 'pghi' : 'pv'}_r${size.maxRatio}`;
  return { graph, pos, ha, length: stretched, base, frac, fc: Math.min(1, 1 / ratio) * p.rolloff, voiced, left, right, last, lo, hi, t, gain };
}

/** The bench's phase-vocoder methods: pghi is pv-formant with PGHI phases. */
export type PvMethod = 'pv' | 'pv-formant' | 'pghi';

/**
 * pitchShift(x, sampleRate, semitones, { method, f0: track }) with the graph run by `device`: one
 * device run per shift. `track` is the f0 the envelope is estimated with (pv-formant and pghi, where
 * it is required: the bench's tracking hands it over).
 */
export function pvOn(
  device: Pick<PvDevice, 'run'>,
  dir: string = DEFAULT_GRAPH_DIR,
): (x: Float32Array, sampleRate: number, semitones: number, method: PvMethod, track?: F0Track) => Promise<Float32Array> {
  const shapeOf = pvShapes(dir);
  return async (x, sampleRate, semitones, method, track) => {
    const ratio = semitonesToRatio(semitones);
    // pvShift: unity is a copy.
    if (ratio === 1) return new Float32Array(x);
    const { maxSamples, pv } = shapeOf(sampleRate);
    if (x.length > maxSamples) throw new Error(`the phase-vocoder graph takes up to ${maxSamples} samples, got ${x.length}`);
    const formant = method !== 'pv';
    if (formant && !track) throw new Error(`${method} on the GPU takes its f0 track from the bench; none was passed`);
    const phase = method === 'pghi' ? 'pghi' : 'vocoder';
    return device.run(x, sampleRate, pvPlan(x.length, sampleRate, ratio, formant ? track : undefined, phase, maxSamples, pv));
  };
}
