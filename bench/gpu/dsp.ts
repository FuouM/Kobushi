/**
 * dsp.ts — the benchmark's signal analysis on the GPU (ONNX Runtime, DirectML).
 *
 *   const gpu = await loadGpuDsp();                       // graphs from bench/gpu/graphs.py
 *   const [track] = await gpu.shs(y, 1, 48000);           // src/shs.ts shsPitch
 *   const ref = await gpu.reference(x, 48000);            // the input's side of the distances
 *   const [a] = await gpu.analyse(ref, ys, rows);         // per row of ys: a.track, a.hnr, a.envelope
 *
 * Each call takes `rows` signals of equal length, row after row in one
 * Float32Array (the outputs of one clip). The graphs have one fixed shape
 * (bench/gpu/graphs.py says why): signals are zero-padded to its length and
 * sent a fixed number of rows at a time, and only the frames that exist at
 * the true length are kept.
 *
 * The graphs do the frame-by-frame FFT work; what is cheap and decision-heavy
 * stays in the code the CPU path uses (YIN's parabolic refinement and smoothing
 * in src/yin.ts, SHS's Viterbi path in src/shs.ts, the HNR gating and the
 * distances' mean over active frames in bench/metrics.ts), so both paths
 * decide the same way from their numbers. The numbers themselves are float32
 * here and float64 on the CPU; bench/gpu/check.ts and check-shs.ts measure
 * the difference.
 *
 * One session per graph, on the shared device of bench/gpu/device.ts
 * (DirectML only, one run at a time across every session).
 */

import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as ort from 'onnxruntime-node';
import { smoothF0, yinFromPicks, yinLayout, type F0Track } from '../../src/yin.ts';
import { periodicity, shsGrid, shsTrack, type ShsCandidate } from '../../src/shs.ts';
import { F0_RANGE, POWER_FRAME, POWER_HOP, hnrFromPeaks, hnrLayout, meanOverActive } from '../metrics.ts';
import { gpuSession, runOnDevice, type GpuSession } from './device.ts';

export const DEFAULT_GRAPH_DIR = fileURLToPath(new URL('../../.scratch/models/gpu-dsp/', import.meta.url));

export interface GpuAnalysis {
  /** bench/metrics.ts f0Track of the signal. */
  track: F0Track;
  /** bench/metrics.ts harmonicsToNoise of the signal. */
  hnr: number;
  /** bench/metrics.ts envelopeDistance of the reference's input and the signal. */
  envelope: number;
}

/** The analysis graph's outputs, per row, before the CPU-side smoothing and gating (`analysisOf`). */
export interface RawAnalysis {
  /** YIN's period picks, frames × YIN_PICK_WIDTH (src/yin.ts yinFromPicks). */
  picks: Float32Array[];
  /** YIN window RMS per frame. */
  rms: Float32Array[];
  /** Peak normalised autocorrelation per 40 ms frame, and the frame's energy. */
  peak: Float32Array[];
  e0: Float32Array[];
  /** envelopeDistance from the reference's input. */
  envelope: Float32Array;
}

/** f0 track and harmonics-to-noise ratio of row `b`: the refinement, smoothing and gating the CPU path does. */
export function analysisOf(raw: RawAnalysis, b: number, sampleRate: number): GpuAnalysis {
  return {
    track: smoothF0(yinFromPicks(raw.picks[b], raw.rms[b], sampleRate, F0_RANGE)),
    hnr: hnrFromPeaks(raw.peak[b], raw.e0[b], sampleRate),
    envelope: raw.envelope[b],
  };
}

/** The SHS graph's outputs, per row, before the Viterbi path (`shsTrackOf`). */
export interface RawShs {
  /** Candidate frequency per frame and slot (two neighbouring axis points: at most one is a candidate), 0 where there is none. */
  f: Float32Array[];
  /** The candidate's subharmonic sum relative to the frame's best. */
  rel: Float32Array[];
  /** Its normalised cross-correlation one period later. */
  nc: Float32Array[];
  /** Frame levels. */
  levels: Float32Array[];
}

/**
 * src/shs.ts shsPitch of row `b`, whose samples are `y`: the candidates from
 * the graph, the track from the library's Viterbi path. The graph correlates
 * against zeros past the ends of the signal where the library shortens the
 * sum, so candidates of frames that reach an end get the library's own
 * `periodicity`.
 */
export function shsTrackOf(raw: RawShs, b: number, y: Float32Array, sampleRate: number): F0Track {
  const { hop, corrLen } = shsGrid(sampleRate);
  const levels = raw.levels[b];
  const slots = raw.f[b].length / levels.length;
  const candidates: ShsCandidate[][] = [];
  for (let fi = 0; fi < levels.length; fi++) {
    const start = fi * hop - (corrLen >> 1);
    const list: ShsCandidate[] = [];
    for (let c = fi * slots; c < (fi + 1) * slots; c++) {
      const f = raw.f[b][c];
      if (!(f > 0)) continue;
      const lag = Math.round(sampleRate / f);
      const whole = start >= 0 && start + lag + corrLen <= y.length;
      list.push({ f, v: raw.rel[b][c] * (whole ? raw.nc[b][c] : periodicity(y, start, corrLen, lag)) });
    }
    candidates.push(list);
  }
  return shsTrack(candidates, levels, hop, sampleRate);
}

/** The input's side of envelopeDistance and logSpectralDistance (bench/gpu/graphs.py reference_<sr>), as the distance graphs take it. */
export interface Reference {
  sampleRate: number;
  /** The input's length, samples. */
  length: number;
  envelope: ort.Tensor;
  lsd: ort.Tensor;
  /** Per frame of the graph's shape. */
  energy: Float32Array;
}

export interface GpuDsp {
  /** The SHS graph on each row of `y`; `shsTrackOf` turns a row into the track. */
  shsRaw(y: Float32Array, rows: number, sampleRate: number): Promise<RawShs>;
  /** src/shs.ts shsPitch of each row of `y`. */
  shs(y: Float32Array, rows: number, sampleRate: number): Promise<F0Track[]>;
  /** The input `x`'s side of the distances, for `analyse` and `lsd` against it. */
  reference(x: Float32Array, sampleRate: number): Promise<Reference>;
  /** The analysis graph on each row of `y` (as long as `ref`'s input x, or x itself); `analysisOf` turns a row into its numbers. */
  analyseRaw(ref: Reference, y: Float32Array, rows: number): Promise<RawAnalysis>;
  /** f0 track, harmonics-to-noise ratio and envelope distance to x of each row of `y`. */
  analyse(ref: Reference, y: Float32Array, rows: number): Promise<GpuAnalysis[]>;
  /** logSpectralDistance(x, row) for each row of `y`, `ref` x's reference; the rows have x's length. */
  lsd(ref: Reference, y: Float32Array, rows: number): Promise<Float32Array>;
  /** Release the sessions and their GPU memory (the graphs of a sample rate hold about 3 GB). */
  close(): Promise<void>;
}

/** The graphs' fixed shape for a sample rate (tables_<sr>.json of bench/gpu/tables.ts). */
interface Shape {
  maxSamples: number;
  batch: number;
}

export async function loadGpuDsp(dir: string = DEFAULT_GRAPH_DIR): Promise<GpuDsp> {
  const shapes = new Map<number, Shape>();
  const shapeOf = (sampleRate: number): Shape => {
    let s = shapes.get(sampleRate);
    if (!s) {
      const file = join(dir, `tables_${sampleRate}.json`);
      if (!existsSync(file)) throw new Error(`no GPU tables ${file}: run bench/gpu/tables.ts and bench/gpu/graphs.py with --rates ${sampleRate}`);
      const t = JSON.parse(readFileSync(file, 'utf8')) as Shape;
      shapes.set(sampleRate, (s = { maxSamples: t.maxSamples, batch: t.batch }));
    }
    return s;
  };
  const sessions = new Map<string, Promise<GpuSession>>();
  const session = (kind: string, sampleRate: number): Promise<GpuSession> => {
    const file = join(dir, `${kind}_${sampleRate}.onnx`);
    let s = sessions.get(file);
    if (!s) {
      if (!existsSync(file)) throw new Error(`no GPU graph ${file}: run bench/gpu/graphs.py --rates ${sampleRate}`);
      sessions.set(file, (s = gpuSession(file)));
    }
    return s;
  };

  /** `rows` signals of n samples as the graph's rows of maxSamples, zero-padded. */
  const padded = (y: Float32Array, from: number, rows: number, n: number, shape: Shape): ort.Tensor => {
    if (n > shape.maxSamples) throw new Error(`the GPU graphs take up to ${shape.maxSamples} samples, got ${n}`);
    const data = new Float32Array(shape.batch * shape.maxSamples);
    for (let r = 0; r < rows; r++) data.set(y.subarray((from + r) * n, (from + r + 1) * n), r * shape.maxSamples);
    return new ort.Tensor('float32', data, [shape.batch, shape.maxSamples]);
  };

  /**
   * Run `kind` on `y` a batch at a time; `collect` gets each run's outputs,
   * the rows it holds and the index of its first row.
   */
  const each = async (
    kind: string,
    y: Float32Array,
    rows: number,
    sampleRate: number,
    extra: Record<string, ort.Tensor>,
    collect: (out: Record<string, ort.Tensor>, count: number, first: number) => void,
  ): Promise<void> => {
    const shape = shapeOf(sampleRate);
    const n = y.length / rows;
    for (let first = 0; first < rows; first += shape.batch) {
      const count = Math.min(shape.batch, rows - first);
      const feeds = { ...extra, y: padded(y, first, count, n, shape) };
      collect(await runOnDevice(kind, session(kind, sampleRate), feeds), count, first);
    }
  };

  /** Row r's first `keep` frames of an output of [batch, frames, ...] as a view. */
  const rowOf = (t: ort.Tensor, r: number, keep: number): Float32Array => {
    const data = t.data as Float32Array;
    const perRow = data.length / t.dims[0];
    const perFrame = perRow / t.dims[1];
    return data.subarray(r * perRow, r * perRow + keep * perFrame);
  };

  /** The energy of the reference's frames that exist at the true length: the distances are means over the active ones. */
  const energyOf = (ref: Reference, y: Float32Array, rows: number): Float32Array => {
    const n = y.length / rows;
    if (n !== ref.length) throw new Error(`rows of ${n} samples against a reference of ${ref.length}`);
    return ref.energy.subarray(0, Math.max(0, Math.floor((n - POWER_FRAME) / POWER_HOP) + 1));
  };

  const analyseRaw = async (ref: Reference, y: Float32Array, rows: number): Promise<RawAnalysis> => {
    const { sampleRate } = ref;
    const energy = energyOf(ref, y, rows);
    const n = y.length / rows;
    const frames = Math.floor(n / yinLayout(sampleRate, F0_RANGE).hop) + 1;
    const h = hnrLayout(sampleRate);
    const hnrFrames = Math.max(0, Math.floor((n - h.segment) / h.step) + 1);
    const raw: RawAnalysis = { picks: [], rms: [], peak: [], e0: [], envelope: new Float32Array(rows) };
    await each('analysis', y, rows, sampleRate, { ref: ref.envelope }, (out, count, first) => {
      for (let r = 0; r < count; r++) {
        raw.picks.push(rowOf(out.picks, r, frames));
        raw.rms.push(rowOf(out.rms, r, frames));
        raw.peak.push(rowOf(out.hnr, r, hnrFrames));
        raw.e0.push(rowOf(out.e0, r, hnrFrames));
        raw.envelope[first + r] = meanOverActive(rowOf(out.envelope, r, energy.length), energy);
      }
    });
    return raw;
  };

  const shsRaw = async (y: Float32Array, rows: number, sampleRate: number): Promise<RawShs> => {
    const n = y.length / rows;
    const frames = Math.floor(n / shsGrid(sampleRate).hop) + 1;
    const raw: RawShs = { f: [], rel: [], nc: [], levels: [] };
    const length = new ort.Tensor('int64', BigInt64Array.of(BigInt(n)), []);
    await each('shs', y, rows, sampleRate, { length }, (out, count) => {
      for (let r = 0; r < count; r++) {
        raw.f.push(rowOf(out.f, r, frames));
        raw.rel.push(rowOf(out.rel, r, frames));
        raw.nc.push(rowOf(out.nc, r, frames));
        raw.levels.push(rowOf(out.levels, r, frames));
      }
    });
    return raw;
  };

  const lsd = async (ref: Reference, y: Float32Array, rows: number): Promise<Float32Array> => {
    const energy = energyOf(ref, y, rows);
    const result = new Float32Array(rows);
    await each('lsd', y, rows, ref.sampleRate, { ref: ref.lsd }, (out, count, first) => {
      for (let r = 0; r < count; r++) result[first + r] = meanOverActive(rowOf(out.diff, r, energy.length), energy);
    });
    return result;
  };

  const reference = async (x: Float32Array, sampleRate: number): Promise<Reference> => {
    const shape = shapeOf(sampleRate);
    const feeds = { x: padded(x, 0, 1, x.length, { maxSamples: shape.maxSamples, batch: 1 }) };
    const out = await runOnDevice('reference', session('reference', sampleRate), feeds);
    return { sampleRate, length: x.length, envelope: out.envelope, lsd: out.lsd, energy: out.energy.data as Float32Array };
  };

  return {
    shsRaw,
    async shs(y, rows, sampleRate) {
      const raw = await shsRaw(y, rows, sampleRate);
      const n = y.length / rows;
      return Array.from({ length: rows }, (_, b) => shsTrackOf(raw, b, y.subarray(b * n, (b + 1) * n), sampleRate));
    },
    analyseRaw,
    async analyse(ref, y, rows) {
      const raw = await analyseRaw(ref, y, rows);
      return Array.from({ length: rows }, (_, b) => analysisOf(raw, b, ref.sampleRate));
    },
    reference,
    lsd,
    async close() {
      for (const s of sessions.values()) await (await s).release();
      sessions.clear();
    },
  };
}
