/**
 * harvest.ts — src/world/harvest.ts with its band-pass bank and its
 * candidate refinement on the GPU (the graphs of bench/gpu/harvest_graphs.py).
 *
 *   const device = await loadHarvestDevice();          // the thread that owns the GPU
 *   const harvest = harvestOn(device);                 // any thread
 *   const f0 = await harvest(x, 48000);                // harvestRaw(x, 48000, { framePeriod: WORLD_FRAME_MS }).f0
 *
 * Two halves, so that the bench's workers do the CPU stages and the thread
 * that owns the device does only the runs:
 *
 *   loadHarvestDevice   the graphs' sessions. `bank` runs once per channel group;
 *                       `refine` takes any number of windows and runs each on
 *                       the graph of the narrowest width that holds it, its
 *                       `slots` rows at a time. Arguments and results are
 *                       Float32Arrays and numbers, so a worker can reach
 *                       them over a MessagePort.
 *   harvestOn(device)   every CPU stage around one `bank` call and one
 *                       `refine` call per signal. It uses no session, only
 *                       the tables.
 *
 * Harvest's stages and where they run:
 *
 *   CPU     decimation to about 8 kHz and mean removal (the library's
 *           getWaveformAndSpectrum: the decimator is a recursive filter)
 *   device  bank: per channel, band-pass, four sets of zero-crossing
 *           intervals, interpolated at the 1 ms frames, averaged and gated
 *   CPU     detectOfficialCandidates, overlapCandidates (the library's)
 *   device  refine: refinedF0's windowed DFT sums. A candidate's window and
 *           harmonic bins are integers, computed here in the library's
 *           doubles, and the candidates a frame holds are those of seven
 *           adjacent frames, so some share them: each distinct window is one
 *           row of the plan
 *   CPU     refinedF0's score and gate per candidate, removeUnreliable,
 *           fixF0Contour, smoothF0Contour (the library's)
 *
 * The graphs work in float32; bench/gpu/check-harvest.ts measures the
 * difference from harvestRaw.
 */

import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import * as ort from 'onnxruntime-node';
import { getSuitableFFTSize, kCeilF0, kFloorF0, kLog2, kMySafeGuardMinimum, matlabRound } from '../../src/world/common.ts';
import { detectOfficialCandidates, fixF0Contour, getWaveformAndSpectrum, overlapCandidates, removeUnreliable, smoothF0Contour } from '../../src/world/harvest.ts';
import { gpuSession, runOnDevice, type GpuSession } from './device.ts';
import { DEFAULT_GRAPH_DIR } from './dsp.ts';
import { WORLD_FRAME_MS } from './world-shape.ts';

const HARMONICS = 6;
/** Values per row of the refinement graph: start, baseLength, phase, and a bin per harmonic. */
export const ROW_WIDTH = 3 + HARMONICS;
/** Values per row of its output: the refined f0, and the instantaneous frequency at each harmonic. */
export const OUT_WIDTH = 1 + HARMONICS;
/** Candidates a frame holds per detected one: its own and those of the three frames either side. */
const OVERLAP = 7;
/** Rows a refinement plan starts with; it doubles as it fills. */
const PLAN_ROWS = 1 << 16;
/** A row that evaluates nothing: a window of one sample. */
const UNUSED_ROW = [0, 1, 0, 1, 0, 0, 0, 0, 0];

/** The graphs' fixed sizes at one sample rate (tables.ts, `harvest`). */
interface HarvestShape {
  maxSamples: number;
  decimation: number;
  /** Rate of the decimated signal, Hz. */
  fs: number;
  /** Decimated samples the graphs take. */
  samples: number;
  /** 1 ms frames of the bank's output. */
  frames: number;
  channels: number;
  /** Runs of the bank graph per signal, each over channels / groups of them. */
  groups: number;
  /** The refinement graphs, narrowest first: the longest window (samples) and the windows per run of each. */
  refine: { window: number; slots: number }[];
  /** The longest refinement window, samples. */
  window: number;
  /** Points of the refinement graph's twiddle table. */
  circle: number;
}

export interface HarvestDevice {
  /** Stage 2 of the decimated signal `y` (shape.samples long, zero-padded), true length `length`: channels x frames values. */
  bank(y: Float32Array, length: number, sampleRate: number): Promise<Float32Array>;
  /** refinedF0's sums for `plan` (windows x ROW_WIDTH, any number of windows): windows x OUT_WIDTH values. */
  refine(y: Float32Array, length: number, plan: Float32Array, sampleRate: number): Promise<Float32Array>;
  /** Release the sessions and their GPU memory. */
  close(): Promise<void>;
}

/** The shapes of the tables in `dir`, by sample rate (read once each). */
function shapeReader(dir: string): (sampleRate: number) => HarvestShape {
  const shapes = new Map<number, HarvestShape>();
  return (sampleRate) => {
    let s = shapes.get(sampleRate);
    if (!s) {
      const file = join(dir, `tables_${sampleRate}.json`);
      if (!existsSync(file)) throw new Error(`no GPU tables ${file}: run bench/gpu/tables.ts and bench/gpu/harvest_graphs.py with --rates ${sampleRate}`);
      const t = JSON.parse(readFileSync(file, 'utf8')) as { maxSamples: number; harvest?: Omit<HarvestShape, 'maxSamples' | 'channels'> & { boundaries: number[] } };
      if (!t.harvest) throw new Error(`${file} has no Harvest tables: run bench/gpu/tables.ts and bench/gpu/harvest_graphs.py with --rates ${sampleRate}`);
      const h = t.harvest;
      s = { maxSamples: t.maxSamples, decimation: h.decimation, fs: h.fs, samples: h.samples, frames: h.frames, channels: h.boundaries.length, groups: h.groups, refine: h.refine, window: h.window, circle: h.circle };
      shapes.set(sampleRate, s);
    }
    return s;
  };
}

/**
 * The refinement graph's row for a candidate `f0` at frame time `position`
 * (s): refinedF0's window and harmonic bins, in its own arithmetic.
 */
function refineRow(position: number, f0: number, shape: HarvestShape, row: Float32Array): void {
  const fs = shape.fs;
  const halfLen = Math.trunc((1.5 * fs) / f0 + 1);
  const baseLength = halfLen * 2 + 1;
  if (baseLength > shape.window) throw new Error(`the Harvest refinement graph takes windows up to ${shape.window} samples; a candidate of ${f0.toFixed(2)} Hz needs ${baseLength}`);
  const fftSize = Math.trunc(Math.pow(2, 2 + Math.trunc(Math.log(baseLength) / kLog2)));
  const basicIndex = matlabRound((position - halfLen / fs) * fs + 0.001);
  const nh = Math.min(Math.trunc(fs / 2 / f0), HARMONICS);
  row[0] = basicIndex - 1;
  row[1] = baseLength;
  row[2] = basicIndex - 1 - position * fs;
  const scale = shape.circle / fftSize;
  for (let h = 0; h < HARMONICS; h++) row[3 + h] = h < nh ? matlabRound(((f0 * fftSize) / fs) * (h + 1)) * scale : 0;
}

/** The device half: the graphs' sessions, every run through `onDevice`. */
export async function loadHarvestDevice(dir: string = DEFAULT_GRAPH_DIR): Promise<HarvestDevice> {
  const shapeOf = shapeReader(dir);
  const sessions = new Map<string, Promise<GpuSession>>();
  const session = (kind: string, sampleRate: number): Promise<GpuSession> => {
    const file = join(dir, `harvest_${kind}_${sampleRate}.onnx`);
    let s = sessions.get(file);
    if (!s) {
      if (!existsSync(file)) throw new Error(`no GPU graph ${file}: run bench/gpu/harvest_graphs.py --rates ${sampleRate}`);
      sessions.set(file, (s = gpuSession(file)));
    }
    return s;
  };
  const signal = (y: Float32Array, length: number, shape: HarvestShape): { y: ort.Tensor; length: ort.Tensor } => {
    if (y.length !== shape.samples) throw new Error(`the Harvest graphs take ${shape.samples} decimated samples (zero-padded), got ${y.length}`);
    if (length > shape.samples) throw new Error(`the Harvest graphs take up to ${shape.samples} decimated samples, got a length of ${length}`);
    return { y: new ort.Tensor('float32', y, [1, shape.samples]), length: new ort.Tensor('int64', BigInt64Array.of(BigInt(length)), []) };
  };

  return {
    async bank(y, length, sampleRate) {
      const shape = shapeOf(sampleRate);
      const feeds = signal(y, length, shape);
      const raw = new Float32Array(shape.channels * shape.frames);
      const part = (shape.channels / shape.groups) * shape.frames;
      for (let group = 0; group < shape.groups; group++) {
        const run = { ...feeds, group: new ort.Tensor('int64', BigInt64Array.of(BigInt(group)), []) };
        raw.set((await runOnDevice('harvest_bank', session('bank', sampleRate), run)).raw.data as Float32Array, group * part);
      }
      return raw;
    },
    async refine(y, length, plan, sampleRate) {
      const shape = shapeOf(sampleRate);
      const feeds = signal(y, length, shape);
      const windows = plan.length / ROW_WIDTH;
      if (!Number.isInteger(windows)) throw new Error(`a Harvest refinement plan has ${ROW_WIDTH} values per window, got ${plan.length} values`);
      const sums = new Float32Array(windows * OUT_WIDTH);
      let shortest = 0;
      for (const { window, slots } of shape.refine) {
        /** The windows this width takes: their rows in `plan`. */
        const mine: number[] = [];
        for (let r = 0; r < windows; r++) {
          const length = plan[r * ROW_WIDTH + 1];
          if (length > shortest && length <= window) mine.push(r);
        }
        shortest = window;
        const kind = `refine_${window}`;
        for (let first = 0; first < mine.length; first += slots) {
          const count = Math.min(slots, mine.length - first);
          const rows = new Float32Array(slots * ROW_WIDTH);
          for (let r = 0; r < count; r++) {
            const from = mine[first + r] * ROW_WIDTH;
            for (let c = 0; c < ROW_WIDTH; c++) rows[r * ROW_WIDTH + c] = plan[from + c];
          }
          for (let r = count; r < slots; r++) rows.set(UNUSED_ROW, r * ROW_WIDTH);
          const run = { ...feeds, rows: new ort.Tensor('float32', rows, [slots, ROW_WIDTH]) };
          const out = (await runOnDevice(`harvest_${kind}`, session(kind, sampleRate), run)).out.data as Float32Array;
          for (let r = 0; r < count; r++) {
            const to = mine[first + r] * OUT_WIDTH;
            for (let c = 0; c < OUT_WIDTH; c++) sums[to + c] = out[r * OUT_WIDTH + c];
          }
        }
      }
      return sums;
    },
    async close() {
      for (const s of sessions.values()) await (await s).release();
      sessions.clear();
    },
  };
}

/**
 * The CPU half: harvestRaw(x, sampleRate, { framePeriod: WORLD_FRAME_MS }).f0
 * (Hz per frame, 0 = unvoiced) with stage 2 and refinedF0's sums from
 * `device`, one call of each per signal.
 */
export function harvestOn(device: Pick<HarvestDevice, 'bank' | 'refine'>, dir: string = DEFAULT_GRAPH_DIR): (x: Float32Array, sampleRate: number) => Promise<Float64Array> {
  const shapeOf = shapeReader(dir);
  return async (x, sampleRate) => {
    const shape = shapeOf(sampleRate);
    if (x.length > shape.maxSamples) throw new Error(`the Harvest graphs take up to ${shape.maxSamples} samples, got ${x.length}`);
    const yLength = Math.ceil(x.length / shape.decimation);
    const y = new Float32Array(shape.samples);
    y.set(getWaveformAndSpectrum(x, yLength, getSuitableFFTSize(yLength), shape.decimation).y.subarray(0, yLength));

    // Stage 2: raw[channel][frame] at 1 ms.
    const bank = await device.bank(y, yLength, sampleRate);
    const f0Length = Math.trunc((1000 * x.length) / sampleRate) + 1;
    const raw = Array.from({ length: shape.channels }, (_, c) => new Float64Array(bank.subarray(c * shape.frames, c * shape.frames + f0Length)));

    // Stage 3.
    const maxCand = matlabRound(shape.channels / 10) * OVERLAP;
    const cands = Array.from({ length: f0Length }, () => new Float64Array(maxCand));
    const detected = detectOfficialCandidates(raw, shape.channels, f0Length, maxCand, cands);
    const n = detected * OVERLAP;
    overlapCandidates(f0Length, detected, cands);

    // Stage 4: the distinct windows of the candidates above zero (a frame's are adjacent in `plan`).
    let plan = new Float32Array(PLAN_ROWS * ROW_WIDTH);
    /** Three of a row's bins in one number: rows that differ here are told apart without comparing them whole. */
    let keys = new Float64Array(PLAN_ROWS);
    let windows = 0;
    /** Frame, candidate and row in `plan` of every candidate to refine. */
    const targets: number[] = [];
    const row = new Float32Array(ROW_WIDTH);
    for (let i = 0; i < f0Length; i++) {
      const first = windows;
      for (let j = 0; j < n; j++) {
        if (!(cands[i][j] > 0)) continue;
        refineRow(i / 1000, cands[i][j], shape, row);
        const key = (row[3] * shape.circle + row[5]) * shape.circle + row[ROW_WIDTH - 1];
        let at = first;
        for (; at < windows; at++) {
          if (keys[at] !== key) continue;
          let c = 1;
          while (c < ROW_WIDTH && plan[at * ROW_WIDTH + c] === row[c]) c++;
          if (c === ROW_WIDTH) break;
        }
        if (at === windows) {
          if (windows === keys.length) {
            const wider = new Float32Array(2 * plan.length);
            wider.set(plan);
            plan = wider;
            const more = new Float64Array(2 * keys.length);
            more.set(keys);
            keys = more;
          }
          plan.set(row, windows * ROW_WIDTH);
          keys[windows++] = key;
        }
        targets.push(i, j, at);
      }
    }
    // A copy of the rows in use: a view would take its whole buffer across a worker boundary.
    const sums = await device.refine(y, yLength, plan.slice(0, windows * ROW_WIDTH), sampleRate);

    // refinedF0's score and gate, per candidate.
    const scores = Array.from({ length: f0Length }, () => new Float64Array(maxCand));
    for (let t = 0; t < targets.length; t += 3) {
      const i = targets[t];
      const j = targets[t + 1];
      const at = targets[t + 2] * OUT_WIDTH;
      const f0 = cands[i][j];
      const nh = Math.min(Math.trunc(shape.fs / 2 / f0), HARMONICS);
      let error = 0;
      for (let h = 0; h < nh; h++) error += Math.abs((sums[at + 1 + h] / (h + 1) - f0) / f0);
      const refined = sums[at];
      const score = 1 / (error / nh + kMySafeGuardMinimum);
      const kept = !(refined < kFloorF0 || refined > kCeilF0 || score < 2.5);
      cands[i][j] = kept ? refined : 0;
      scores[i][j] = kept ? score : 0;
    }

    // Stage 5, then harvestRaw's pick of every WORLD_FRAME_MS-th frame.
    removeUnreliable(f0Length, n, cands, scores);
    const basic = smoothF0Contour(fixF0Contour(cands, scores, f0Length, n), f0Length);
    const f0 = new Float64Array(Math.trunc((1000 * x.length) / sampleRate / WORLD_FRAME_MS) + 1);
    for (let i = 0; i < f0.length; i++) f0[i] = basic[Math.min(basic.length - 1, matlabRound(i * WORLD_FRAME_MS))];
    return f0;
  };
}
