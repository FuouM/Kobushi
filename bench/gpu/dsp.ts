/**
 * dsp.ts — the benchmark's signal analysis on the GPU (ONNX Runtime, DirectML).
 *
 *   const gpu = await loadGpuDsp();                       // graphs from bench/gpu/graphs.py
 *   const [a] = await gpu.analyse(y, 1, 48000);           // a.track, a.hnr
 *   const env = await gpu.envelope(x, ys, rows, 48000);   // one distance per row of ys
 *
 * Each call takes a batch: `rows` signals of equal length, row after row in
 * one Float32Array (the outputs of one clip). The graphs do the frame-by-frame
 * FFT work; what is cheap and decision-heavy stays in the code the CPU path
 * uses (YIN's period picking and smoothing in src/yin.ts, the HNR gating and
 * median in bench/metrics.ts), so both paths decide the same way from their
 * numbers. The numbers themselves are float32 here and float64 on the CPU;
 * bench/gpu/check.ts measures the difference.
 *
 * One session per graph, DirectML as its only provider (a build without it
 * throws at load), one run at a time.
 */

import { existsSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import * as ort from 'onnxruntime-node';
import { smoothF0, yinFromDifference, yinLayout, type F0Track } from '../../src/yin.ts';
import { hnrFromPeaks } from '../metrics.ts';

export const DEFAULT_GRAPH_DIR = fileURLToPath(new URL('../../.scratch/models/gpu-dsp/', import.meta.url));
const GPU_PROVIDER = 'dml';
/** The options of bench/metrics.ts f0Track. */
const YIN = { fmin: 40, fmax: 1000 };

export interface GpuAnalysis {
  /** bench/metrics.ts f0Track of the signal. */
  track: F0Track;
  /** bench/metrics.ts harmonicsToNoise of the signal. */
  hnr: number;
}

/** The analysis graph's outputs for a batch, before the CPU-side picking (`analysisOf`). */
export interface RawAnalysis {
  rows: number;
  /** YIN d'(τ), [rows, frames, lags]. */
  dn: Float32Array;
  /** YIN window RMS, [rows, frames]. */
  rms: Float32Array;
  /** Peak normalised autocorrelation, [rows, hnrFrames]. */
  peak: Float32Array;
  /** Energy of the same frames. */
  e0: Float32Array;
}

/** f0 track and harmonics-to-noise ratio of row `b`: the picking, smoothing and gating the CPU path does. */
export function analysisOf(raw: RawAnalysis, b: number, sampleRate: number): GpuAnalysis {
  const frames = raw.rms.length / raw.rows;
  const lags = yinLayout(sampleRate, YIN).tauMax + 1;
  const hnrFrames = raw.peak.length / raw.rows;
  const dn = raw.dn.subarray(b * frames * lags, (b + 1) * frames * lags);
  const track = smoothF0(yinFromDifference(dn, raw.rms.subarray(b * frames, (b + 1) * frames), sampleRate, YIN));
  const hnr = hnrFromPeaks(raw.peak.subarray(b * hnrFrames, (b + 1) * hnrFrames), raw.e0.subarray(b * hnrFrames, (b + 1) * hnrFrames), sampleRate);
  return { track, hnr };
}

export interface GpuDsp {
  /** The analysis graph on each row of `y`; `analysisOf` turns a row into a track and an HNR. */
  analyseRaw(y: Float32Array, rows: number, sampleRate: number): Promise<RawAnalysis>;
  /** f0 track and harmonics-to-noise ratio of each row of `y`. */
  analyse(y: Float32Array, rows: number, sampleRate: number): Promise<GpuAnalysis[]>;
  /** envelopeDistance(x, row) for each row of `y`. */
  envelope(x: Float32Array, y: Float32Array, rows: number, sampleRate: number): Promise<Float32Array>;
  /** logSpectralDistance(x, row) for each row of `y`. */
  lsd(x: Float32Array, y: Float32Array, rows: number, sampleRate: number): Promise<Float32Array>;
}

export async function loadGpuDsp(dir: string = DEFAULT_GRAPH_DIR): Promise<GpuDsp> {
  const sessions = new Map<string, Promise<ort.InferenceSession>>();
  const session = (kind: string, sampleRate: number): Promise<ort.InferenceSession> => {
    const file = join(dir, `${kind}_${sampleRate}.onnx`);
    let s = sessions.get(file);
    if (!s) {
      if (!existsSync(file)) throw new Error(`no GPU graph ${file}: run bench/gpu/graphs.py --rates ${sampleRate}`);
      sessions.set(file, (s = ort.InferenceSession.create(file, { executionProviders: [GPU_PROVIDER] })));
    }
    return s;
  };
  // One run at a time on the device.
  let queue: Promise<unknown> = Promise.resolve();
  const run = (kind: string, sampleRate: number, feeds: Record<string, ort.Tensor>): Promise<ort.InferenceSession.ReturnType> => {
    const result = queue.then(async () => (await session(kind, sampleRate)).run(feeds));
    queue = result.catch(() => undefined);
    return result;
  };
  const batch = (y: Float32Array, rows: number): ort.Tensor => new ort.Tensor('float32', y, [rows, y.length / rows]);
  const distance = async (kind: string, x: Float32Array, y: Float32Array, rows: number, sampleRate: number): Promise<Float32Array> => {
    const out = await run(kind, sampleRate, { x: new ort.Tensor('float32', x, [1, x.length]), y: batch(y, rows) });
    return out.distance.data as Float32Array;
  };

  const analyseRaw = async (y: Float32Array, rows: number, sampleRate: number): Promise<RawAnalysis> => {
    const out = await run('analysis', sampleRate, { y: batch(y, rows) });
    return {
      rows,
      dn: out.dn.data as Float32Array,
      rms: out.rms.data as Float32Array,
      peak: out.hnr.data as Float32Array,
      e0: out.e0.data as Float32Array,
    };
  };
  return {
    analyseRaw,
    async analyse(y, rows, sampleRate) {
      const raw = await analyseRaw(y, rows, sampleRate);
      return Array.from({ length: rows }, (_, b) => analysisOf(raw, b, sampleRate));
    },
    envelope: (x, y, rows, sampleRate) => distance('envelope', x, y, rows, sampleRate),
    lsd: (x, y, rows, sampleRate) => distance('lsd', x, y, rows, sampleRate),
  };
}
