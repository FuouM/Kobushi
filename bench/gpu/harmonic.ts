/**
 * harmonic.ts — src/whisp.ts and src/hnm.ts (both at their defaults, a
 * constant ratio) with their frame analysis, additive synthesis and
 * overlap-add on the GPU (the graphs of bench/gpu/harmonic_graphs.py).
 *
 *   const device = await loadHarmonicDevice();
 *   const harmonic = harmonicOn(device);
 *   const y = await harmonic.whisp(x, 48000, -7, trackF0(x, 48000));
 *
 * Two halves, as bench/gpu/harvest.ts: the device half takes and returns
 * plain arrays (it runs in the thread that owns the GPU), the CPU half does
 * everything else and calls the device three times for a signal's first
 * shift and once for each further one.
 *
 * What runs where:
 *
 *   device   whisp: the f0 refinement pass and the final pass of
 *            analyseFrame (warped reads, DFT, voicing gains); hnm: analyse
 *            (windowed DFT, maximum voiced frequency, the harmonics'
 *            projections); both: the oscillator bank, twice per shift (the
 *            harmonic part at the original pitch and at the new one); hnm:
 *            retimeResidual's overlap-add
 *   CPU      hnm's projection of the fundamental (float64: the pitch marks
 *            follow its phase); the scalar steps per frame and per sample, by the library's own
 *            functions where it has them (f0PerSample, slopeAt, clampSlope,
 *            fundamentalPhase, both envelopeAt) and transcribed from
 *            whispShift / hnmShift / retimeResidual where they are inline
 *            there: the f0 per frame and its chirp rate, the cubic phase
 *            tracks, the new harmonics' amplitudes and phases, the pitch
 *            marks
 *
 * The analysis of a signal and its harmonic part at the original pitch do
 * not depend on the ratio: they are kept per signal (by the identity of `x`
 * and of its track, in the CPU half), so the further shifts of one clip only
 * run the bank (and hnm's overlap-add).
 *
 * The graphs have fixed shapes (tables_<sr>.json, section `harmonic`): a
 * signal longer than the bench's longest clip, or an f0 outside the classes
 * of the analysis graphs, throws.
 */

import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import * as ort from 'onnxruntime-node';
import { hann, nextPowerOfTwo, princArg } from '../../src/fft.ts';
import { envelopeAt as hnmEnvelopeAt, type Frame as HnmFrame } from '../../src/hnm.ts';
import { f0PerSample, semitonesToRatio, type F0Track } from '../../src/index.ts';
import { fundamentalTilt } from '../../src/voice-source.ts';
import { clampSlope, envelopeAt as whispEnvelopeAt, fundamentalPhase, slopeAt, type Frame as WhispFrame } from '../../src/whisp.ts';
import { gpuSession, onDevice } from './device.ts';
import { DEFAULT_GRAPH_DIR } from './dsp.ts';

const TWO_PI = 2 * Math.PI;
const EMPTY = new Float64Array(0);

/** Section `harmonic` of tables_<sr>.json (bench/gpu/tables.ts harmonicTables). */
interface HarmonicShape {
  hop: number;
  segments: number;
  whisp: { periods: number; frames: number; coarse: number; classes: { size: number; rows: number }[] };
  hnm: { classes: { size: number; rows: number; harmonics: number }[] };
  bank: { blocks: number; harmonics: number };
  retime: { marks: number; slots: number };
}

interface Shape extends HarmonicShape {
  maxSamples: number;
}

/** A frame's harmonics as the oscillator bank takes them: amplitude and phase relative to the fundamental, k = 1.. at index k − 1. */
interface Partials {
  amp: Float64Array;
  rel: Float64Array;
}

const NO_PARTIALS: Partials = { amp: EMPTY, rel: EMPTY };

/** What whisp keeps of a signal: its frames, fundamental phase, the harmonic part at the original pitch as blocks, and (after the first shift) the residual. */
interface WhispModel {
  frames: WhispFrame[];
  phi: Float64Array;
  active: Uint8Array;
  original: BankInput;
  residual?: Promise<Float32Array>;
}

/** What hnm keeps of a signal: its frames, the cubic phase segments between them, the harmonics' phase offsets and the noise part. */
interface HnmModel {
  frames: HnmFrame[];
  cubic: { a: number; b: number; th: number; w: number }[];
  offsets: Float64Array[];
  noise: Float32Array;
}

interface Kept<M> {
  track: F0Track;
  sampleRate: number;
  model: Promise<M>;
}

/** One run of an analysis graph: its name without the sample rate ('whisp_coarse', 'whisp_fine_256', 'hnm_analysis_2048') and its `rows` input, `width` values per row. */
export interface AnalysisRun {
  graph: string;
  rows: Float32Array;
  width: number;
}

/** Blocks for the oscillator bank, any number of them: the fundamental phase per sample, each block's hop, and 5 values per harmonic of a block. */
export interface BankInput {
  phi: Float32Array;
  blocks: Float32Array;
  harm: Float32Array;
}

/** hnm's re-timing, all per sample but `marks` (3 values per grain): the residual, the first grain over each sample, the cross-fade weight. */
export interface RetimeInput {
  res: Float32Array;
  first: Float32Array;
  marks: Float32Array;
  weight: Float32Array;
}

/** The device half: plain arrays in and out, so that its methods can be called across a worker boundary. */
export interface HarmonicDevice {
  /** The runs' outputs, in each graph's order (eps; re, im, gain; re, im, count). */
  analyse(x: Float32Array, sampleRate: number, runs: AnalysisRun[]): Promise<Float32Array[][]>;
  /** Per bank, `hop` samples per block; and the re-timed residual, when asked for. */
  synthesise(sampleRate: number, banks: BankInput[], retime?: RetimeInput): Promise<{ banks: Float32Array[]; moved?: Float32Array }>;
  /** Release the sessions and their GPU memory. */
  close(): Promise<void>;
}

export interface HarmonicShifters {
  /** whispShift(x, sampleRate, 2^(semitones / 12), { f0Track: track }). */
  whisp(x: Float32Array, sampleRate: number, semitones: number, track: F0Track): Promise<Float32Array>;
  /** hnmShift(x, sampleRate, 2^(semitones / 12), { f0Track: track }). */
  hnm(x: Float32Array, sampleRate: number, semitones: number, track: F0Track): Promise<Float32Array>;
}

/** The graphs' fixed sizes at a sample rate, read once per directory and rate. */
function shapeReader(dir: string): (sampleRate: number) => Shape {
  const shapes = new Map<number, Shape>();
  return (sampleRate) => {
    let s = shapes.get(sampleRate);
    if (!s) {
      const file = join(dir, `tables_${sampleRate}.json`);
      if (!existsSync(file)) throw new Error(`no GPU tables ${file}: run bench/gpu/tables.ts and bench/gpu/harmonic_graphs.py with --rates ${sampleRate}`);
      const t = JSON.parse(readFileSync(file, 'utf8')) as { maxSamples: number; harmonic?: HarmonicShape };
      if (!t.harmonic) throw new Error(`${file} has no harmonic section: run bench/gpu/tables.ts and bench/gpu/harmonic_graphs.py with --rates ${sampleRate}`);
      shapes.set(sampleRate, (s = { maxSamples: t.maxSamples, ...t.harmonic }));
    }
    return s;
  };
}

/** The device half: the graphs' sessions, every run through `onDevice`; inputs padded to the graphs' shapes, outputs trimmed. */
export async function loadHarmonicDevice(dir: string = DEFAULT_GRAPH_DIR): Promise<HarmonicDevice> {
  const shapeOf = shapeReader(dir);
  const sessions = new Map<string, Promise<ort.InferenceSession>>();
  /** A graph's outputs, in its order. */
  const run = (name: string, sampleRate: number, feeds: Record<string, ort.Tensor>): Promise<Float32Array[]> => {
    const file = join(dir, `${name}_${sampleRate}.onnx`);
    let s = sessions.get(file);
    if (!s) {
      if (!existsSync(file)) throw new Error(`no GPU graph ${file}: run bench/gpu/harmonic_graphs.py --rates ${sampleRate}`);
      sessions.set(file, (s = gpuSession(file)));
    }
    const loading = s;
    return onDevice(name, async () => {
      const session = await loading;
      const out = await session.run(feeds);
      return session.outputNames.map((output) => out[output].data as Float32Array);
    });
  };
  const fitted = (values: Float32Array, length: number, fill = 0): Float32Array => {
    if (values.length > length) throw new Error(`the harmonic graphs take ${length} values here, got ${values.length}`);
    const out = new Float32Array(length);
    if (fill !== 0) out.fill(fill, values.length);
    out.set(values);
    return out;
  };

  return {
    async analyse(x, sampleRate, runs) {
      const { maxSamples } = shapeOf(sampleRate);
      const xs = new ort.Tensor('float32', fitted(x, maxSamples), [1, maxSamples]);
      const results: Float32Array[][] = [];
      for (const { graph, rows, width } of runs) {
        results.push(await run(graph, sampleRate, { x: xs, rows: new ort.Tensor('float32', rows, [rows.length / width, width]) }));
      }
      return results;
    },
    async synthesise(sampleRate, banks, retime) {
      const shape = shapeOf(sampleRate);
      const { hop, segments, maxSamples } = shape;
      const { blocks, harmonics } = shape.bank;
      const width = harmonics * 5;
      const outputs: Float32Array[] = [];
      for (const bank of banks) {
        const count = bank.blocks.length;
        const y = new Float32Array(count * hop);
        const phi = new ort.Tensor('float32', fitted(bank.phi, segments * hop), [segments, hop]);
        for (let first = 0; first < count; first += blocks) {
          const feeds = {
            phi,
            blocks: new ort.Tensor('float32', fitted(bank.blocks.subarray(first, first + blocks), blocks), [blocks]),
            harm: new ort.Tensor('float32', fitted(bank.harm.subarray(first * width, (first + blocks) * width), blocks * width), [blocks, harmonics, 5]),
          };
          const [part] = await run('harmonic_bank', sampleRate, feeds);
          y.set(part.subarray(0, Math.min(blocks, count - first) * hop), first * hop);
        }
        outputs.push(y);
      }
      if (!retime) return { banks: outputs };
      const { marks: capacity, slots } = shape.retime;
      // Unused mark rows cover nothing, and samples past the signal start at them.
      const rows = new Float32Array((capacity + slots) * 3);
      if (retime.marks.length > capacity * 3) throw new Error(`the hnm re-timing graph takes ${capacity} pitch marks, got ${retime.marks.length / 3}`);
      for (let p = retime.marks.length / 3; p < capacity + slots; p++) rows.set([-1e7, 0, 1], p * 3);
      rows.set(retime.marks);
      const feeds = {
        res: new ort.Tensor('float32', fitted(retime.res, maxSamples), [maxSamples]),
        first: new ort.Tensor('float32', fitted(retime.first, maxSamples, capacity), [maxSamples]),
        marks: new ort.Tensor('float32', rows, [capacity + slots, 3]),
        weight: new ort.Tensor('float32', fitted(retime.weight, maxSamples), [maxSamples]),
        length: new ort.Tensor('int64', BigInt64Array.of(BigInt(retime.res.length)), []),
      };
      const [moved] = await run('hnm_retime', sampleRate, feeds);
      return { banks: outputs, moved: moved.slice(0, retime.res.length) };
    },
    async close() {
      for (const s of sessions.values()) await (await s).release();
      sessions.clear();
    },
  };
}

/**
 * The CPU half: both shifters over a device (or a proxy of one in another
 * thread). A signal's first shift makes three device calls, its further
 * shifts one each.
 */
export function harmonicOn(device: Pick<HarmonicDevice, 'analyse' | 'synthesise'>, dir: string = DEFAULT_GRAPH_DIR): HarmonicShifters {
  const shapeOf = shapeReader(dir);

  /**
   * Both methods' additive synthesis as blocks for the bank: between frame
   * centres l·hop and (l + 1)·hop, harmonic k is a(t)·cos(k·phi + p(t)) with
   * a and p linear from frame l's values to frame l + 1's (a harmonic one of
   * them lacks fades from or to 0 at the other's phase).
   */
  const pack = (shape: Shape, phi: Float64Array, frames: Partials[], n: number): BankInput => {
    const { hop } = shape;
    const { harmonics } = shape.bank;
    const wrapped = new Float32Array(n);
    for (let s = 0; s < n; s++) wrapped[s] = princArg(phi[s]);
    const most = (l: number): number => Math.max(frames[l].amp.length, frames[l + 1]?.amp.length ?? 0);
    let count = 0;
    for (let l = 0; l * hop < n; l++) count += Math.ceil(most(l) / harmonics);
    const blocks = new Float32Array(count);
    const harm = new Float32Array(count * harmonics * 5);
    let used = 0;
    for (let l = 0; l * hop < n; l++) {
      const A = frames[l];
      const B = frames[l + 1] ?? NO_PARTIALS;
      const K = most(l);
      for (let first = 0; first < K; first += harmonics) {
        blocks[used] = l;
        const last = Math.min(K, first + harmonics);
        for (let k = first; k < last; k++) {
          const hasA = k < A.amp.length;
          const hasB = k < B.amp.length;
          const aA = hasA ? A.amp[k] : 0;
          const aB = hasB ? B.amp[k] : 0;
          const pA = hasA ? A.rel[k] : B.rel[k];
          const pB = hasB ? B.rel[k] : pA;
          const at = (used * harmonics + (k - first)) * 5;
          harm[at] = k + 1;
          harm[at + 1] = princArg(pA);
          harm[at + 2] = princArg(pB - pA) / hop;
          harm[at + 3] = aA;
          harm[at + 4] = (aB - aA) / hop;
        }
        used++;
      }
    }
    return { phi: wrapped, blocks, harm };
  };
  /** The bank's output for `pack`'s blocks, added up per hop. */
  const unpack = (shape: Shape, y: Float32Array, bank: BankInput, n: number): Float32Array => {
    const { hop } = shape;
    const out = new Float32Array(n);
    for (let b = 0; b < bank.blocks.length; b++) {
      const start = bank.blocks[b] * hop;
      const length = Math.min(hop, n - start);
      for (let t = 0; t < length; t++) out[start + t] += y[b * hop + t];
    }
    return out;
  };

  // ── whisp ────────────────────────────────────────────────────────────────

  /** whisp.ts analyse and resynthesise: the frames, the fundamental phase and x minus the harmonic part. */
  const whispModel = async (x: Float32Array, sr: number, track: F0Track): Promise<WhispModel> => {
    const shape = shapeOf(sr);
    const n = x.length;
    const { hop } = shape;
    const { periods: P, coarse, classes } = shape.whisp;
    const maxHz = 0.45 * sr;
    const f0s = f0PerSample(track, n);
    const nf = Math.floor((n - 1) / hop) + 2;
    const f0r = new Float64Array(nf);
    for (let l = 0; l < nf; l++) {
      const c = l * hop;
      const f = c < n ? f0s[c] : 0;
      f0r[l] = f >= 40 && f <= 2000 ? f : 0;
    }
    const samplesPerPeriod = (f: number): number => nextPowerOfTwo(Math.ceil(sr / f));

    // Pass 1: refine f0 from the harmonics' bin offsets.
    if (f0r.some((f) => f > 0)) {
      const rows = new Float32Array(shape.whisp.frames * 4);
      for (let l = 0; l < shape.whisp.frames; l++) {
        const f = l < nf ? f0r[l] : 0;
        if (!f) {
          rows.set([0, sr / coarse, 0, 0], l * 4);
          continue;
        }
        const S = Math.min(coarse, samplesPerPeriod(f));
        if (S !== coarse && 2 * S !== coarse) throw new Error(`the whisp graphs take f0 below ${(sr / (coarse / 4)).toFixed(0)} Hz, frame ${l} has ${f.toFixed(1)}`);
        rows.set([l * hop, f, clampSlope(slopeAt(f0s, l * hop, (P * sr) / f, sr), f, P), S === coarse ? 0 : 1], l * 4);
      }
      const [[eps]] = await device.analyse(x, sr, [{ graph: 'whisp_coarse', rows, width: 4 }]);
      for (let l = 0; l < nf; l++) if (f0r[l] && Math.abs(eps[l]) < 0.04) f0r[l] *= 1 + eps[l];
    }

    // Pass 2: chirp rate from the refined track, final analysis, one class of samples per period at a time.
    const frames: WhispFrame[] = Array.from({ length: nf }, () => ({ voiced: false, f0: 0, alpha: 0, amp: EMPTY, phase: EMPTY, gain: EMPTY }));
    const members: number[][] = classes.map(() => []);
    const dt = hop / sr;
    for (let l = 0; l < nf; l++) {
      const f = f0r[l];
      if (!f) continue;
      const fp = l > 0 ? f0r[l - 1] : 0;
      const fn = l + 1 < nf ? f0r[l + 1] : 0;
      const alpha = clampSlope(fp && fn ? (fn - fp) / (2 * dt) : fp ? (f - fp) / dt : fn ? (fn - f) / dt : 0, f, P);
      frames[l] = { voiced: true, f0: f, alpha, amp: EMPTY, phase: EMPTY, gain: EMPTY };
      const S = samplesPerPeriod(f);
      const c = S * 2 === classes[0].size ? 0 : classes.findIndex((cls) => cls.size === S);
      if (c < 0) throw new Error(`the whisp graphs take ${classes[0].size / 2} to ${classes[classes.length - 1].size} samples per period, frame ${l} (${f.toFixed(1)} Hz) has ${S}`);
      members[c].push(l);
    }
    const runs: AnalysisRun[] = [];
    const batches: { frames: number[]; harmonics: number }[] = [];
    for (let c = 0; c < classes.length; c++) {
      const { size, rows: count } = classes[c];
      for (let first = 0; first < members[c].length; first += count) {
        const batch = members[c].slice(first, first + count);
        const rows = new Float32Array(count * 4);
        for (let r = 0; r < count; r++) {
          if (r >= batch.length) {
            rows.set([0, (1.5 * sr) / size, 0, 0], r * 4);
            continue;
          }
          const fr = frames[batch[r]];
          rows.set([batch[r] * hop, fr.f0, fr.alpha, samplesPerPeriod(fr.f0) === size ? 0 : 1], r * 4);
        }
        runs.push({ graph: `whisp_fine_${size}`, rows, width: 4 });
        batches.push({ frames: batch, harmonics: size / 2 - 1 });
      }
    }
    const analysed = runs.length ? await device.analyse(x, sr, runs) : [];
    for (let b = 0; b < batches.length; b++) {
      const [re, im, gains] = analysed[b];
      const { frames: batch, harmonics } = batches[b];
      for (let r = 0; r < batch.length; r++) {
        const fr = frames[batch[r]];
        const S = samplesPerPeriod(fr.f0);
        const M = P * S;
        const K = Math.max(0, Math.min(Math.floor(maxHz / fr.f0), Math.floor(S / 2) - 1));
        fr.amp = new Float64Array(K);
        fr.phase = new Float64Array(K);
        fr.gain = new Float64Array(K);
        for (let k = 1; k <= K; k++) {
          const at = r * harmonics + k - 1;
          fr.amp[k - 1] = (4 * Math.hypot(re[at], im[at])) / M;
          fr.phase[k - 1] = princArg(Math.atan2(im[at], re[at]) + Math.PI * P * k);
          fr.gain[k - 1] = gains[at];
        }
      }
    }

    // The harmonic part at the original pitch (whisp.ts resynthesise), as blocks for the bank.
    const { phi, active } = fundamentalPhase(frames, hop, n, sr);
    const partials = frames.map((fr): Partials => {
      if (!fr.voiced) return NO_PARTIALS;
      const K = fr.amp.length;
      const amp = new Float64Array(K);
      const rel = new Float64Array(K);
      for (let k = 0; k < K; k++) {
        amp[k] = fr.amp[k] * fr.gain[k];
        rel[k] = princArg(fr.phase[k] - (k + 1) * fr.phase[0]);
      }
      return { amp, rel };
    });
    return { frames, phi, active, original: pack(shape, phi, partials, n) };
  };

  const whispKept = new WeakMap<Float32Array, Kept<WhispModel>>();
  const whisp = async (x: Float32Array, sr: number, semitones: number, track: F0Track): Promise<Float32Array> => {
    const n = x.length;
    if (n === 0) return new Float32Array(0);
    const shape = shapeOf(sr);
    if (n > shape.maxSamples) throw new Error(`the whisp graphs take up to ${shape.maxSamples} samples, got ${n}`);
    let kept = whispKept.get(x);
    if (!kept || kept.track !== track || kept.sampleRate !== sr) {
      const model = whispModel(x, sr, track);
      whispKept.set(x, (kept = { track, sampleRate: sr, model }));
      model.catch(() => whispKept.delete(x));
    }
    const model = await kept.model;
    const { frames, phi, active } = model;
    const ratio = semitonesToRatio(semitones);
    const maxHz = 0.45 * sr;

    // Shifted fundamental phase: the analysed phase increments × ratio.
    const phiS = new Float64Array(n);
    for (let s = 0; s < n; s++) {
      if (!active[s]) continue;
      if (s === 0 || !active[s - 1]) phiS[s] = phi[s];
      else phiS[s] = phiS[s - 1] + ratio * (phi[s] - phi[s - 1]);
    }
    // Shifted harmonics per frame: the envelope and voicing gain at the new frequency, the source phase by harmonic number.
    const loud = Math.sqrt(ratio);
    const partials = frames.map((fr): Partials => {
      if (!fr.voiced) return NO_PARTIALS;
      const f0n = fr.f0 * ratio;
      const K = fr.amp.length;
      const Kn = Math.max(0, Math.floor(maxHz / f0n));
      const amp = new Float64Array(Kn);
      const rel = new Float64Array(Kn);
      for (let k = 1; k <= Kn; k++) {
        const hz = k * f0n;
        const e = whispEnvelopeAt(fr, hz);
        const tilt = k === 1 ? fundamentalTilt(whispEnvelopeAt(fr, fr.f0).logA, e.logA, ratio) : 0;
        amp[k - 1] = Math.exp(e.logA + tilt) * e.g * loud;
        const ks = k <= K ? k : Math.max(1, Math.min(K, Math.round(hz / fr.f0)));
        rel[k - 1] = fr.phase[ks - 1] - ks * fr.phase[0];
      }
      return { amp, rel };
    });
    const shifted = pack(shape, phiS, partials, n);
    // The signal's first shift also runs the harmonic part at the original pitch: the residual is x minus it.
    let residual = model.residual;
    let out: Float32Array;
    if (residual) {
      out = unpack(shape, (await device.synthesise(sr, [shifted])).banks[0], shifted, n);
    } else {
      const both = device.synthesise(sr, [model.original, shifted]);
      model.residual = residual = both.then(({ banks }) => {
        const r = unpack(shape, banks[0], model.original, n);
        for (let s = 0; s < n; s++) r[s] = x[s] - r[s];
        return r;
      });
      residual.catch(() => (model.residual = undefined));
      out = unpack(shape, (await both).banks[1], shifted, n);
    }
    const rest = await residual;
    for (let s = 0; s < n; s++) out[s] += rest[s];
    return out;
  };

  // ── hnm ──────────────────────────────────────────────────────────────────

  /** hnmShift up to its noise part: the frames, the cubic phase of the fundamental, x minus the harmonic part. */
  const hnmModel = async (x: Float32Array, sr: number, track: F0Track): Promise<HnmModel> => {
    const shape = shapeOf(sr);
    const L = x.length;
    const { hop } = shape;
    const { classes } = shape.hnm;
    const nFrames = Math.ceil(L / hop) + 1;
    const fmCap = 0.45 * sr;
    const frames: HnmFrame[] = [];
    const members: number[][] = classes.map(() => []);
    /** A voiced frame's window: 2·half + 1 samples, and the DFT size the library takes for it. */
    const layout = (f0: number): { half: number; size: number } => {
      const len = Math.max(16, Math.round((4 * sr) / f0)) | 1;
      return { half: len >> 1, size: nextPowerOfTwo(len * 2) };
    };
    for (let i = 0; i < nFrames; i++) {
      const ti = Math.min(track.f0.length - 1, Math.round((i * hop) / track.hop));
      const f0 = track.f0[ti];
      frames.push({ f0: f0 > 0 ? f0 : 100, amp: EMPTY, phase: EMPTY });
      if (!track.voiced[ti] || !(f0 > 0)) continue;
      const { size } = layout(f0);
      const c = classes.findIndex((cls) => cls.size >= size);
      if (c < 0 || Math.floor(fmCap / f0 - 0.5) > classes[c].harmonics) {
        throw new Error(`the hnm graphs take windows up to ${classes[classes.length - 1].size / 2} samples, frame ${i} (${f0.toFixed(1)} Hz) needs a DFT of ${size}`);
      }
      members[c].push(i);
    }
    const runs: AnalysisRun[] = [];
    const batches: { frames: number[]; harmonics: number }[] = [];
    for (let c = 0; c < classes.length; c++) {
      const { size, rows: count, harmonics } = classes[c];
      for (let first = 0; first < members[c].length; first += count) {
        const batch = members[c].slice(first, first + count);
        const rows = new Float32Array(count * 7);
        for (let r = 0; r < count; r++) {
          if (r >= batch.length) {
            rows.set([0, 8, 8, 0, 1, 2, 0], r * 7);
            continue;
          }
          const f0 = frames[batch[r]].f0;
          const own = layout(f0);
          // The harmonic spacing in bins of the frame's own DFT, whole and fractional part apart.
          const spacing = (f0 * own.size) / sr;
          rows.set([batch[r] * hop, own.half, Math.floor(spacing), spacing - Math.floor(spacing), size / own.size, own.size / (2 * own.half + 1), Math.floor(fmCap / f0 - 0.5)], r * 7);
        }
        runs.push({ graph: `hnm_analysis_${size}`, rows, width: 7 });
        batches.push({ frames: batch, harmonics });
      }
    }
    const analysed = runs.length ? await device.analyse(x, sr, runs) : [];
    const windows = new Map<number, Float64Array>();
    for (let b = 0; b < batches.length; b++) {
      const [re, im, counts] = analysed[b];
      const { frames: batch, harmonics } = batches[b];
      for (let r = 0; r < batch.length; r++) {
        const fr = frames[batch[r]];
        const K = counts[r];
        // The Hann window's sum over its 2·half + 1 samples.
        const wsum = layout(fr.f0).half;
        fr.amp = new Float64Array(K);
        fr.phase = new Float64Array(K);
        for (let k = 0; k < K; k++) {
          const at = r * harmonics + k;
          fr.amp[k] = (2 * Math.hypot(re[at], im[at])) / wsum;
          fr.phase[k] = Math.atan2(im[at], re[at]);
        }
        if (K === 0) continue;
        // The fundamental in float64, by the library's own sum: the cubic phase and the pitch marks follow its
        // phase, and where it is weak beside its neighbours float32 moves a mark (and its grain) by a sample.
        const half = wsum;
        const len = 2 * half + 1;
        let w = windows.get(len);
        if (!w) windows.set(len, (w = hann(len, false)));
        const omega = (TWO_PI * fr.f0) / sr;
        const dr = Math.cos(omega);
        const di = -Math.sin(omega);
        let er = Math.cos(omega * half);
        let ei = Math.sin(omega * half);
        let cr = 0;
        let ci = 0;
        for (let i = 0; i < len; i++) {
          const j = batch[r] * hop - half + i;
          const v = j >= 0 && j < L ? x[j] * w[i] : 0;
          cr += v * er;
          ci += v * ei;
          const t = er * dr - ei * di;
          ei = er * di + ei * dr;
          er = t;
        }
        fr.amp[0] = (2 * Math.hypot(cr, ci)) / wsum;
        fr.phase[0] = Math.atan2(ci, cr);
      }
    }

    // Harmonic part at the original pitch: cubic phase interpolation of θ₁.
    const theta1 = frames.map((fr) => (fr.phase.length ? fr.phase[0] : 0));
    const cubic: HnmModel['cubic'] = [];
    const phi = new Float64Array(L);
    for (let i = 0; i + 1 < nFrames; i++) {
      const w0 = (TWO_PI * frames[i].f0) / sr;
      const w1 = (TWO_PI * frames[i + 1].f0) / sr;
      const th0 = theta1[i];
      const th1 = theta1[i + 1];
      const T = hop;
      const M = Math.round((th0 + w0 * T - th1 + ((w1 - w0) * T) / 2) / TWO_PI);
      const d = th1 - th0 - w0 * T + TWO_PI * M;
      const c = { a: (3 / (T * T)) * d - (w1 - w0) / T, b: (-2 / (T * T * T)) * d + (w1 - w0) / (T * T), th: th0, w: w0 };
      cubic.push(c);
      const start = i * hop;
      const end = Math.min(L, start + hop);
      for (let s = start; s < end; s++) {
        const t = s - start;
        phi[s] = c.th + c.w * t + c.a * t * t + c.b * t * t * t;
      }
    }
    const offsets = frames.map((fr) => {
      const o = new Float64Array(fr.amp.length);
      for (let k = 1; k <= o.length; k++) o[k - 1] = princArg(fr.phase[k - 1] - k * fr.phase[0]);
      return o;
    });
    const original = pack(shape, phi, frames.map((fr, i): Partials => ({ amp: fr.amp, rel: offsets[i] })), L);
    const noise = unpack(shape, (await device.synthesise(sr, [original])).banks[0], original, L);
    for (let s = 0; s < L; s++) noise[s] = x[s] - noise[s];
    return { frames, cubic, offsets, noise };
  };

  /**
   * retime.ts retimeResidual's marks, and each grain's source and length;
   * undefined when no grain lands anywhere (the residual is kept).
   */
  const grains = (shape: Shape, phiA: Float64Array, phiS: Float64Array, active: Uint8Array, n: number): { first: Float32Array; marks: Float32Array } | undefined => {
    const { marks: capacity, slots } = shape.retime;
    const marks = (phi: Float64Array): number[] => {
      const m: number[] = [];
      for (let s = 1; s < n; s++) {
        if (!active[s] || !active[s - 1]) continue;
        if (Math.floor(phi[s] / TWO_PI) !== Math.floor(phi[s - 1] / TWO_PI)) m.push(s);
      }
      return m;
    };
    const am = marks(phiA);
    const sm = marks(phiS);
    if (am.length === 0 || sm.length === 0) return undefined;
    if (sm.length > capacity) throw new Error(`the hnm re-timing graph takes ${capacity} pitch marks, the shifted signal has ${sm.length}`);
    const rows = new Float32Array(sm.length * 3);
    // A sample no grain covers starts at the unused rows.
    const first = new Float32Array(n).fill(capacity);
    const last = new Int32Array(n);
    let j = 0;
    for (let p = 0; p < sm.length; p++) {
      const s = sm[p];
      while (j + 1 < am.length && Math.abs(am[j + 1] - s) <= Math.abs(am[j] - s)) j++;
      const dphi = s + 1 < n ? phiS[s + 1] - phiS[s] : phiS[s] - phiS[s - 1];
      const T = dphi > 1e-6 ? TWO_PI / dphi : 0;
      const half = Math.max(2, Math.min(4096, Math.round(T)));
      rows.set([s, am[j] - s, half], p * 3);
      for (let o = Math.max(0, s - half + 1); o < Math.min(n, s + half); o++) {
        if (first[o] === capacity) first[o] = p;
        last[o] = p;
      }
    }
    for (let o = 0; o < n; o++) {
      if (first[o] !== capacity && last[o] - first[o] >= slots) {
        throw new Error(`the hnm re-timing graph takes ${slots} grains over one sample, sample ${o} lies within grains ${first[o]} to ${last[o]}`);
      }
    }
    return { first, marks: rows };
  };

  const hnmKept = new WeakMap<Float32Array, Kept<HnmModel>>();
  const hnm = async (x: Float32Array, sr: number, semitones: number, track: F0Track): Promise<Float32Array> => {
    const L = x.length;
    if (L === 0) return new Float32Array(0);
    const shape = shapeOf(sr);
    if (L > shape.maxSamples) throw new Error(`the hnm graphs take up to ${shape.maxSamples} samples, got ${L}`);
    let kept = hnmKept.get(x);
    if (!kept || kept.track !== track || kept.sampleRate !== sr) {
      const model = hnmModel(x, sr, track);
      hnmKept.set(x, (kept = { track, sampleRate: sr, model }));
      model.catch(() => hnmKept.delete(x));
    }
    const { frames, cubic, offsets, noise } = await kept.model;
    const ratio = semitonesToRatio(semitones);
    const { hop } = shape;
    const nFrames = frames.length;

    // Shifted harmonic part: Φ₁ integrated from f0·ratio (linear within a segment).
    const fShift = frames.map((fr) => fr.f0 * ratio);
    const startPhase = new Float64Array(nFrames);
    for (let i = 1; i < nFrames; i++) startPhase[i] = startPhase[i - 1] + (Math.PI * hop * (fShift[i - 1] + fShift[i])) / sr;
    const phiS = new Float64Array(L);
    // For the pitch marks: both phases where both frames of a segment are voiced, 0 elsewhere (as the library's arrays).
    const phiA = new Float64Array(L);
    const phiM = new Float64Array(L);
    const active = new Uint8Array(L);
    let anchor = 0;
    for (let i = 0; i + 1 < nFrames; i++) {
      const start = i * hop;
      const end = Math.min(L, start + hop);
      const w0 = (TWO_PI * fShift[i]) / sr;
      const w1 = (TWO_PI * fShift[i + 1]) / sr;
      for (let s = start; s < end; s++) {
        const t = s - start;
        phiS[s] = startPhase[i] + w0 * t + ((w1 - w0) * t * t) / (2 * hop);
      }
      // The original fundamental phase, unwrapped, where both frames of the segment are voiced.
      if (frames[i].amp.length === 0 || frames[i + 1].amp.length === 0) continue;
      if (i === 0 || frames[i - 1].amp.length === 0) anchor = cubic[i].th;
      const c = cubic[i];
      for (let s = start; s < end; s++) {
        const t = s - start;
        phiA[s] = anchor + c.w * t + c.a * t * t + c.b * t * t * t;
        phiM[s] = phiS[s];
        active[s] = 1;
      }
      anchor += c.w * hop + c.a * hop * hop + c.b * hop * hop * hop;
    }
    const partials = frames.map((fr, i): Partials => {
      if (fr.amp.length === 0) return NO_PARTIALS;
      const f1 = fShift[i];
      const fm = (fr.amp.length + 0.5) * fr.f0;
      const K = Math.max(0, Math.floor(fm / f1 - 0.5));
      const amp = new Float64Array(K);
      const rel = new Float64Array(K);
      const gain = Math.sqrt(f1 / fr.f0);
      for (let k = 1; k <= K; k++) {
        const e = hnmEnvelopeAt(fr, k * f1);
        const tilt = k === 1 ? fundamentalTilt(hnmEnvelopeAt(fr, fr.f0), e, f1 / fr.f0) : 0;
        amp[k - 1] = Number.isFinite(e) ? Math.exp(e + tilt) * gain : 0;
        const src = Math.min(fr.amp.length, Math.max(1, Math.round((k * f1) / fr.f0)));
        rel[k - 1] = offsets[i][src - 1];
      }
      return { amp, rel };
    });
    const shifted = pack(shape, phiS, partials, L);

    // Noise part: re-timed with the new periods where voiced. Voicing weight, linear between frame flags.
    const weight = new Float32Array(L);
    for (let s = 0; s < L; s++) {
      const i = Math.floor(s / hop);
      const u = s / hop - i;
      weight[s] = (1 - u) * (frames[i].amp.length > 0 ? 1 : 0) + u * ((frames[i + 1]?.amp.length ?? 0) > 0 ? 1 : 0);
    }
    const marked = grains(shape, phiA, phiM, active, L);
    const result = await device.synthesise(sr, [shifted], marked && { res: noise, weight, ...marked });
    const y = unpack(shape, result.banks[0], shifted, L);
    const moved = result.moved ?? noise;
    for (let s = 0; s < L; s++) y[s] += moved[s];
    return y;
  };

  return { whisp, hnm };
}
