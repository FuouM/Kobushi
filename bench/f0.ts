/**
 * bench/f0.ts — compare the f0 trackers (src/f0.ts) on the same clips with the
 * same scoring.
 *
 * Sets:
 *   synthetic — synthVoice clips with an exact per-sample f0 (steady, vibrato,
 *               an unvoiced noise segment), so voicing is known too.
 *   teto-flat — the fixture's flat take, sung on C4: reference C4 over the
 *               note interiors (pitch only; the take has no voicing truth).
 *   teto-sung — the fixture's sung take against its MIDI notes over the note
 *               interiors (pitch only; a singer is never exactly on the note,
 *               so read RPA/RCA, not median cents).
 *   vocadito  — optional: Vocadito (Bittner et al. 2021, CC BY 4.0, 40 solo
 *               vocal tracks with f0 annotations). Download it from
 *               https://zenodo.org/records/5578807, unzip, pass --vocadito <dir>
 *               (`npm run bench:fetch -- vocadito` puts a 24-track subset in
 *               .scratch/datasets/vocadito/raw). Never commit it.
 * Every tracker runs at its defaults with the same search range (--fmin/--fmax,
 * default 60–800 Hz, which covers all sets).
 *
 * Scores (mir_eval-style, pitch from each frame's f0 whatever its voicing):
 *   RPA     % of reference-voiced frames within 50 cents
 *   RCA     the same, octave errors forgiven
 *   cents   median |error| over reference-voiced frames
 *   V/UV    % of frames whose voicing decision differs (sets with voicing truth)
 *   ms/s    time per second of audio
 *
 *   node --experimental-strip-types --no-warnings bench/f0.ts \
 *     [--trackers yin,swiftf0,astraf0-light,...] [--vocadito <dir>] [--limit N] [--fmin 60] [--fmax 800]
 *     [--fcpe .scratch/models/fcpe.onnx] [--astraf0 .scratch/models/astraf0.onnx]
 *     [--hspe .scratch/models/hspe_offline.onnx] [--hspe-fast .scratch/models/hspe_fast.onnx]
 *
 * The trackers are trackF0's and AstraF0_Light (src/astraf0-light.ts).
 * --fcpe, --astraf0, --hspe and --hspe-fast add FCPE (src/fcpe.ts), AstraF0
 * (src/astraf0.ts), HSPE and HSPE-Fast (src/hspe.ts), run by onnxruntime-node
 * on the CPU with one thread; scripts/export-fcpe.py and
 * scripts/export-astraf0.py write the first two files, the README says where
 * HSPE's are.
 */

import { readdirSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { synthVoice, type F0Track } from '../src/index.ts';
import { trackF0, F0_METHODS, type F0Method, type F0Options } from '../src/f0.ts';
import { fcpe } from '../src/fcpe.ts';
import { astraF0 } from '../src/astraf0.ts';
import { astraF0Light } from '../src/astraf0-light.ts';
import { hspe } from '../src/hspe.ts';
import { ortRunner, type ModelRunner } from '../src/neural.ts';
import { loadRetuneFixture, targetF0 } from './retune.ts';
import { readVocadito } from './corpora/vocadito.ts';

/** Reference f0 at given times (Hz, 0 = unvoiced); `voicingKnown` = 0 frames are truly unvoiced. */
export interface F0Clip {
  id: string;
  signal: Float32Array;
  sampleRate: number;
  times: Float64Array;
  f0: Float64Array;
  voicingKnown: boolean;
}

export interface F0Counts {
  voicedRef: number;
  withinPitch: number;
  withinChroma: number;
  cents: number[];
  frames: number;
  vuvErrors: number;
  seconds: number;
  ms: number;
}

const HOP_S = 0.005;

function sampleTrackAt(track: F0Track, t: number): { f0: number; voiced: boolean } {
  const pos = (t * track.sampleRate) / track.hop;
  const n = track.f0.length;
  const i = Math.max(0, Math.min(n - 1, Math.floor(pos)));
  const j = Math.min(n - 1, i + 1);
  const a = Math.max(0, Math.min(1, pos - i));
  const fi = track.f0[i];
  const fj = track.f0[j];
  const f0 = fi > 0 && fj > 0 ? fi * Math.pow(fj / fi, a) : fi > 0 ? fi : fj;
  return { f0, voiced: track.voiced[Math.max(0, Math.min(n - 1, Math.round(pos)))] === 1 };
}

export function scoreTrack(clip: F0Clip, track: F0Track): Omit<F0Counts, 'seconds' | 'ms'> {
  const c = { voicedRef: 0, withinPitch: 0, withinChroma: 0, cents: [] as number[], frames: 0, vuvErrors: 0 };
  for (let k = 0; k < clip.times.length; k++) {
    const ref = clip.f0[k];
    const est = sampleTrackAt(track, clip.times[k]);
    if (clip.voicingKnown) {
      c.frames++;
      if (ref > 0 !== est.voiced) c.vuvErrors++;
    }
    if (ref <= 0) continue;
    c.voicedRef++;
    if (!(est.f0 > 0)) continue;
    const cents = 1200 * Math.log2(est.f0 / ref);
    c.cents.push(Math.abs(cents));
    if (Math.abs(cents) <= 50) c.withinPitch++;
    const chroma = cents - 1200 * Math.round(cents / 1200);
    if (Math.abs(chroma) <= 50) c.withinChroma++;
  }
  return c;
}

/** Reference sampled every HOP_S from a per-sample f0 (0 = unvoiced). */
function fromPerSample(id: string, signal: Float32Array, sampleRate: number, perSample: Float32Array, voicingKnown: boolean): F0Clip {
  const n = Math.floor(signal.length / sampleRate / HOP_S);
  const times = new Float64Array(n);
  const f0 = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    times[k] = k * HOP_S;
    f0[k] = perSample[Math.min(perSample.length - 1, Math.round(times[k] * sampleRate))];
  }
  return { id, signal, sampleRate, times, f0, voicingKnown };
}

export function syntheticF0Clips(sampleRate = 44100): F0Clip[] {
  const specs = [
    { f0: 110, vibratoDepth: 0 },
    { f0: 150, vibratoDepth: 0.02 },
    { f0: 220, vibratoDepth: 0.03 },
    { f0: 330, vibratoDepth: 0.04 },
    { f0: 520, vibratoDepth: 0.03 },
  ];
  return specs.map((s) => {
    const v = synthVoice({ sampleRate, duration: 2, ...s });
    return fromPerSample(`synth-${s.f0}-vib${s.vibratoDepth}`, v.signal, sampleRate, v.f0, true);
  });
}

/** Keep only note interiors (trim `trimS` at each end) of a step reference. */
function interiors(perSample: Float32Array, sampleRate: number, trimS: number): Float32Array {
  const out = new Float32Array(perSample.length);
  const trim = Math.round(trimS * sampleRate);
  let a = 0;
  while (a < perSample.length) {
    let b = a;
    while (b < perSample.length && perSample[b] === perSample[a]) b++;
    if (perSample[a] > 0) out.fill(perSample[a], Math.min(b, a + trim), Math.max(a + trim, b - trim));
    a = b;
  }
  return out;
}

export function tetoF0Clips(dir: string): F0Clip[] {
  const fx = loadRetuneFixture(dir);
  const midi = interiors(targetF0(fx, 'midi'), fx.sampleRate, 0.08);
  const c4 = midi.map((v) => (v > 0 ? 440 * Math.pow(2, -9 / 12) : 0));
  return [
    fromPerSample('teto-flat', fx.flat, fx.sampleRate, c4, false),
    fromPerSample('teto-sung', fx.sung, fx.sampleRate, midi, false),
  ];
}

export function vocaditoClips(dir: string, limit = Infinity): F0Clip[] {
  const ids = readdirSync(join(dir, 'Audio'))
    .map((f) => /^vocadito_(\d+)\.wav$/.exec(f)?.[1])
    .filter((s): s is string => s !== undefined)
    .map(Number)
    .sort((a, b) => a - b)
    .slice(0, limit);
  return ids.map((id) => ({ id: `vocadito-${id}`, ...readVocadito(dir, id), voicingKnown: true }));
}

const noCounts = (): F0Counts => ({ voicedRef: 0, withinPitch: 0, withinChroma: 0, cents: [], frames: 0, vuvErrors: 0, seconds: 0, ms: 0 });

function addTrack(total: F0Counts, clip: F0Clip, track: F0Track, ms: number): void {
  total.ms += ms;
  total.seconds += clip.signal.length / clip.sampleRate;
  const c = scoreTrack(clip, track);
  total.voicedRef += c.voicedRef;
  total.withinPitch += c.withinPitch;
  total.withinChroma += c.withinChroma;
  for (const x of c.cents) total.cents.push(x);
  total.frames += c.frames;
  total.vuvErrors += c.vuvErrors;
}

/** The trackers that need no model file. */
const TRACKERS = ['astraf0-light', ...F0_METHODS] as const;

export function runTracker(clips: F0Clip[], method: F0Method | 'astraf0-light', opts: F0Options): F0Counts {
  const total = noCounts();
  for (const clip of clips) {
    const t0 = performance.now();
    const { signal, sampleRate } = clip;
    const track = method === 'astraf0-light' ? astraF0Light(signal, sampleRate, opts) : trackF0(signal, sampleRate, method, opts);
    addTrack(total, clip, track, performance.now() - t0);
  }
  return total;
}

/** The same for a tracker that runs an external model. */
export async function runModelTracker(clips: F0Clip[], track: (clip: F0Clip) => Promise<F0Track>): Promise<F0Counts> {
  const total = noCounts();
  for (const clip of clips) {
    const t0 = performance.now();
    const result = await track(clip);
    addTrack(total, clip, result, performance.now() - t0);
  }
  return total;
}

export function summarise(c: F0Counts): { rpa: number; rca: number; cents: number; vuv: number; msPerSec: number } {
  const sorted = c.cents.slice().sort((a, b) => a - b);
  return {
    rpa: (100 * c.withinPitch) / c.voicedRef,
    rca: (100 * c.withinChroma) / c.voicedRef,
    cents: sorted.length ? sorted[sorted.length >> 1] : NaN,
    vuv: c.frames ? (100 * c.vuvErrors) / c.frames : NaN,
    msPerSec: c.ms / c.seconds,
  };
}

function arg(argv: string[], name: string): string | undefined {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 ? argv[i + 1] : undefined;
}

type ModelTracker = (x: Float32Array, sampleRate: number, run: ModelRunner, opts: F0Options) => Promise<F0Track>;

/** The trackers that need a model file, by the argument that names it. */
const MODEL_TRACKERS: Record<string, ModelTracker> = {
  fcpe,
  astraf0: astraF0,
  hspe,
  'hspe-fast': (x, sampleRate, run, opts) => hspe(x, sampleRate, run, { ...opts, model: 'fast' }),
};

async function loadModel(path: string): Promise<ModelRunner> {
  const ort = await import('onnxruntime-node');
  return ortRunner(ort, await ort.InferenceSession.create(path, { intraOpNumThreads: 1 }));
}

async function main(): Promise<void> {
  const argv = process.argv.slice(2);
  const wanted = arg(argv, 'trackers')?.split(',');
  const methods = TRACKERS.filter((m) => !wanted || wanted.includes(m));
  const opts: F0Options = { fmin: Number(arg(argv, 'fmin') ?? 60), fmax: Number(arg(argv, 'fmax') ?? 800) };
  const sets: { id: string; clips: F0Clip[] }[] = [
    { id: 'synthetic', clips: syntheticF0Clips() },
    ...tetoF0Clips(fileURLToPath(new URL('../test/fixtures/teto-apple/', import.meta.url))).map((c) => ({ id: c.id, clips: [c] })),
  ];
  const voc = arg(argv, 'vocadito');
  if (voc) sets.push({ id: 'vocadito', clips: vocaditoClips(voc, Number(arg(argv, 'limit') ?? Infinity)) });

  const head = ['set', 'tracker', 'RPA %', 'RCA %', 'cents', 'V/UV %', 'ms/s'];
  const lines = [`| ${head.join(' | ')} |`, `|${head.map(() => '---').join('|')}|`];
  const models: { id: string; track: ModelTracker; run: ModelRunner }[] = [];
  for (const [id, track] of Object.entries(MODEL_TRACKERS)) {
    const path = arg(argv, id);
    if (path) models.push({ id, track, run: await loadModel(path) });
  }
  for (const set of sets) {
    const scores: [string, F0Counts][] = methods.map((m) => [m, runTracker(set.clips, m, opts)]);
    for (const { id, track, run } of models) {
      scores.push([id, await runModelTracker(set.clips, (c) => track(c.signal, c.sampleRate, run, opts))]);
    }
    for (const [id, counts] of scores) {
      const s = summarise(counts);
      lines.push(
        `| ${set.id} | ${id} | ${s.rpa.toFixed(1)} | ${s.rca.toFixed(1)} | ${s.cents.toFixed(1)} | ` +
          `${Number.isNaN(s.vuv) ? '-' : s.vuv.toFixed(1)} | ${s.msPerSec.toFixed(0)} |`,
      );
    }
  }
  console.log(lines.join('\n'));
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
