/**
 * bench/run.ts — the benchmark suite: every pitch shifter on every clip of
 * every corpus at every shift, scored and reported.
 *
 *   npm run bench:fetch -- all            # once: download + prepare the corpora
 *   npm run bench:suite -- [--corpora ptdb,vctk,vocalset,vocadito,synthetic,teto | <folder of .wav>]
 *     [--methods psola,wsola,...] [--shifts -12,-7,-4,4,7,12] [--limit N] [--jobs N]
 *     [--no-roundtrip] [--mos] [--external external.json] [--cache <dir>] [--out <dir>]
 *     [--baseline <name>] [--compare <name>] [--resume]
 *   npm run bench                         # quick: synthetic + teto, no download
 *
 * --corpora    named corpora (bench/corpora/index.ts) and/or folders of WAVs
 *              (each folder is a corpus named after it, files cropped to 6 s).
 *              Default: all six named corpora.
 * --methods    default every method in PITCH_SHIFT_METHODS, at its defaults.
 * --limit      first N clips of each corpus (the subsets are ordered so any
 *              prefix stays balanced across speakers / sex).
 * --jobs       worker threads, default cores − 1; tasks are (clip, method).
 * --no-roundtrip  skip the shift-back pass (halves the run time); RT columns are dropped.
 * --mos [cpu|gpu]  also score every output (and input) with UTMOS (bench/utmos).
 *              cpu (default): the TypeScript model in every worker (weights from
 *              bench/utmos/fetch.ts); about 0.55 s of compute per second of audio
 *              on an idle core and ~0.5 GB of memory per worker.
 *              gpu: one ONNX Runtime session on DirectML in the main thread
 *              (bench/utmos/gpu.ts; files from bench/utmos/export_onnx.py); about
 *              0.011 s per second of audio on an RTX 3060, the same scores to 4
 *              decimals. Fails at start-up where DirectML is not available.
 * --resume     continue a stopped run: tasks already in <out>/progress.jsonl are
 *              skipped. Every finished task (one clip × one method, all shifts) is
 *              appended there as it completes, so Ctrl-C loses only the tasks the
 *              workers were on. The settings must match the stopped run's.
 * Logging: progress (tasks done, share of the estimated work, elapsed, time
 *              left) every 15 s on stderr, errors as they happen; <out>/run.log
 *              gets the same plus one line per finished task (clip, method, seconds).
 * --external   JSON list of extra shifters (see shifters.ts): command-line tools,
 *              [{"id":"rubberband-r3","command":["rubberband","-3","-F","-p","{st}","{in}","{out}"],
 *                "license":"GPL-2.0+","preservesFormants":true}]
 *              and built-in methods with other options,
 *              [{"id":"whisp-4","options":{"method":"whisp","whisp":{"periods":4}}}]
 * --out        default .scratch/bench; gets results.json (every row), results.csv, report.md.
 * --baseline   also save the per-corpus, per-method medians to bench/baselines/<name>.json.
 * --compare    add Δ vs bench/baselines/<name>.json to the report and flag
 *              regressions beyond each metric's tolerance (bench/report.ts).
 */

import { appendFileSync, existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { basename, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import type { Clip, Measurement, PitchShifter } from './types.ts';
import type { F0Track } from '../src/yin.ts';
import { builtinShifters, externalShifter, type CommandShifterSpec, type VariantShifterSpec } from './shifters.ts';
import { wavFolderClips } from './dataset.ts';
import { CORPORA, CORPUS_INFO, loadCorpus } from './corpora/index.ts';
import { cacheRoot } from './corpora/remote.ts';
import { MAX_SECONDS } from './corpora/prepare.ts';
import { f0Track, referenceToTrack, f0Scores, envelopeDistance, harmonicsToNoise, logSpectralDistance, siSdr, peakAbs, fitLength } from './metrics.ts';
import { activeMetrics, aggregate, loadBaseline, renderReport, saveBaseline, findRegressions, methodTable, toCsv, type Settings } from './report.ts';
import { loadUtmos, utmosInput } from './utmos/index.ts';
import { loadUtmosGpu } from './utmos/gpu.ts';

const REPO = fileURLToPath(new URL('../', import.meta.url));

/** What `measure` needs about the input; computed once per clip and reused for every shifter and shift. */
export interface InputAnalysis {
  /** Expected f0 before the ratio: the clip's reference, else YIN on the input. */
  track: F0Track;
  hnr: number;
  /** UTMOS of the input (NaN without a scorer). */
  mos: number;
}

/**
 * A MOS predictor, e.g. `await loadUtmos()`. `inputKey` names a clip's input
 * (every worker that meets the clip asks for it), so a scorer shared between
 * workers can score it once.
 */
type MosScorer = (x: Float32Array, sampleRate: number, inputKey?: string) => number | Promise<number>;

export async function analyseInput(clip: Clip, mos?: MosScorer, inputKey?: string): Promise<InputAnalysis> {
  const own = f0Track(clip.signal, clip.sampleRate);
  return {
    track: clip.referenceF0 ? referenceToTrack(clip.referenceF0, own) : own,
    hnr: harmonicsToNoise(clip.signal, clip.sampleRate),
    mos: mos ? await mos(clip.signal, clip.sampleRate, inputKey) : NaN,
  };
}

export interface MeasureOptions {
  corpus?: string;
  /** Shift back and score the round trip (default true). */
  roundTrip?: boolean;
  input?: InputAnalysis;
  /** Score the output with this MOS predictor (extra.utmos, extra.utmosDelta). */
  mos?: MosScorer;
}

export async function measure(sh: PitchShifter, clip: Clip, st: number, opts: MeasureOptions = {}): Promise<Measurement> {
  const { signal: x, sampleRate: sr } = clip;
  const input = opts.input ?? (await analyseInput(clip, opts.mos));
  const ratio = Math.pow(2, st / 12);
  const t0 = performance.now();
  const raw = await sh.shift(x, sr, st);
  const ms = performance.now() - t0;
  const y = fitLength(raw, x.length);
  const back = opts.roundTrip === false ? undefined : fitLength(await sh.shift(y, sr, -st), x.length);
  const f0 = f0Scores(input.track, f0Track(y, sr), ratio);
  const extra: Record<string, number> = {};
  if (opts.mos) {
    extra.utmos = await opts.mos(y, sr);
    extra.utmosDelta = extra.utmos - input.mos;
  }
  return {
    corpus: opts.corpus ?? '',
    clip: clip.id,
    method: sh.id,
    semitones: st,
    lengthOk: raw.length === x.length,
    lengthDelta: raw.length - x.length,
    f0MedianAbsCents: f0.medianAbsCents,
    grossPitchErrorPct: f0.grossPitchErrorPct,
    vuvErrorPct: f0.vuvErrorPct,
    envelopeLsdDb: envelopeDistance(x, y, sr),
    hnrDeltaDb: harmonicsToNoise(y, sr) - input.hnr,
    roundTripLsdDb: back ? logSpectralDistance(x, back, sr) : NaN,
    roundTripSiSdrDb: back ? siSdr(x, back) : NaN,
    msPerSecond: ms / (x.length / sr),
    peak: peakAbs(y),
    extra,
  };
}

interface WorkerConfig {
  external?: string;
  roundTrip: boolean;
  /** UTMOS: off, the TypeScript model in every worker, or one GPU scorer in the main thread. */
  mos: false | 'cpu' | 'gpu';
}

/** Worker → main: score this 16 kHz audio on the GPU. */
interface ScoreRequest {
  score: number;
  wave16: Float32Array;
  inputKey?: string;
}

/** Main → worker: the answer to ScoreRequest `scored`. */
interface ScoreReply {
  scored: number;
  value?: number;
  error?: string;
}

interface Task {
  id: number;
  corpus: string;
  clip: Clip;
  method: string;
  shifts: number[];
}

interface TaskResult {
  id: number;
  rows: Measurement[];
  errors: string[];
  /** Worker time for the task. */
  seconds: number;
}

/** One line of progress.jsonl: the settings (first line), or a finished task. */
type ProgressLine =
  | { kind: 'settings'; settings: Settings }
  | { kind: 'task'; key: string; rows: Measurement[]; errors: string[]; session: number; elapsed: number };

const taskKey = (t: Pick<Task, 'corpus' | 'method'> & { clip: string }) => `${t.corpus}/${t.clip}/${t.method}`;

/** Settings that must match for a run to resume (clip counts follow from corpora + limit). */
const sameRun = (a: Settings, b: Settings) =>
  JSON.stringify([a.corpora, a.methods, a.shifts, a.limit, a.roundTrip, a.mos]) === JSON.stringify([b.corpora, b.methods, b.shifts, b.limit, b.roundTrip, !!b.mos]);

function shiftersFor(external?: string): PitchShifter[] {
  const list = builtinShifters();
  if (external) list.push(...(JSON.parse(readFileSync(external, 'utf8')) as (CommandShifterSpec | VariantShifterSpec)[]).map(externalShifter));
  return list;
}

/** Worker side: one task = one clip × one shifter × every shift. */
function serveTasks(cfg: WorkerConfig): void {
  const shifters = new Map(shiftersFor(cfg.external).map((s) => [s.id, s]));
  const inputs = new Map<string, InputAnalysis>();
  // GPU: resample here, score in the main thread (it owns the one GPU session).
  const waiting = new Map<number, { resolve: (v: number) => void; reject: (e: Error) => void }>();
  let nextScore = 0;
  // Executor form here and in runPool: Promise.withResolvers is ES2024, and the project's lib is ES2022.
  const askMain: MosScorer = (x, sampleRate, inputKey) =>
    new Promise<number>((resolve, reject) => {
      const wave16 = utmosInput(x, sampleRate);
      // The buffer is transferred, so a 16 kHz clip (returned as is) is copied first.
      const request: ScoreRequest = { score: nextScore++, wave16: wave16 === x ? wave16.slice() : wave16, inputKey };
      waiting.set(request.score, { resolve, reject });
      parentPort!.postMessage(request, [request.wave16.buffer as ArrayBuffer]);
    });
  const mosReady: Promise<MosScorer | undefined> = cfg.mos === 'cpu' ? loadUtmos() : Promise.resolve(cfg.mos === 'gpu' ? askMain : undefined);
  parentPort!.on('message', async (m: Task | ScoreReply) => {
    if ('scored' in m) {
      const w = waiting.get(m.scored)!;
      waiting.delete(m.scored);
      if (m.error === undefined) w.resolve(m.value!);
      else w.reject(new Error(m.error));
      return;
    }
    const t = m;
    const t0 = performance.now();
    const result: TaskResult = { id: t.id, rows: [], errors: [], seconds: 0 };
    const key = `${t.corpus}/${t.clip.id}`;
    try {
      const mos = await mosReady;
      let input = inputs.get(key);
      if (!input) inputs.set(key, (input = await analyseInput(t.clip, mos, key)));
      for (const st of t.shifts) {
        try {
          result.rows.push(await measure(shifters.get(t.method)!, t.clip, st, { corpus: t.corpus, roundTrip: cfg.roundTrip, input, mos }));
        } catch (e) {
          result.errors.push(`${key} ${t.method} ${st} st: ${(e as Error).message}`);
        }
      }
    } catch (e) {
      // The input analysis or the scorer failed: no shift of this task can be measured.
      result.errors.push(`${key} ${t.method}: ${(e as Error).message}`);
    }
    result.seconds = (performance.now() - t0) / 1000;
    parentPort!.postMessage(result);
  });
}

/** Run every task on a pool of `jobs` workers; longest tasks first. `onResult` sees each one as it finishes. */
async function runPool(tasks: Task[], jobs: number, cfg: WorkerConfig, onResult: (t: Task, r: TaskResult) => void): Promise<TaskResult[]> {
  const queue = tasks.slice();
  const results: TaskResult[] = [];
  const workers = Array.from({ length: Math.min(jobs, tasks.length) }, () => new Worker(fileURLToPath(import.meta.url), { workerData: cfg }));

  // GPU scoring: one session, one run at a time; a clip's input is scored once for all workers.
  const gpu = cfg.mos === 'gpu' ? await loadUtmosGpu() : undefined;
  let gpuQueue: Promise<unknown> = Promise.resolve();
  const inputScores = new Map<string, Promise<number>>();
  const scoreOnGpu = (r: ScoreRequest): Promise<number> => {
    const cached = r.inputKey === undefined ? undefined : inputScores.get(r.inputKey);
    if (cached) return cached;
    const run = gpuQueue.then(() => gpu!(r.wave16));
    gpuQueue = run.catch(() => undefined);
    if (r.inputKey !== undefined) inputScores.set(r.inputKey, run);
    return run;
  };

  await Promise.all(
    workers.map(async (w) => {
      let finish: (r: TaskResult) => void = () => undefined;
      let fail: (e: Error) => void = () => undefined;
      w.on('message', (m: TaskResult | ScoreRequest) => {
        if (!('score' in m)) return finish(m);
        scoreOnGpu(m).then(
          (value) => w.postMessage({ scored: m.score, value } satisfies ScoreReply),
          (e: Error) => w.postMessage({ scored: m.score, error: e.message } satisfies ScoreReply),
        );
      });
      w.on('error', (e: Error) => fail(e));
      w.on('exit', (code) => fail(new Error(`a worker exited with code ${code} while it had a task`)));
      while (queue.length) {
        const task = queue.shift()!;
        const done = new Promise<TaskResult>((resolve, reject) => {
          finish = resolve;
          fail = reject;
        });
        w.postMessage(task);
        const result = await done;
        results.push(result);
        onResult(task, result);
      }
      fail = () => undefined;
      await w.terminate();
    }),
  );
  return results;
}

/** Timestamped lines to stderr and, with `file`, appended to it; `fileOnly` lines skip stderr. */
function logger(file: string) {
  const stamp = () => new Date().toTimeString().slice(0, 8);
  return (msg: string, fileOnly = false) => {
    const line = `[${stamp()}] ${msg}\n`;
    if (!fileOnly) process.stderr.write(line);
    appendFileSync(file, line);
  };
}

const minutes = (s: number) => (s < 90 ? `${s.toFixed(0)} s` : `${(s / 60).toFixed(1)} min`);

/** Relative cost of a method, to start the slowest tasks first (bench:speed figures). */
const COST: Record<string, number> = { world: 340, whisp: 105, hnm: 100, signalsmith: 86, pghi: 82, 'pv-formant': 64, lpc: 51, pv: 34, wsola: 27, psola: 25 };

async function main(): Promise<void> {
  const argv = process.argv.slice(2);
  const arg = (name: string) => {
    const i = argv.indexOf(`--${name}`);
    return i >= 0 ? argv[i + 1] : undefined;
  };
  const corpora = (arg('corpora') ?? CORPORA.join(',')).split(',');
  const shifts = (arg('shifts') ?? '-12,-7,-4,4,7,12').split(',').map(Number);
  const limit = arg('limit') ? Number(arg('limit')) : Infinity;
  const jobs = Number(arg('jobs') ?? Math.max(1, availableParallelism() - 1));
  const outDir = resolve(arg('out') ?? join(REPO, '.scratch', 'bench'));
  const cache = cacheRoot(arg('cache'));
  // --mos [cpu|gpu]: the value is optional (the next token may be another flag).
  const mosValue = arg('mos');
  const mosDevice = mosValue === undefined || mosValue.startsWith('--') ? 'cpu' : mosValue;
  if (mosDevice !== 'cpu' && mosDevice !== 'gpu') throw new Error(`--mos takes cpu or gpu, got ${mosDevice}`);
  const cfg: WorkerConfig = { external: arg('external') && resolve(arg('external')!), roundTrip: !argv.includes('--no-roundtrip'), mos: argv.includes('--mos') && mosDevice };
  const wanted = arg('methods')?.split(',');
  const methods = shiftersFor(cfg.external)
    .map((s) => s.id)
    .filter((id) => !wanted || wanted.includes(id));
  if (wanted) for (const m of wanted) if (!methods.includes(m)) throw new Error(`unknown method ${m}`);
  const baselinePath = (name: string) => join(REPO, 'bench', 'baselines', `${name}.json`);
  const compareName = arg('compare');
  const compare = compareName ? { name: compareName, baseline: loadBaseline(baselinePath(compareName)) } : undefined;

  const clipsByCorpus = new Map<string, Clip[]>();
  const corpusInfo = { ...CORPUS_INFO };
  for (const c of corpora) {
    if (!CORPORA.includes(c) && existsSync(c) && statSync(c).isDirectory()) {
      const name = basename(resolve(c));
      corpusInfo[name] = `WAV folder ${resolve(c)}`;
      clipsByCorpus.set(name, wavFolderClips(c, limit, MAX_SECONDS));
    } else {
      clipsByCorpus.set(c, loadCorpus(c, cache, limit));
    }
  }
  const settings: Settings = {
    corpora: [...clipsByCorpus.keys()],
    methods,
    shifts,
    limit: Number.isFinite(limit) ? limit : null,
    roundTrip: cfg.roundTrip,
    mos: cfg.mos !== false,
    clips: Object.fromEntries([...clipsByCorpus].map(([c, clips]) => [c, clips.length])),
  };

  // Progress log: settings, then one line per finished task.
  mkdirSync(outDir, { recursive: true });
  const progressPath = join(outDir, 'progress.jsonl');
  const resume = argv.includes('--resume');
  if (!resume) writeFileSync(join(outDir, 'run.log'), '');
  const log = logger(join(outDir, 'run.log'));
  const previous: Extract<ProgressLine, { kind: 'task' }>[] = [];
  let session = 0;
  if (resume) {
    if (!existsSync(progressPath)) throw new Error(`--resume: no ${progressPath}`);
    const lines = readFileSync(progressPath, 'utf8').split('\n').filter(Boolean).map((l) => JSON.parse(l) as ProgressLine);
    const head = lines[0];
    if (head?.kind !== 'settings' || !sameRun(settings, head.settings)) throw new Error(`--resume: ${progressPath} was written with other settings`);
    for (const l of lines) if (l.kind === 'task') previous.push(l);
    session = Math.max(0, ...previous.map((l) => l.session)) + 1;
  } else {
    writeFileSync(progressPath, JSON.stringify({ kind: 'settings', settings } satisfies ProgressLine) + '\n');
  }
  const done = new Set(previous.map((l) => l.key));

  const tasks: Task[] = [];
  for (const [corpus, clips] of clipsByCorpus)
    for (const clip of clips) for (const method of methods) if (!done.has(taskKey({ corpus, clip: clip.id, method }))) tasks.push({ id: tasks.length, corpus, clip, method, shifts });
  tasks.sort((a, b) => (COST[b.method] ?? 1000) * b.clip.signal.length - (COST[a.method] ?? 1000) * a.clip.signal.length);
  const clipCount = [...clipsByCorpus.values()].reduce((a, c) => a + c.length, 0);
  log(
    `${clipCount} clips (${[...clipsByCorpus].map(([c, x]) => `${c} ${x.length}`).join(', ')}) × ${methods.length} methods × ${shifts.length} shifts, ` +
      `round trips ${cfg.roundTrip ? 'on' : 'off'}, UTMOS ${cfg.mos ? 'on' : 'off'}, ${jobs} workers → ${outDir}`,
  );
  if (resume) log(`resuming session ${session}: ${previous.length} tasks done, ${tasks.length} to go`);

  // Progress by estimated work (slowest tasks run first, so a plain task count
  // would overstate the time left early on).
  const weight = (t: Task) => (COST[t.method] ?? 1000) * t.clip.signal.length;
  const totalWork = tasks.reduce((a, t) => a + weight(t), 0);
  let doneWork = 0;
  let finished = 0;
  let lastReport = 0;
  const t0 = performance.now();
  const results = await runPool(tasks, jobs, cfg, (task, r) => {
    const elapsed = (performance.now() - t0) / 1000;
    const line: ProgressLine = { kind: 'task', key: taskKey({ ...task, clip: task.clip.id }), rows: r.rows, errors: r.errors, session, elapsed };
    appendFileSync(progressPath, JSON.stringify(line) + '\n');
    finished++;
    doneWork += weight(task);
    log(`done ${line.key} (${r.rows.length} shifts, ${r.seconds.toFixed(1)} s)`, true);
    for (const e of r.errors) log(`error ${e}`);
    if (elapsed - lastReport > 15 || finished === tasks.length) {
      lastReport = elapsed;
      const share = doneWork / totalWork;
      log(
        `${previous.length + finished}/${previous.length + tasks.length} tasks, ${(100 * share).toFixed(0)} % of this session's work, ` +
          `${minutes(elapsed)} elapsed, ~${minutes((elapsed / share) * (1 - share))} left`,
      );
    }
  });
  if (results.length !== tasks.length) throw new Error(`${tasks.length - results.length} tasks returned no result`);
  // Wall time over every session: each one's last finished task.
  const sessionEnd = new Map<number, number>([[session, (performance.now() - t0) / 1000]]);
  for (const l of previous) sessionEnd.set(l.session, Math.max(sessionEnd.get(l.session) ?? 0, l.elapsed));
  const wallSeconds = [...sessionEnd.values()].reduce((a, b) => a + b, 0);
  const rows = [...previous.flatMap((l) => l.rows), ...results.flatMap((r) => r.rows)];
  rows.sort((a, b) => settings.corpora.indexOf(a.corpus) - settings.corpora.indexOf(b.corpus) || a.clip.localeCompare(b.clip) || a.method.localeCompare(b.method) || a.semitones - b.semitones);
  const errors = [...previous.flatMap((l) => l.errors), ...results.flatMap((r) => r.errors)];

  writeFileSync(join(outDir, 'results.json'), JSON.stringify({ settings, wallSeconds, rows, errors }, null, 1));
  writeFileSync(join(outDir, 'results.csv'), toCsv(rows));
  const report = renderReport({ settings, corpusInfo, rows, errors, wallSeconds, jobs, compare });
  writeFileSync(join(outDir, 'report.md'), report);

  const byMethod = aggregate(rows, (r) => r.method);
  const metrics = activeMetrics(settings);
  for (const c of settings.corpora) {
    if (!byMethod[c]) continue;
    console.log(`\n${c}`);
    console.log(methodTable(byMethod[c], metrics, compare?.baseline.table[c]));
  }
  if (compare) {
    const reg = findRegressions(byMethod, compare.baseline.table);
    console.log(`\n${reg.length} regressions vs ${compare.name}`);
    for (const r of reg) console.log(`  ${r.corpus} / ${r.method}: ${r.metric} ${r.base.toFixed(2)} → ${r.now.toFixed(2)}`);
  }
  const baseline = arg('baseline');
  if (baseline) {
    saveBaseline(baselinePath(baseline), settings, byMethod);
    console.log(`\nsaved baseline ${baselinePath(baseline)}`);
  }
  if (errors.length) log(`${errors.length} errors (listed in report.md and run.log)`);
  log(`wall time ${(wallSeconds / 60).toFixed(1)} min; wrote ${join(outDir, 'report.md')}, results.json, results.csv`);
}

if (!isMainThread) serveTasks(workerData as WorkerConfig);
else if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
