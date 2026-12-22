/**
 * bench/run.ts — the benchmark suite: every pitch shifter on every clip of
 * every corpus at every shift, scored and reported.
 *
 *   npm run bench:fetch -- all            # once: download + prepare the corpora
 *   npm run bench:suite -- [--corpora ptdb,vctk,vocalset,vocadito,synthetic,teto | <folder of .wav>]
 *     [--methods psola,wsola,...] [--shifts -12,-7,-4,4,7,12] [--limit N] [--jobs N]
 *     [--no-roundtrip] [--mos] [--device gpu|cpu] [--external external.json] [--cache <dir>] [--out <dir>]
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
 * --mos        also score every output (and input) with UTMOS (bench/utmos).
 * --device     where the analysis (f0 tracks, harmonics-to-noise, envelope and
 *              log-spectral distances) and UTMOS run. gpu (default): ONNX Runtime
 *              on DirectML in the main thread, a task's outputs per batch
 *              (bench/gpu; graphs from bench/gpu/graphs.py, UTMOS files from
 *              bench/utmos/export_onnx.py); fails at start-up where DirectML is
 *              not available. cpu: bench/metrics.ts and the TypeScript UTMOS
 *              model (weights from bench/utmos/fetch.ts, ~0.5 GB per worker) in
 *              every worker. The two agree to within 0.002 cents, 0.1 points of
 *              voicing error and 0.002 dB (bench/gpu/check.ts), UTMOS to 4 decimals.
 * --resume     continue a stopped run: tasks already in <out>/progress.jsonl are
 *              skipped. Every finished task (one clip × one method, all shifts) is
 *              appended there as it completes, so Ctrl-C loses only the tasks the
 *              workers were on. The settings must match the stopped run's.
 * Logging: progress (tasks done, share of the estimated work, elapsed, time
 *              left) every 15 s on stderr, errors as they happen; <out>/run.log
 *              gets the same plus one line per finished task (clip, method, seconds)
 *              and the error that ended a failed run (a process killed from
 *              outside leaves neither an error nor the closing "wall time" line).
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
import { inspect } from 'node:util';
import { Worker, isMainThread, parentPort, workerData } from 'node:worker_threads';
import type { Clip, Measurement, PitchShifter } from './types.ts';
import { builtinShifters, externalShifter, type CommandShifterSpec, type VariantShifterSpec } from './shifters.ts';
import { wavFolderClips } from './dataset.ts';
import { CORPORA, CORPUS_INFO, loadCorpus } from './corpora/index.ts';
import { cacheRoot } from './corpora/remote.ts';
import { MAX_SECONDS } from './corpora/prepare.ts';
import { activeMetrics, aggregate, loadBaseline, renderReport, saveBaseline, findRegressions, methodTable, toCsv, type Settings } from './report.ts';
import { loadUtmos } from './utmos/index.ts';
import { loadUtmosEncoder } from './utmos/gpu.ts';
import { cpuScoring, measureTask, type Scoring } from './scoring.ts';
import { loadGpuDsp } from './gpu/dsp.ts';
import { deviceSeconds, deviceSecondsByLabel } from './gpu/device.ts';
import { loadGpuWorld } from './gpu/world.ts';
import { DEVICE_USERS, gpuScoring, gpuService, loadDevices, type GpuReply, type GpuRequest } from './gpu/service.ts';

const REPO = fileURLToPath(new URL('../', import.meta.url));

interface WorkerConfig {
  external?: string;
  roundTrip: boolean;
  /** Also score UTMOS. */
  mos: boolean;
  /** Where the analysis and UTMOS run: the GPU service of the main thread, or each worker's own CPU. */
  device: 'gpu' | 'cpu';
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
  /** Worker time for the task, and the part of it inside the shifter. */
  seconds: number;
  shiftSeconds: number;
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
  const gpu = cfg.device === 'gpu' ? gpuScoring(parentPort!, cfg.mos) : undefined;
  // The built-in methods with a GPU port run it instead of the library's code.
  for (const [id, shift] of Object.entries(gpu?.shifts ?? {})) {
    const builtin = shifters.get(id);
    if (builtin) shifters.set(id, { ...builtin, shift });
  }
  const scoringReady: Promise<Scoring> = gpu ? Promise.resolve(gpu.scoring) : cfg.mos ? loadUtmos().then(cpuScoring) : Promise.resolve(cpuScoring());
  parentPort!.on('message', async (m: Task | GpuReply) => {
    if ('gpuReply' in m) return gpu!.onReply(m);
    const t = m;
    const t0 = performance.now();
    const result: TaskResult = { id: t.id, rows: [], errors: [], seconds: 0, shiftSeconds: 0 };
    try {
      const { rows, errors, shiftSeconds } = await measureTask(shifters.get(t.method)!, t.clip, t.shifts, await scoringReady, { corpus: t.corpus, roundTrip: cfg.roundTrip });
      result.rows = rows;
      result.errors = errors;
      result.shiftSeconds = shiftSeconds;
    } catch (e) {
      // The input analysis or the scoring failed: no shift of this task can be measured.
      result.errors.push(`${t.corpus}/${t.clip.id} ${t.method}: ${(e as Error).message}`);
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

  // The GPU sessions live here; the workers send their signals (bench/gpu/service.ts).
  // A failure there ends the run: finished tasks are in progress.jsonl, --resume continues.
  let gpuFailed: (e: Error) => void = () => undefined;
  const gpuFailure = new Promise<never>((_, reject) => {
    gpuFailed = reject;
  });
  const gpu =
    cfg.device === 'gpu'
      ? { dsp: await loadGpuDsp(), world: await loadGpuWorld(), devices: await loadDevices(), encoder: cfg.mos ? await loadUtmosEncoder() : undefined }
      : undefined;
  const serve = gpu && gpuService(gpu.dsp, gpu.world, gpu.devices, gpu.encoder, gpuFailed);
  // A method's GPU sessions are released once no task of a method that uses them is left (see the task order).
  const left = new Map<string, number>();
  for (const t of tasks) left.set(t.method, (left.get(t.method) ?? 0) + 1);
  const finished = async (method: string): Promise<void> => {
    left.set(method, left.get(method)! - 1);
    if (!gpu || left.get(method)! > 0) return;
    const idle = (users: readonly string[]) => users.includes(method) && users.every((m) => !left.get(m));
    if (idle(['world'])) await gpu.world.close();
    for (const [name, users] of Object.entries(DEVICE_USERS) as [keyof typeof DEVICE_USERS, readonly string[]][]) if (idle(users)) await gpu.devices[name].close();
  };

  const pool = Promise.all(
    workers.map(async (w) => {
      let finish: (r: TaskResult) => void = () => undefined;
      let fail: (e: Error) => void = () => undefined;
      w.on('message', (m: TaskResult | GpuRequest) => {
        if ('gpu' in m) serve!(w, m);
        else finish(m);
      });
      w.on('error', (e: Error) => fail(e));
      w.on('exit', (code) => fail(new Error(`a worker exited with code ${code} while it had a task`)));
      while (queue.length) {
        const task = queue.shift()!;
        // Executor form: Promise.withResolvers is ES2024, and the project's lib is ES2022.
        const done = new Promise<TaskResult>((resolve, reject) => {
          finish = resolve;
          fail = reject;
        });
        w.postMessage(task);
        const result = await done;
        results.push(result);
        onResult(task, result);
        await finished(task.method);
      }
      fail = () => undefined;
      await w.terminate();
    }),
  );
  try {
    await Promise.race([pool, gpuFailure]);
  } catch (e) {
    // Stop the other workers; their rejections are this failure's consequence.
    pool.catch(() => undefined);
    await Promise.all(workers.map((w) => w.terminate()));
    throw e;
  }
  if (gpu) await Promise.all([gpu.dsp.close(), gpu.world.close(), gpu.encoder?.close(), ...Object.values(gpu.devices).map((d) => d.close())]);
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

/**
 * Workers by default on the GPU, where the device sets the pace: the CPU
 * the workers keep busy slows its runs too (the same 2-clip run: device
 * busy 90 s with 15 workers, 71 s with 6).
 */
const GPU_JOBS = 6;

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
  const outDir = resolve(arg('out') ?? join(REPO, '.scratch', 'bench'));
  const cache = cacheRoot(arg('cache'));
  const device = arg('device') ?? 'gpu';
  if (device !== 'cpu' && device !== 'gpu') throw new Error(`--device takes gpu or cpu, got ${device}`);
  const jobs = Number(arg('jobs') ?? Math.max(1, Math.min(device === 'gpu' ? GPU_JOBS : Infinity, availableParallelism() - 1)));
  const cfg: WorkerConfig = { external: arg('external') && resolve(arg('external')!), roundTrip: !argv.includes('--no-roundtrip'), mos: argv.includes('--mos'), device };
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
    mos: cfg.mos,
    clips: Object.fromEntries([...clipsByCorpus].map(([c, clips]) => [c, clips.length])),
  };

  // Progress log: settings, then one line per finished task.
  mkdirSync(outDir, { recursive: true });
  const progressPath = join(outDir, 'progress.jsonl');
  const resume = argv.includes('--resume');
  if (!resume) writeFileSync(join(outDir, 'run.log'), '');
  const log = logger(join(outDir, 'run.log'));
  // Whatever ends the run uncaught (main() rejecting, a worker's error rethrown by runPool): Node prints it to
  // stderr and exits non-zero as before; the monitor only adds it to run.log.
  process.on('uncaughtExceptionMonitor', (e) => log(`run failed: ${inspect(e)}`, true));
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
  // On the GPU the tasks go method by method (costliest first, longest clips first within one), so runPool can
  // release a method's sessions once its tasks are done and the device holds few methods' graphs at a time.
  const cost = (t: Task) => (COST[t.method] ?? 1000) * t.clip.signal.length;
  tasks.sort(
    cfg.device === 'gpu'
      ? (a, b) => (COST[b.method] ?? 1000) - (COST[a.method] ?? 1000) || b.method.localeCompare(a.method) || b.clip.signal.length - a.clip.signal.length
      : (a, b) => cost(b) - cost(a),
  );
  const clipCount = [...clipsByCorpus.values()].reduce((a, c) => a + c.length, 0);
  log(
    `${clipCount} clips (${[...clipsByCorpus].map(([c, x]) => `${c} ${x.length}`).join(', ')}) × ${methods.length} methods × ${shifts.length} shifts, ` +
      `round trips ${cfg.roundTrip ? 'on' : 'off'}, UTMOS ${cfg.mos ? 'on' : 'off'}, analysis on the ${cfg.device.toUpperCase()}, ${jobs} workers → ${outDir}`,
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
  // On the GPU, one sample rate at a time: each rate has its own graphs, and two rates' do not fit in 12 GB together.
  const rates = cfg.device === 'gpu' ? [...new Set(tasks.map((t) => t.clip.sampleRate))] : [];
  const phases = rates.length > 1 ? rates.map((sr) => tasks.filter((t) => t.clip.sampleRate === sr)) : [tasks];
  const results: TaskResult[] = [];
  const onResult = (task: Task, r: TaskResult): void => {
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
  };
  for (const phase of phases) results.push(...(await runPool(phase, jobs, cfg, onResult)));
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
  const sum = (pick: (r: TaskResult) => number) => results.reduce((a, r) => a + pick(r), 0);
  log(
    `worker time ${minutes(sum((r) => r.seconds))}, ${minutes(sum((r) => r.shiftSeconds))} of it in the shifters` +
      (cfg.device === 'gpu' ? `; the device ran for ${minutes(deviceSeconds())}` : ''),
  );
  if (cfg.device === 'gpu') {
    const graphs = deviceSecondsByLabel().map(({ label, seconds, runs }) => `${label} ${minutes(seconds)} (${runs} runs, ${((1000 * seconds) / runs).toFixed(1)} ms each)`);
    log(`device time by graph: ${graphs.join(', ')}`);
  }
  log(`wall time ${(wallSeconds / 60).toFixed(1)} min; wrote ${join(outDir, 'report.md')}, results.json, results.csv`);
}

if (!isMainThread) serveTasks(workerData as WorkerConfig);
else if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
