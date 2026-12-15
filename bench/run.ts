/**
 * bench/run.ts — run several pitch shifters side by side and score them.
 *
 *   node --experimental-strip-types --no-warnings bench/run.ts \
 *     [--data synthetic | <folder of .wav>] [--limit 20] [--max-seconds 10] \
 *     [--methods psola,wsola,pv,pv-formant,lpc] [--shifts -12,-5,-2,2,5,12] \
 *     [--external external.json] [--out <dir>]   (default: <os tmpdir>/kobushi-bench)
 *
 * external.json: [{"id":"rubberband-r3","command":["rubberband","-3","-F","-p","{st}","{in}","{out}"],
 *                  "license":"GPL-2.0+","preservesFormants":true}]
 *
 * Writes results.json (every measurement) and results.csv to --out and prints
 * a mean-per-method-and-shift table.
 */

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { Clip, Measurement, PitchShifter } from './types.ts';
import { builtinShifters, commandShifter, type CommandShifterSpec } from './shifters.ts';
import { syntheticClips, wavFolderClips } from './dataset.ts';
import {
  f0Track,
  referenceToTrack,
  f0Scores,
  envelopeDistance,
  logSpectralDistance,
  siSdr,
  peakAbs,
  fitLength,
} from './metrics.ts';

function arg(argv: string[], name: string): string | undefined {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 ? argv[i + 1] : undefined;
}

export async function measure(sh: PitchShifter, clip: Clip, st: number): Promise<Measurement> {
  const { signal: x, sampleRate: sr } = clip;
  const ratio = Math.pow(2, st / 12);
  const t0 = performance.now();
  const raw = await sh.shift(x, sr, st);
  const ms = performance.now() - t0;
  const y = fitLength(raw, x.length);
  const back = fitLength(await sh.shift(y, sr, -st), x.length);

  const outTrack = f0Track(y, sr);
  const inTrack = clip.referenceF0 ? referenceToTrack(clip.referenceF0, outTrack) : f0Track(x, sr);
  const f0 = f0Scores(inTrack, outTrack, ratio);
  return {
    clip: clip.id,
    method: sh.id,
    semitones: st,
    lengthOk: raw.length === x.length,
    lengthDelta: raw.length - x.length,
    f0MedianAbsCents: f0.medianAbsCents,
    grossPitchErrorPct: f0.grossPitchErrorPct,
    vuvErrorPct: f0.vuvErrorPct,
    envelopeLsdDb: envelopeDistance(x, y, sr),
    roundTripLsdDb: logSpectralDistance(x, back, sr),
    roundTripSiSdrDb: siSdr(x, back),
    msPerSecond: ms / (x.length / sr),
    peak: peakAbs(y),
  };
}

const COLS: (keyof Measurement)[] = [
  'f0MedianAbsCents',
  'grossPitchErrorPct',
  'vuvErrorPct',
  'envelopeLsdDb',
  'roundTripLsdDb',
  'roundTripSiSdrDb',
  'msPerSecond',
];

export function summarize(rows: Measurement[]): string {
  const groups = new Map<string, Measurement[]>();
  for (const r of rows) {
    const k = `${r.method}\t${r.semitones}`;
    groups.set(k, [...(groups.get(k) ?? []), r]);
  }
  const head = ['method', 'st', 'len ok', 'f0 |cents|', 'GPE %', 'V/UV %', 'env LSD dB', 'RT LSD dB', 'RT SI-SDR dB', 'ms/s'];
  const lines = [`| ${head.join(' | ')} |`, `|${head.map(() => '---').join('|')}|`];
  for (const [k, g] of groups) {
    const [method, st] = k.split('\t');
    const lenOk = g.filter((r) => r.lengthOk).length;
    const means = COLS.map((c) => {
      const v = g.map((r) => r[c] as number).filter((n) => Number.isFinite(n));
      return v.length ? (v.reduce((a, b) => a + b, 0) / v.length).toFixed(1) : 'n/a';
    });
    lines.push(`| ${method} | ${st} | ${lenOk}/${g.length} | ${means.join(' | ')} |`);
  }
  return lines.join('\n');
}

function toCsv(rows: Measurement[]): string {
  const keys = Object.keys(rows[0] ?? {}) as (keyof Measurement)[];
  const esc = (v: unknown) => {
    const s = String(v);
    return /[",\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
  };
  return [keys.join(','), ...rows.map((r) => keys.map((k) => esc(r[k])).join(','))].join('\n') + '\n';
}

async function main(): Promise<void> {
  const argv = process.argv.slice(2);
  const data = arg(argv, 'data') ?? 'synthetic';
  const limit = Number(arg(argv, 'limit') ?? Infinity);
  const maxSeconds = Number(arg(argv, 'max-seconds') ?? 10);
  const shifts = (arg(argv, 'shifts') ?? '-12,-5,-2,2,5,12').split(',').map(Number);
  const outDir = arg(argv, 'out') ?? join(tmpdir(), 'kobushi-bench');
  const wanted = arg(argv, 'methods')?.split(',');

  let shifters = builtinShifters();
  if (wanted) shifters = shifters.filter((s) => wanted.includes(s.id));
  const ext = arg(argv, 'external');
  if (ext) {
    const specs = JSON.parse(readFileSync(ext, 'utf8')) as CommandShifterSpec[];
    shifters.push(...specs.map(commandShifter));
  }

  const clips = data === 'synthetic' ? syntheticClips() : await wavFolderClips(data, limit, maxSeconds);
  console.log(`${clips.length} clips × ${shifters.length} shifters × ${shifts.length} shifts`);
  const rows: Measurement[] = [];
  for (const clip of clips) {
    for (const sh of shifters) {
      for (const st of shifts) {
        try {
          rows.push(await measure(sh, clip, st));
        } catch (e) {
          console.error(`${sh.id} ${clip.id} ${st}: ${(e as Error).message}`);
        }
      }
    }
  }
  mkdirSync(outDir, { recursive: true });
  writeFileSync(join(outDir, 'results.json'), JSON.stringify(rows, null, 1));
  writeFileSync(join(outDir, 'results.csv'), toCsv(rows));
  console.log(summarize(rows));
  console.log(`\nwrote ${join(outDir, 'results.json')} and results.csv`);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) await main();
