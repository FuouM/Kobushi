/**
 * bench/report.ts — turn suite rows into tables, baselines and report.md.
 *
 * Every score column is a MetricSpec: where its value lives in a row, which
 * direction is better and how large a worsening counts as a regression when a
 * run is compared with a saved baseline. A per-output score computed outside
 * the core measurement (`Measurement.extra[key]`, e.g. a MOS predictor's) only
 * needs a spec here to appear in every table, the baseline and the comparison.
 *
 * Baselines (`bench/baselines/<name>.json`) hold the per-corpus, per-method
 * medians only (numbers, no audio, no paths), so they can be committed.
 */

import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname } from 'node:path';
import type { Measurement } from './types.ts';

export interface MetricSpec {
  key: string;
  /** Column header. */
  label: string;
  better: 'lower' | 'higher';
  /** Worsening beyond this counts as a regression (absolute, or a fraction of the baseline when `relative`). */
  tolerance: number;
  relative?: boolean;
  digits: number;
  /** Aggregate by the mean instead of the median (for shares). */
  mean?: boolean;
  /** Footnote. */
  note: string;
}

export const METRICS: MetricSpec[] = [
  { key: 'lengthOkPct', label: 'len ok %', better: 'higher', tolerance: 0, digits: 0, mean: true, note: 'share of outputs exactly as long as the input' },
  {
    key: 'f0MedianAbsCents',
    label: 'f0 cents',
    better: 'lower',
    tolerance: 2,
    digits: 1,
    note: 'median |cents| between the output f0 (YIN) and the input f0 × ratio (reference f0 × ratio for ptdb, vocadito, synthetic), frames voiced in both',
  },
  { key: 'grossPitchErrorPct', label: 'GPE %', better: 'lower', tolerance: 2, digits: 1, note: 'share of those frames more than 50 cents off' },
  { key: 'vuvErrorPct', label: 'V/UV %', better: 'lower', tolerance: 2, digits: 1, note: 'share of frames whose voicing differs from the input (from the reference where there is one)' },
  {
    key: 'envelopeLsdDb',
    label: 'env LSD dB',
    better: 'lower',
    tolerance: 0.3,
    digits: 2,
    note: 'cepstral-envelope distance input vs output, 0–5 kHz: how far the formants moved (methods that move formants score high by design)',
  },
  {
    key: 'hnrDeltaDb',
    label: 'ΔHNR dB',
    better: 'higher',
    tolerance: 1,
    digits: 2,
    note: 'harmonics-to-noise ratio of the output minus that of the input: negative = rougher / noisier',
  },
  { key: 'roundTripLsdDb', label: 'RT LSD dB', better: 'lower', tolerance: 0.3, digits: 2, note: 'shift by +s then −s: log-spectral distance to the input, 0–8 kHz' },
  {
    key: 'roundTripSiSdrDb',
    label: 'RT SI-SDR dB',
    better: 'higher',
    tolerance: 1,
    digits: 1,
    note: 'same round trip, scale-invariant SDR (phase-sensitive: low for phase-vocoder and resynthesis methods)',
  },
  {
    key: 'utmos',
    label: 'UTMOS',
    better: 'higher',
    tolerance: 0.1,
    digits: 2,
    note: 'UTMOS22 predicted MOS of the output, 1–5 (bench/utmos; `--mos` runs only). Trained on English speech: read it relative to the input, not as an absolute rating, on singing',
  },
  {
    key: 'utmosDelta',
    label: 'ΔUTMOS',
    better: 'higher',
    tolerance: 0.1,
    digits: 2,
    note: 'UTMOS of the output minus that of the input (`--mos` runs only). Compare methods only where the input scores well above 1.5: near the bottom of the scale none can lose anything',
  },
  {
    key: 'msPerSecond',
    label: 'ms/s',
    better: 'lower',
    tolerance: 0.25,
    relative: true,
    digits: 0,
    note: 'processing time per second of audio, one forward shift, measured while all workers run (slower than one idle core)',
  },
];

/** The metrics a run with these settings measured. */
export function activeMetrics(s: Pick<Settings, 'roundTrip' | 'mos'>): MetricSpec[] {
  return METRICS.filter((m) => (s.roundTrip || !m.key.startsWith('roundTrip')) && (s.mos || !m.key.startsWith('utmos')));
}

export function metricValue(r: Measurement, key: string): number {
  if (key === 'lengthOkPct') return r.lengthOk ? 100 : 0;
  return key in r ? (r[key as keyof Measurement] as number) : (r.extra[key] ?? NaN);
}

function median(values: number[]): number {
  const v = values.filter((x) => Number.isFinite(x)).sort((a, b) => a - b);
  if (!v.length) return NaN;
  const h = v.length >> 1;
  return v.length % 2 ? v[h] : (v[h - 1] + v[h]) / 2;
}

/** corpus → method → metric → median over every clip and shift. */
export type Table = Record<string, Record<string, Record<string, number>>>;

/** Medians grouped by corpus and by `key(row)` (method, or method + shift). */
export function aggregate(rows: Measurement[], key: (r: Measurement) => string): Table {
  const groups = new Map<string, Map<string, Measurement[]>>();
  for (const r of rows) {
    const byKey = groups.get(r.corpus) ?? new Map<string, Measurement[]>();
    groups.set(r.corpus, byKey);
    const k = key(r);
    byKey.set(k, [...(byKey.get(k) ?? []), r]);
  }
  const out: Table = {};
  for (const [corpus, byKey] of groups) {
    out[corpus] = {};
    for (const [k, g] of byKey) {
      out[corpus][k] = Object.fromEntries(
        METRICS.map((m) => {
          const v = g.map((r) => metricValue(r, m.key));
          return [m.key, m.mean ? v.reduce((a, b) => a + b, 0) / v.length : median(v)];
        }),
      );
    }
  }
  return out;
}

export interface Settings {
  corpora: string[];
  methods: string[];
  shifts: number[];
  limit: number | null;
  roundTrip: boolean;
  /** UTMOS scored (`--mos`). */
  mos: boolean;
  clips: Record<string, number>;
}

export interface Baseline {
  settings: Settings;
  table: Table;
}

export function saveBaseline(path: string, settings: Settings, table: Table): void {
  const rounded: Table = JSON.parse(JSON.stringify(table, (_, v) => (typeof v === 'number' ? Number(v.toPrecision(4)) : v)));
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, JSON.stringify({ settings, table: rounded } satisfies Baseline, null, 1) + '\n');
}

export function loadBaseline(path: string): Baseline {
  if (!existsSync(path)) throw new Error(`no baseline at ${path}`);
  return JSON.parse(readFileSync(path, 'utf8')) as Baseline;
}

/** Signed worsening beyond tolerance (> 0 = regression). */
function regression(m: MetricSpec, now: number, base: number): number {
  if (!Number.isFinite(now) || !Number.isFinite(base)) return 0;
  const worse = m.better === 'lower' ? now - base : base - now;
  const allowed = m.relative ? m.tolerance * Math.abs(base) : m.tolerance;
  return worse - allowed;
}

export interface Regression {
  corpus: string;
  method: string;
  metric: string;
  now: number;
  base: number;
}

export function findRegressions(table: Table, base: Table): Regression[] {
  const out: Regression[] = [];
  for (const [corpus, methods] of Object.entries(table)) {
    for (const [method, values] of Object.entries(methods)) {
      const b = base[corpus]?.[method];
      if (!b) continue;
      for (const m of METRICS) {
        if (regression(m, values[m.key], b[m.key]) > 0) out.push({ corpus, method, metric: m.label, now: values[m.key], base: b[m.key] });
      }
    }
  }
  return out;
}

function fmt(v: number, digits: number): string {
  return Number.isFinite(v) ? v.toFixed(digits) : '–';
}

function cell(m: MetricSpec, now: number, base?: number): string {
  if (base === undefined) return fmt(now, m.digits);
  if (!Number.isFinite(base) || !Number.isFinite(now)) return `${fmt(now, m.digits)} (n/a)`;
  const d = now - base;
  const flag = regression(m, now, base) > 0 ? ' ⚠' : '';
  return `${fmt(now, m.digits)} (${d >= 0 ? '+' : ''}${d.toFixed(m.digits)}${flag})`;
}

function table(head: string[], rows: string[][]): string {
  return [`| ${head.join(' | ')} |`, `|${head.map((_, i) => (i === 0 ? '---' : '---:')).join('|')}|`, ...rows.map((r) => `| ${r.join(' | ')} |`)].join('\n');
}

/** Method table for one corpus; Δ columns against `base` when given. */
export function methodTable(byMethod: Record<string, Record<string, number>>, metrics: MetricSpec[], base?: Record<string, Record<string, number>>): string {
  const methods = Object.keys(byMethod).sort();
  return table(
    ['method', ...metrics.map((m) => m.label)],
    methods.map((method) => [method, ...metrics.map((m) => cell(m, byMethod[method][m.key], base ? (base[method]?.[m.key] ?? NaN) : undefined))]),
  );
}

export interface ReportInput {
  settings: Settings;
  corpusInfo: Record<string, string>;
  rows: Measurement[];
  errors: string[];
  wallSeconds: number;
  jobs: number;
  compare?: { name: string; baseline: Baseline };
}

export function renderReport(inp: ReportInput): string {
  const { settings: s } = inp;
  const metrics = activeMetrics(s);
  const byMethod = aggregate(inp.rows, (r) => r.method);
  const byShift = aggregate(inp.rows, (r) => `${r.method}\t${r.semitones}`);
  const base = inp.compare?.baseline.table;
  const lines: string[] = [];
  lines.push('# Kobushi pitch-shift benchmark', '');
  lines.push(
    `${inp.rows.length} measurements: ${s.methods.length} methods × shifts ${s.shifts.join(', ')} st × ` +
      `${Object.entries(s.clips).map(([c, n]) => `${n} ${c}`).join(', ')} clips. ` +
      `Round trips ${s.roundTrip ? 'on' : 'off'}, UTMOS ${s.mos ? 'on' : 'off'}. ${inp.jobs} workers, wall time ${(inp.wallSeconds / 60).toFixed(1)} min.`,
    '',
  );
  if (inp.compare) {
    const bs = inp.compare.baseline.settings;
    lines.push(`Compared with baseline \`${inp.compare.name}\`: cells read \`value (Δ vs baseline)\`, ⚠ = worse than the metric's tolerance.`);
    if (bs.shifts.join() !== s.shifts.join() || bs.roundTrip !== s.roundTrip || bs.limit !== s.limit)
      lines.push(`The baseline used shifts ${bs.shifts.join(', ')}, limit ${bs.limit ?? 'none'}, round trips ${bs.roundTrip ? 'on' : 'off'}: deltas mix settings.`);
    const reg = findRegressions(byMethod, base!);
    lines.push('', reg.length ? `**${reg.length} regressions:**` : '**No regressions.**');
    for (const r of reg) lines.push(`- ${r.corpus} / ${r.method}: ${r.metric} ${fmt(r.base, 2)} → ${fmt(r.now, 2)}`);
    lines.push('');
  }
  const corpora = s.corpora.filter((c) => byMethod[c]);
  lines.push('## Overview (medians over clips and shifts)', '');
  for (const key of ['f0MedianAbsCents', 'envelopeLsdDb', 'hnrDeltaDb', ...(s.mos ? ['utmosDelta'] : [])]) {
    const m = METRICS.find((x) => x.key === key)!;
    const methods = [...new Set(inp.rows.map((r) => r.method))].sort();
    lines.push(`**${m.label}** (${m.better} is better)`, '');
    lines.push(table(['method', ...corpora], methods.map((method) => [method, ...corpora.map((c) => fmt(byMethod[c][method]?.[key] ?? NaN, m.digits))])), '');
  }
  for (const c of corpora) {
    // The loss a method can show depends on the input's own score: near the bottom of the scale every method loses nothing.
    const inputMos = s.mos ? ` Input UTMOS ${fmt(median(inp.rows.filter((r) => r.corpus === c).map((r) => r.extra.utmos - r.extra.utmosDelta)), 2)}.` : '';
    lines.push(`## ${c}`, '', `${inp.corpusInfo[c] ?? c}. ${s.clips[c]} clips.${inputMos}`, '');
    lines.push(methodTable(byMethod[c], metrics, base?.[c]), '');
    lines.push('<details><summary>per shift</summary>', '');
    const rows: string[][] = [];
    for (const k of Object.keys(byShift[c]).sort((a, b) => {
      const [ma, sa] = a.split('\t');
      const [mb, sb] = b.split('\t');
      return ma.localeCompare(mb) || Number(sa) - Number(sb);
    })) {
      const [method, st] = k.split('\t');
      rows.push([method, st, ...metrics.map((m) => fmt(byShift[c][k][m.key], m.digits))]);
    }
    lines.push(table(['method', 'st', ...metrics.map((m) => m.label)], rows), '', '</details>', '');
  }
  lines.push('## Columns', '');
  for (const m of metrics) lines.push(`- **${m.label}** (${m.better} is better; regression tolerance ${m.relative ? `${m.tolerance * 100} %` : m.tolerance}): ${m.note}.`);
  lines.push('', 'Every cell is a median over all clips and shifts of the corpus (per-shift tables: over clips).');
  if (inp.errors.length) lines.push('', `## Errors (${inp.errors.length})`, '', ...inp.errors.map((e) => `- ${e}`));
  return lines.join('\n') + '\n';
}

export function toCsv(rows: Measurement[]): string {
  const extraKeys = [...new Set(rows.flatMap((r) => Object.keys(r.extra)))].sort();
  const keys = (Object.keys(rows[0] ?? {}) as (keyof Measurement)[]).filter((k) => k !== 'extra');
  const esc = (v: unknown) => {
    const s = String(v);
    return /[",\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s;
  };
  return (
    [[...keys, ...extraKeys].join(','), ...rows.map((r) => [...keys.map((k) => esc(r[k])), ...extraKeys.map((k) => esc(r.extra[k] ?? ''))].join(','))].join('\n') + '\n'
  );
}
