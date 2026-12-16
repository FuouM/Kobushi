/**
 * bench/retune.ts — "pitch the flat take back" benchmark on a real voice.
 *
 * A fixture folder holds the same performance twice, time-aligned: `flat-c4.wav`
 * (sung on one pitch) and `sung.wav` (sung to the melody), plus the baked
 * melody `melody.json` (scripts/bake-midi.ts). Every shifter gets the same task
 * through the same code path; nothing here is method-specific.
 *
 * Modes:
 *   native   — one `pitchShift(flat, sr, curve, { method })` call with a
 *              per-sample semitone curve. Targets: `midi` (the notes, a step
 *              curve) and `sung` (the sung take's measured f0: glides, vibrato).
 *   segments — control: the flat take is cut at the note starts, each note is
 *              shifted by one constant amount (with 100 ms of context on each
 *              side) and the pieces are joined with 20 ms raised-cosine
 *              cross-fades. Target `midi` only (a continuous target has no
 *              constant pieces).
 * The curve is measured with the library's default tracker (`trackF0`), the
 * one the shifters use, so curve and shifter agree on the flat take's f0.
 * Scores: f0 against the target, voicing / envelope / log-spectral distance
 * against the sung take, ms per second of audio (output f0 measured with the
 * benchmark's YIN, metrics.ts).
 *
 *   node --experimental-strip-types --no-warnings bench/retune.ts \
 *     [--fixture test/fixtures/teto-apple] [--shifters psola,wsola,...] [--out <dir for WAVs>]
 */

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { decodeWav, encodeWav, toMono, f0PerSample, pitchShift, trackF0, PITCH_SHIFT_METHODS, type PitchShiftOptions } from '../src/index.ts';
import { f0Track, referenceToTrack, f0Scores, envelopeDistance, logSpectralDistance } from './metrics.ts';
import { melodyF0, retuneCurve, type Melody } from './melody.ts';

/** The shifters under comparison: every method at its defaults, plus textbook LP-PSOLA (marks on the residual). */
export const RETUNE_SHIFTERS: { id: string; opts: PitchShiftOptions }[] = [
  ...PITCH_SHIFT_METHODS.map((method) => ({ id: method, opts: { method } })),
  { id: 'lpc-residual-marks', opts: { method: 'lpc', lpc: { marks: 'residual' } } },
];

export type RetuneTarget = 'midi' | 'sung';
export type RetuneMode = 'native' | 'segments';

export interface RetuneFixture {
  sampleRate: number;
  flat: Float32Array;
  sung: Float32Array;
  melody: Melody;
}

export interface RetuneScores {
  /** Median |cents| of the output f0 against the target pitch (frames voiced in both). */
  targetCents: number;
  /** % of those frames more than 50 cents off. */
  targetGpePct: number;
  /** % of frames whose voicing differs from the sung take. */
  vuvVsSungPct: number;
  /** Cepstral-envelope distance to the sung take, dB. */
  envelopeLsdDb: number;
  /** Log-spectral distance to the sung take, dB. */
  lsdDb: number;
}

export function loadRetuneFixture(dir: string): RetuneFixture {
  const wav = (name: string) => decodeWav(readFileSync(join(dir, name)));
  const flat = wav('flat-c4.wav');
  const sung = wav('sung.wav');
  if (flat.sampleRate !== sung.sampleRate) throw new Error('flat and sung takes differ in sample rate');
  return {
    sampleRate: flat.sampleRate,
    flat: toMono(flat.channels),
    sung: toMono(sung.channels),
    melody: JSON.parse(readFileSync(join(dir, 'melody.json'), 'utf8')) as Melody,
  };
}

/** Target f0 per sample (0 = no target) for the flat take's length. */
export function targetF0(fx: RetuneFixture, target: RetuneTarget): Float32Array {
  return target === 'midi'
    ? melodyF0(fx.melody, fx.sampleRate, fx.flat.length)
    : f0PerSample(f0Track(fx.sung, fx.sampleRate), fx.flat.length);
}

export function scoreRetune(fx: RetuneFixture, target: Float32Array, y: Float32Array): RetuneScores {
  const sr = fx.sampleRate;
  const out = f0Track(y, sr);
  const toTarget = f0Scores(referenceToTrack(target, out), out, 1);
  return {
    targetCents: toTarget.medianAbsCents,
    targetGpePct: toTarget.grossPitchErrorPct,
    vuvVsSungPct: f0Scores(f0Track(fx.sung, sr), out, 1).vuvErrorPct,
    envelopeLsdDb: envelopeDistance(fx.sung, y, sr),
    lsdDb: logSpectralDistance(fx.sung, y, sr),
  };
}

/** Native mode: the whole take in one call with a per-sample curve. */
export function retuneNative(fx: RetuneFixture, target: Float32Array, opts: PitchShiftOptions): Float32Array {
  const curve = retuneCurve(trackF0(fx.flat, fx.sampleRate), target);
  return pitchShift(fx.flat, fx.sampleRate, curve, opts);
}

const SEGMENT_CONTEXT_S = 0.1;
const SEGMENT_FADE_S = 0.02;

/** Segment mode: one constant shift per note (median of the native curve over the note), cross-faded joins. */
export function retuneSegments(fx: RetuneFixture, opts: PitchShiftOptions): Float32Array {
  const { flat, sampleRate: sr, melody } = fx;
  const L = flat.length;
  const curve = retuneCurve(trackF0(flat, sr), targetF0(fx, 'midi'));
  const bounds = [0];
  for (const n of melody.notes.slice(1)) {
    const b = Math.round((n.start + melody.offset) * sr);
    if (b > bounds[bounds.length - 1] && b < L) bounds.push(b);
  }
  bounds.push(L);
  const ctx = Math.round(SEGMENT_CONTEXT_S * sr);
  const fade = Math.round(SEGMENT_FADE_S * sr);
  const y = new Float32Array(L);
  // Weight of segment i at sample n: raised-cosine ramps of length `fade`
  // centred on its boundaries; neighbouring weights sum to 1.
  const ramp = (n: number, b: number) => {
    const t = (n - (b - fade / 2)) / fade;
    return t <= 0 ? 0 : t >= 1 ? 1 : 0.5 - 0.5 * Math.cos(Math.PI * t);
  };
  for (let i = 0; i + 1 < bounds.length; i++) {
    const [a, b] = [bounds[i], bounds[i + 1]];
    const shifts = Array.from(curve.subarray(a, b)).sort((p, q) => p - q);
    const st = shifts[shifts.length >> 1];
    const c0 = Math.max(0, a - ctx);
    const c1 = Math.min(L, b + ctx);
    const piece = pitchShift(flat.subarray(c0, c1), sr, st, opts);
    const lo = Math.max(0, a - fade);
    const hi = Math.min(L, b + fade);
    for (let n = lo; n < hi; n++) {
      const wIn = i === 0 ? 1 : ramp(n, a);
      const wOut = i + 2 === bounds.length ? 1 : 1 - ramp(n, b);
      y[n] += wIn * wOut * piece[n - c0];
    }
  }
  return y;
}

function arg(argv: string[], name: string): string | undefined {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 ? argv[i + 1] : undefined;
}

function main(): void {
  const argv = process.argv.slice(2);
  const dir = arg(argv, 'fixture') ?? fileURLToPath(new URL('../test/fixtures/teto-apple/', import.meta.url));
  const outDir = arg(argv, 'out');
  const wanted = arg(argv, 'shifters')?.split(',');
  const shifters = RETUNE_SHIFTERS.filter((s) => !wanted || wanted.includes(s.id));
  const fx = loadRetuneFixture(dir);
  const secs = fx.flat.length / fx.sampleRate;
  if (outDir) mkdirSync(outDir, { recursive: true });

  const head = ['shifter', 'mode', 'target', 'cents', 'GPE %', 'V/UV vs sung %', 'env LSD dB', 'LSD dB', 'ms/s'];
  const lines = [`| ${head.join(' | ')} |`, `|${head.map(() => '---').join('|')}|`];
  const row = (id: string, mode: string, target: string, s: RetuneScores, msPerSec: string) =>
    lines.push(
      `| ${id} | ${mode} | ${target} | ${s.targetCents.toFixed(1)} | ${s.targetGpePct.toFixed(1)} | ${s.vuvVsSungPct.toFixed(1)} | ` +
        `${s.envelopeLsdDb.toFixed(2)} | ${s.lsdDb.toFixed(2)} | ${msPerSec} |`,
    );
  const runs: { mode: RetuneMode; target: RetuneTarget }[] = [
    { mode: 'native', target: 'midi' },
    { mode: 'native', target: 'sung' },
    { mode: 'segments', target: 'midi' },
  ];
  for (const { mode, target } of runs) {
    const t = targetF0(fx, target);
    row('flat (unshifted)', '-', target, scoreRetune(fx, t, fx.flat), '-');
    for (const sh of shifters) {
      const t0 = performance.now();
      const y = mode === 'native' ? retuneNative(fx, t, sh.opts) : retuneSegments(fx, sh.opts);
      const ms = performance.now() - t0;
      row(sh.id, mode, target, scoreRetune(fx, t, y), (ms / secs).toFixed(0));
      if (outDir) writeFileSync(join(outDir, `${mode}_${target}_${sh.id}.wav`), encodeWav(y, fx.sampleRate, 'pcm16'));
    }
  }
  console.log(lines.join('\n'));
  if (outDir) console.log(`\nwrote retuned WAVs to ${outDir}`);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
