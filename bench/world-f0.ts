/**
 * bench/world-f0.ts — WORLD with Harvest vs SwiftF0 as its f0 source.
 *
 *   npm run bench:world-f0
 *
 * On the synthetic vowels (known f0) and the real-voice fixtures
 * (test/fixtures/teto-apple): each tracker's cost, its accuracy against the
 * known f0 (synthetic) or its agreement with Harvest (real takes), and the
 * scores of WORLD shifts driven by each (same metrics as bench/run.ts).
 */

import { readFileSync } from 'node:fs';
import { syntheticClips } from './dataset.ts';
import { measure } from './scoring.ts';
import type { Clip, PitchShifter } from './types.ts';
import { decodeWav, toMono, pitchShift, harvest, swiftF0, f0TrackToWorld } from '../src/index.ts';

const FRAME_MS = 5;
const SHIFTS = [-5, 4, 12];

function fixture(name: string): Clip {
  const wav = decodeWav(readFileSync(new URL(`../test/fixtures/teto-apple/${name}.wav`, import.meta.url)));
  return { id: `teto-${name}`, signal: toMono(wav.channels), sampleRate: wav.sampleRate };
}

const clips: Clip[] = [...syntheticClips(), fixture('flat-c4'), fixture('sung')];

function timed<T>(f: () => T): [T, number] {
  f();
  let best = Infinity;
  let r = f();
  for (let i = 0; i < 2; i++) {
    const t0 = performance.now();
    r = f();
    best = Math.min(best, performance.now() - t0);
  }
  return [r, best];
}

/** Both trackers on WORLD's frame grid (f0 = 0 when unvoiced). */
function tracks(c: Clip): { harvest: Float64Array; swift: Float64Array; msHarvest: number; msSwift: number } {
  const L = c.signal.length;
  const sr = c.sampleRate;
  const [h, msHarvest] = timed(() => f0TrackToWorld(harvest(c.signal, sr, { framePeriod: FRAME_MS }), L, sr, FRAME_MS));
  const [s, msSwift] = timed(() => f0TrackToWorld(swiftF0(c.signal, sr), L, sr, FRAME_MS));
  return { harvest: h, swift: s, msHarvest, msSwift };
}

function truthOnGrid(c: Clip, n: number): Float64Array {
  const out = new Float64Array(n);
  const ref = c.referenceF0!;
  for (let i = 0; i < n; i++) out[i] = ref[Math.min(ref.length - 1, Math.round((i * FRAME_MS * c.sampleRate) / 1000))];
  return out;
}

/** est vs ref, frames voiced in both: median |cents|, % > 50 cents, % > 600 cents (octave-scale), % voicing disagreement. */
function compare(est: Float64Array, ref: Float64Array): string {
  const cents: number[] = [];
  let vuv = 0;
  let gross = 0;
  let octave = 0;
  for (let i = 0; i < ref.length; i++) {
    if (est[i] > 0 !== ref[i] > 0) vuv++;
    if (est[i] > 0 && ref[i] > 0) {
      const c = Math.abs(1200 * Math.log2(est[i] / ref[i]));
      cents.push(c);
      if (c > 50) gross++;
      if (c > 600) octave++;
    }
  }
  cents.sort((a, b) => a - b);
  const m = cents.length;
  const pct = (v: number, of: number) => (of ? ((100 * v) / of).toFixed(1) : '—').padStart(6);
  return `${(m ? cents[m >> 1].toFixed(1) : '—').padStart(8)} ${pct(gross, m)} ${pct(octave, m)} ${pct(vuv, ref.length)}`;
}

console.log('f0 on the WORLD grid (5 ms). Synthetic clips: vs the known f0. Real takes: SwiftF0 vs Harvest.');
console.log('clip                   tracker   ms/s  medCents  >50c%  >600c%  vuvDiff%');
for (const c of clips) {
  const t = tracks(c);
  const sec = c.signal.length / c.sampleRate;
  const row = (name: string, ms: number, cmp: string) =>
    console.log(`${c.id.padEnd(22)} ${name.padEnd(8)} ${(ms / sec).toFixed(0).padStart(5)} ${cmp}`);
  if (c.referenceF0) {
    const truth = truthOnGrid(c, t.harvest.length);
    row('harvest', t.msHarvest, compare(t.harvest, truth));
    row('swiftf0', t.msSwift, compare(t.swift, truth));
  } else {
    row('harvest', t.msHarvest, '   (reference)');
    row('swiftf0', t.msSwift, compare(t.swift, t.harvest));
  }
}

const shifters: PitchShifter[] = (['harvest', 'swiftf0'] as const).map((f0Method) => ({
  id: `world+${f0Method}`,
  label: `WORLD, f0 from ${f0Method}`,
  license: 'BSD-3 (WORLD) / MIT',
  preservesFormants: true,
  shift: (x: Float32Array, sr: number, st: number) => pitchShift(x, sr, st, { method: 'world', world: { f0Method } }),
}));

console.log('\nWORLD shifts (metrics as in bench/run.ts; output f0 measured with YIN).');
console.log('clip                   st  f0 source      medCents  gross%   vuv%  envLSD  rtLSD   ms/s');
for (const c of clips) {
  for (const st of SHIFTS) {
    for (const sh of shifters) {
      const m = await measure(sh, c, st);
      console.log(
        `${c.id.padEnd(22)} ${String(st).padStart(3)}  ${sh.id.padEnd(14)} ${m.f0MedianAbsCents.toFixed(1).padStart(8)} ${m.grossPitchErrorPct.toFixed(1).padStart(6)} ${m.vuvErrorPct.toFixed(1).padStart(6)} ${m.envelopeLsdDb.toFixed(2).padStart(7)} ${m.roundTripLsdDb.toFixed(2).padStart(6)} ${m.msPerSecond.toFixed(0).padStart(6)}`,
      );
    }
  }
}
