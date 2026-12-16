/**
 * speed.ts — wall-clock cost of every pitch shifter and f0 tracker, in ms per
 * second of audio, on the real-voice fixture (test/fixtures/teto-apple), +4 st.
 *
 *   npm run bench:speed              # WebAssembly kernels when available
 *   npm run bench:speed -- --js      # plain JavaScript path
 *   npm run bench:speed -- psola,yin # only these
 *
 * Each figure is the best of three runs after one warm-up run.
 */

import { readFileSync } from 'node:fs';
import {
  decodeWav,
  toMono,
  pitchShift,
  trackF0,
  setAcceleration,
  getAcceleration,
  PITCH_SHIFT_METHODS,
  F0_METHODS,
  type F0Method,
  type PitchShiftMethod,
} from '../src/index.ts';

const args = process.argv.slice(2);
if (args.includes('--js')) setAcceleration('js');
const only = args.find((a) => !a.startsWith('--'))?.split(',');

const wav = decodeWav(readFileSync(new URL('../test/fixtures/teto-apple/flat-c4.wav', import.meta.url)));
const x = toMono(wav.channels);
const sr = wav.sampleRate;
const seconds = x.length / sr;

function best(f: () => void): number {
  f();
  let t = Infinity;
  for (let r = 0; r < 3; r++) {
    const t0 = performance.now();
    f();
    t = Math.min(t, performance.now() - t0);
  }
  return t / seconds;
}

console.log(`backend: ${getAcceleration()}, ${seconds.toFixed(1)} s of audio at ${sr} Hz`);
for (const m of PITCH_SHIFT_METHODS) {
  if (only && !only.includes(m)) continue;
  console.log(`${m.padEnd(12)} ${best(() => pitchShift(x, sr, 4, { method: m as PitchShiftMethod })).toFixed(0).padStart(5)} ms/s`);
}
for (const m of F0_METHODS) {
  if (only && !only.includes(m)) continue;
  console.log(`f0 ${m.padEnd(9)} ${best(() => trackF0(x, sr, m as F0Method)).toFixed(0).padStart(5)} ms/s`);
}
