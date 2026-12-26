/**
 * make-repair-pairs.ts — training pairs for src/repair.ts from clean voice
 * recordings (dry, one voice):
 *
 *   node --experimental-strip-types --no-warnings scripts/make-repair-pairs.ts <wav folder> <out folder>
 *        [--per-file 4] [--seconds 4] [--max-semitones 12] [--methods world,psola,whisp,hnm] [--seed 1]
 *
 * Every pair is a random excerpt of a recording and the same excerpt shifted
 * away and back by a random interval and method (`roundTrip`). Written as
 * spectrograms, computed by the code that will compute them at run time:
 *
 *   <n>.f32       float32, frames × (2 · bands + 1): clean mel, degraded mel, f0 (Hz, no gaps)
 *   pairs.jsonl   {"file", "source", "start", "method", "semitones", "frames"} per pair
 *
 * Keep the recordings in one folder per voice: train-repair.py holds out whole
 * voices, and takes the first folder of `source` for the voice.
 *
 * The same arguments give the same pairs.
 */

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { decodeWav, FORMANT_SHIFT_METHODS, logMel, NSF_HIFIGAN_MEL, resampleRate, roundTrip, toMono, trackF0, type PitchShiftMethod } from '../src/index.ts';
import { continuousF0 } from '../src/vocode.ts';

const { values, positionals } = parseArgs({
  allowPositionals: true,
  options: {
    'per-file': { type: 'string', default: '4' },
    seconds: { type: 'string', default: '4' },
    'max-semitones': { type: 'string', default: '12' },
    methods: { type: 'string', default: 'world,psola,whisp,hnm' },
    seed: { type: 'string', default: '1' },
  },
});
const [from, to] = positionals;
const number = (name: 'per-file' | 'seconds' | 'max-semitones' | 'seed'): number => {
  const v = Number(values[name]);
  if (!(v > 0)) throw new Error(`--${name} must be a positive number, got ${values[name]}`);
  return v;
};
if (!from || !to) {
  console.error('usage: make-repair-pairs.ts <wav folder> <out folder> [--per-file 4] [--seconds 4] [--max-semitones 12] [--methods world,psola,whisp,hnm] [--seed 1]');
  process.exit(2);
}
const methods = values.methods.split(',') as PitchShiftMethod[];
// wsola and pv move the formants on the way and back again: their round trip hides what a single shift does.
for (const m of methods) if (!FORMANT_SHIFT_METHODS.includes(m)) throw new Error(`--methods takes ${FORMANT_SHIFT_METHODS.join(', ')}; got ${m}`);
const [perFile, seconds, maxSemitones] = [number('per-file'), number('seconds'), number('max-semitones')];

/** mulberry32 */
let state = number('seed') | 0;
const random = (): number => {
  state = (state + 0x6d2b79f5) | 0;
  let t = Math.imul(state ^ (state >>> 15), 1 | state);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

const { sampleRate, hop, bands } = NSF_HIFIGAN_MEL;
const files = readdirSync(from, { recursive: true, encoding: 'utf8' })
  .filter((f) => f.toLowerCase().endsWith('.wav'))
  .sort();
if (files.length === 0) throw new Error(`no .wav files in ${resolve(from)}`);
mkdirSync(to, { recursive: true });

const lines: string[] = [];
for (const [n, file] of files.entries()) {
  const wav = decodeWav(readFileSync(join(from, file)));
  const x = resampleRate(toMono(wav.channels), wav.sampleRate, sampleRate);
  const length = Math.min(x.length, Math.round(seconds * sampleRate));
  let made = 0;
  for (let i = 0; i < perFile; i++) {
    const start = Math.floor(random() * (x.length - length + 1));
    const semitones = Math.round((2 * random() - 1) * maxSemitones * 100) / 100;
    const method = methods[Math.floor(random() * methods.length)];
    const clean = x.slice(start, start + length);
    const track = trackF0(clean, sampleRate);
    if (!track.voiced.some(Boolean)) continue; // nothing sung here
    const a = logMel(clean, NSF_HIFIGAN_MEL);
    const b = logMel(roundTrip(clean, sampleRate, semitones, { method, f0Track: track }), NSF_HIFIGAN_MEL);
    const f0 = continuousF0(track, a.frames, hop / sampleRate);
    const width = 2 * bands + 1;
    const out = new Float32Array(a.frames * width);
    for (let t = 0; t < a.frames; t++) {
      out.set(a.data.subarray(t * bands, (t + 1) * bands), t * width);
      out.set(b.data.subarray(t * bands, (t + 1) * bands), t * width + bands);
      out[t * width + 2 * bands] = f0[t];
    }
    const name = `${String(lines.length).padStart(6, '0')}.f32`;
    writeFileSync(join(to, name), out);
    lines.push(JSON.stringify({ file: name, source: file.replaceAll('\\', '/'), start: start / sampleRate, method, semitones, frames: a.frames }));
    made++;
  }
  console.log(`${n + 1}/${files.length} ${file}: ${made} pairs`);
}
writeFileSync(join(to, 'pairs.jsonl'), lines.map((l) => `${l}\n`).join(''));
console.log(`${lines.length} pairs in ${to}`);
