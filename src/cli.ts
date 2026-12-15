#!/usr/bin/env node
/**
 * cli.ts — command line pitch shifter.
 *
 *   kobushi in.wav out.wav <semitones> [method]
 *
 * method: psola (default) | wsola | pv | pv-formant | lpc | pghi | signalsmith | hnm | world
 * Multichannel input is mixed to mono. Output is 16-bit PCM WAV.
 */

import { readFileSync, writeFileSync } from 'node:fs';
import { pitchShift, decodeWav, encodeWav, toMono, PITCH_SHIFT_METHODS, type PitchShiftMethod } from './index.ts';

function main(): void {
  const [inPath, outPath, stStr, methodStr] = process.argv.slice(2);
  const semitones = Number(stStr);
  const method = (methodStr ?? 'psola') as PitchShiftMethod;
  if (!inPath || !outPath || !Number.isFinite(semitones) || !PITCH_SHIFT_METHODS.includes(method)) {
    console.error(`usage: kobushi in.wav out.wav <semitones> [${PITCH_SHIFT_METHODS.join('|')}]`);
    process.exitCode = 2;
    return;
  }
  const wav = decodeWav(readFileSync(inPath));
  const mono = toMono(wav.channels);
  const t0 = performance.now();
  const out = pitchShift(mono, wav.sampleRate, semitones, { method });
  const ms = performance.now() - t0;
  let peak = 0;
  for (let i = 0; i < out.length; i++) peak = Math.max(peak, Math.abs(out[i]));
  if (peak > 0.999) {
    const g = 0.999 / peak;
    for (let i = 0; i < out.length; i++) out[i] *= g;
    console.error(`note: output peak ${peak.toFixed(3)} normalised to 0.999`);
  }
  writeFileSync(outPath, encodeWav(out, wav.sampleRate, 'pcm16'));
  const secs = mono.length / wav.sampleRate;
  console.log(
    `${method} ${semitones >= 0 ? '+' : ''}${semitones} st: ${secs.toFixed(2)} s of audio in ${ms.toFixed(0)} ms ` +
      `(${(ms / secs).toFixed(0)} ms per second) → ${outPath}`,
  );
}

try {
  main();
} catch (err: unknown) {
  console.error(err instanceof Error ? err.message : String(err));
  process.exitCode = 1;
}
