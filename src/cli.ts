#!/usr/bin/env node
/**
 * cli.ts — command line pitch shifter.
 *
 *   kobushi in.wav out.wav <semitones> [method] [time ratio]
 *
 * method: psola (default) | wsola | pv | pv-formant | lpc | pghi | signalsmith | hnm | world | whisp | mix | drums
 * mix and drums keep the channels and take a time ratio (2 = twice as long);
 * the others mix multichannel input to mono. Output is 16-bit PCM WAV.
 */

import { readFileSync, writeFileSync } from 'node:fs';
import { pitchShift, timePitch, decodeWav, encodeWav, toMono, MATERIAL_METHODS, PITCH_SHIFT_METHODS } from './index.ts';

function main(): void {
  const [inPath, outPath, stStr, methodStr = 'psola', timeStr] = process.argv.slice(2);
  const semitones = Number(stStr);
  const method = PITCH_SHIFT_METHODS.find((m) => m === methodStr);
  const material = MATERIAL_METHODS.find((m) => m === methodStr);
  const timeRatio = timeStr === undefined ? 1 : Number(timeStr);
  if (!inPath || !outPath || !Number.isFinite(semitones) || !method || !(timeRatio > 0) || (timeStr !== undefined && !material)) {
    console.error(`usage: kobushi in.wav out.wav <semitones> [${PITCH_SHIFT_METHODS.join('|')}]\n       kobushi in.wav out.wav <semitones> ${MATERIAL_METHODS.join('|')} [time ratio]`);
    process.exitCode = 2;
    return;
  }
  const wav = decodeWav(readFileSync(inPath));
  const t0 = performance.now();
  const out = material
    ? timePitch(wav.channels, wav.sampleRate, { method: material, semitones, timeRatio })
    : [pitchShift(toMono(wav.channels), wav.sampleRate, semitones, { method })];
  const ms = performance.now() - t0;
  let peak = 0;
  for (const x of out) for (let i = 0; i < x.length; i++) peak = Math.max(peak, Math.abs(x[i]));
  if (peak > 0.999) {
    const g = 0.999 / peak;
    for (const x of out) for (let i = 0; i < x.length; i++) x[i] *= g;
    console.error(`note: output peak ${peak.toFixed(3)} normalised to 0.999`);
  }
  writeFileSync(outPath, encodeWav(out, wav.sampleRate, 'pcm16'));
  const secs = wav.channels[0].length / wav.sampleRate;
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
