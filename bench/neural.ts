/**
 * bench/neural.ts — one WAV through a neural shifter with onnxruntime-node, so
 * that `bench/run.ts --external` can score it next to the built-in methods:
 *
 *   node --experimental-strip-types --no-warnings bench/neural.ts <nsf-hifigan|sifigan> model.onnx in.wav out.wav <semitones>
 *
 *   [{"id": "pc-nsf-hifigan", "license": "CC BY-NC-SA 4.0 (weights)", "preservesFormants": true,
 *     "command": ["node", "--experimental-strip-types", "--no-warnings", "bench/neural.ts",
 *                 "nsf-hifigan", "model.onnx", "{in}", "{out}", "{st}"]}]
 *
 * The model is loaded for every clip and shift, so the suite's ms/s says
 * nothing about its speed; this script prints the time of the shift alone.
 */

import { readFileSync, writeFileSync } from 'node:fs';
import * as ort from 'onnxruntime-node';
import { decodeWav, encodeWav, nsfHifiganShift, ortRunner, semitonesToRatio, sifiGanShift, toMono, type ModelRunner } from '../src/index.ts';

const SHIFTERS: Record<string, (x: Float32Array, sampleRate: number, ratio: number, run: ModelRunner) => Promise<Float32Array>> = {
  'nsf-hifigan': nsfHifiganShift,
  sifigan: sifiGanShift,
};

const [name, model, inPath, outPath, st] = process.argv.slice(2);
const shift = SHIFTERS[name];
if (!shift || !model || !inPath || !outPath || !Number.isFinite(Number(st ?? NaN))) {
  console.error(`usage: bench/neural.ts <${Object.keys(SHIFTERS).join('|')}> model.onnx in.wav out.wav <semitones>`);
  process.exit(2);
}
const { channels, sampleRate } = decodeWav(readFileSync(inPath));
const x = toMono(channels);
const run = ortRunner(ort, await ort.InferenceSession.create(model));
const t0 = performance.now();
const y = await shift(x, sampleRate, semitonesToRatio(Number(st)), run);
const ms = performance.now() - t0;
writeFileSync(outPath, encodeWav([y], sampleRate, 'float32'));
console.log(`${name} ${st} st: ${((ms * sampleRate) / x.length).toFixed(0)} ms per second of audio → ${outPath}`);
