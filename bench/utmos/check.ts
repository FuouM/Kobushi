/**
 * check.ts — TypeScript UTMOS vs the PyTorch reference scores.
 *
 *   <python> bench/utmos/reference.py --out .scratch/utmos/ref a.wav b.wav …
 *   node --experimental-strip-types bench/utmos/check.ts [--ref .scratch/utmos/ref]
 *        [--model .scratch/models/utmos22] [--taps] [--ref-wave]
 *
 * Prints, per reference file, both scores, |Δ| and the compute time per
 * second of audio (single thread, after one warm-up call), then the max |Δ|.
 *   --taps      also compare the saved activations (feature encoder output,
 *               wav2vec2 output, per-frame scores): max |Δ| and max |ref|
 *   --ref-wave  score the reference's own 16 kHz resampling (torchaudio)
 *               instead of resampling with the library, isolating the model
 * Exits non-zero when any |Δ| exceeds 0.01 MOS.
 */

import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { decodeWav, toMono } from '../../src/index.ts';
import { DEFAULT_MODEL_DIR, utmosInput } from './index.ts';
import { UtmosModel, type Tap } from './model.ts';
import { readWeights } from './weights.ts';

const args = process.argv.slice(2);
const opt = (name: string, def: string): string => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : def;
};
const refDir = opt('--ref', '.scratch/utmos/ref');
const modelDir = opt('--model', DEFAULT_MODEL_DIR);
const taps = args.includes('--taps');
const refWave = args.includes('--ref-wave');
const TOLERANCE = 0.01;

interface RefFile {
  wav: string;
  sampleRate: number;
  seconds: number;
  score: number;
  activations: Record<string, number[]>;
}

const ref: { files: RefFile[] } = JSON.parse(readFileSync(join(refDir, 'reference.json'), 'utf8'));
const stem = (p: string): string => p.replace(/^.*[\\/]/, '').replace(/\.wav$/i, '');
const loadF32 = (file: RefFile, name: string): Float32Array => {
  const b = readFileSync(join(refDir, `${stem(file.wav)}.${name}.f32`));
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
};

let t0 = performance.now();
const model = new UtmosModel(readWeights(modelDir));
console.log(`model loaded in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
model.score(new Float32Array(16000).map((_, i) => 0.1 * Math.sin(i * 0.05)));

let worst = 0;
let computeS = 0;
let audioS = 0;
console.log(['file', 'python', 'ts', '|Δ|', 's/s'].join('\t'));
for (const f of ref.files) {
  const wav = decodeWav(readFileSync(f.wav));
  const x = toMono(wav.channels);
  const diffs: string[] = [];
  const tap: Tap | undefined = taps
    ? (name, data) => {
        const r = loadF32(f, name);
        if (r.length !== data.length) {
          diffs.push(`${name}: length ${data.length} vs ${r.length}`);
          return;
        }
        let d = 0;
        let m = 0;
        for (let i = 0; i < r.length; i++) {
          d = Math.max(d, Math.abs(r[i] - data[i]));
          m = Math.max(m, Math.abs(r[i]));
        }
        diffs.push(`${name}: max|Δ| ${d.toExponential(2)} (max|ref| ${m.toFixed(2)})`);
      }
    : undefined;
  t0 = performance.now();
  const w16 = refWave ? loadF32(f, 'wave16') : utmosInput(x, wav.sampleRate);
  const score = model.score(w16, tap);
  const s = (performance.now() - t0) / 1000;
  const sec = x.length / wav.sampleRate;
  computeS += s;
  audioS += sec;
  const d = Math.abs(score - f.score);
  worst = Math.max(worst, d);
  console.log([stem(f.wav), f.score.toFixed(4), score.toFixed(4), d.toFixed(4), (s / sec).toFixed(3)].join('\t'));
  for (const line of diffs) console.log(`  ${line}`);
}
console.log(`max |Δ| ${worst.toFixed(4)} MOS; ${(computeS / audioS).toFixed(3)} s of compute per s of audio (${audioS.toFixed(1)} s total)`);
if (worst > TOLERANCE) process.exitCode = 1;
