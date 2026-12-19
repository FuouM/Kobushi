/**
 * tables.ts — the library's own constants for the GPU graphs.
 *
 *   node --experimental-strip-types --no-warnings bench/gpu/tables.ts [--out .scratch/models/gpu-dsp] [--rates 44100,48000]
 *
 * Writes tables_<sr>.json, which bench/gpu/graphs.py and bench/gpu/dsp.ts
 * read: the graphs' fixed shape (rows per batch, samples per row: the
 * bench's longest clip), and the SHS tables. Those come out of the library's
 * code (its grid and linear map, the resampler's coefficients measured from
 * impulses), so the graphs use the numbers the CPU path uses instead of a
 * second derivation of them, where a last-digit difference in a logarithm
 * could move a `ceil`.
 */

import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { hann, resampleByStep } from '../../src/index.ts';
import { MAX_SECONDS } from '../corpora/prepare.ts';
import { shsGrid, shsSumMatrix } from '../../src/shs.ts';

/**
 * Rows per GPU run. The analysis graph holds about 0.4 GB of GPU memory per
 * row at 6 s (measured: 2.2 GB at 6 rows), and there is one such session per
 * sample rate, beside the SHS graph's.
 */
const BATCH = 2;

const gcd = (a: number, b: number): number => (b === 0 ? a : gcd(b, a % b));

/**
 * `resampleByStep` from `from` to `to` Hz as a strided convolution: output
 * m·phases + p is Σ_j kernel[p][j] · input[m·stride + j − pad]. The
 * coefficients are read off the resampler's response to unit impulses.
 */
function resampleKernel(from: number, to: number): { step: number; phases: number; stride: number; pad: number; taps: number; kernel: number[][] } {
  const step = from / to;
  const g = gcd(from, to);
  const stride = from / g;
  const phases = to / g;
  // resampleByStep's defaults: 16 zero crossings, rolloff 0.94.
  const reach = 16 / (Math.min(1, 1 / step) * 0.94);
  const lo = Math.ceil(-reach);
  const hi = Math.floor((phases - 1) * step + reach);
  const taps = hi - lo + 1;
  // Far enough in for the first tap to exist, with room for the last.
  const m0 = Math.ceil(-lo / stride) + 1;
  const length = m0 * stride + hi + Math.ceil(reach) + stride;
  const kernel = Array.from({ length: phases }, () => new Array<number>(taps).fill(0));
  const impulse = new Float32Array(length);
  for (let j = 0; j < taps; j++) {
    const at = m0 * stride + lo + j;
    impulse[at] = 1;
    const out = resampleByStep(impulse, step, (m0 + 1) * phases);
    impulse[at] = 0;
    for (let p = 0; p < phases; p++) kernel[p][j] = out[m0 * phases + p];
  }
  return { step, phases, stride, pad: -lo, taps, kernel };
}

function shsTables(sampleRate: number, maxSamples: number) {
  const grid = shsGrid(sampleRate);
  const frames = Math.floor(maxSamples / grid.hop) + 1;
  return {
    grid,
    /** Frame f's centre in the band-limited signal, as shsPitch rounds it. */
    centres: Array.from({ length: frames }, (_, fi) => Math.round(((fi * grid.hop) / sampleRate) * grid.rate)),
    window: Array.from(hann(grid.frameLen, false)),
    /** [kMax − kMin + 1][nfft/2 + 1], row-major. */
    sumMatrix: Array.from(shsSumMatrix(sampleRate)),
    resample: resampleKernel(sampleRate, grid.rate),
  };
}

const args = process.argv.slice(2);
const opt = (name: string, def: string): string => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : def;
};
const out = opt('--out', fileURLToPath(new URL('../../.scratch/models/gpu-dsp/', import.meta.url)));
mkdirSync(out, { recursive: true });
for (const sampleRate of opt('--rates', '44100,48000').split(',').map(Number)) {
  const file = join(out, `tables_${sampleRate}.json`);
  const maxSamples = Math.round(MAX_SECONDS * sampleRate);
  const tables = { sampleRate, maxSamples, batch: BATCH, shs: shsTables(sampleRate, maxSamples) };
  writeFileSync(file, JSON.stringify(tables));
  const r = tables.shs.resample;
  console.log(`wrote ${file}: SHS at ${tables.shs.grid.rate} Hz, resample ${r.phases} phases x ${r.taps} taps, stride ${r.stride}`);
}
