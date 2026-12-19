/**
 * gpu-check.ts — the GPU UTMOS scorer (gpu.ts) against the TypeScript model.
 *
 *   node --experimental-strip-types --no-warnings bench/utmos/gpu-check.ts [--limit 4] [--corpora ptdb,vctk,vocalset,vocadito] [--cache <dir>]
 *
 * Scores the first --limit clips of each corpus with both. Prints both scores
 * and |Δ| per clip, then the largest |Δ| and each scorer's compute time per
 * second of audio. The GPU time is split into a clip's first run at a new
 * length (DirectML compiles the graph per input shape) and repeat runs.
 * Exits non-zero when any |Δ| exceeds 0.01 MOS.
 */

import { loadCorpus } from '../corpora/index.ts';
import { cacheRoot } from '../corpora/remote.ts';
import { loadUtmos, utmosInput } from './index.ts';
import { loadUtmosEncoder, loadUtmosHead } from './gpu.ts';

const args = process.argv.slice(2);
const opt = (name: string, def: string): string => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : def;
};
const limit = Number(opt('--limit', '4'));
const corpora = opt('--corpora', 'ptdb,vctk,vocalset,vocadito').split(',');
const cache = cacheRoot(args.includes('--cache') ? opt('--cache', '') : undefined);
const TOLERANCE = 0.01;

let t0 = performance.now();
const cpu = await loadUtmos();
console.log(`TypeScript model loaded in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
t0 = performance.now();
const { encode } = await loadUtmosEncoder();
const head = await loadUtmosHead();
const gpu = async (x: Float32Array, sampleRate: number): Promise<number> => (await head(await encode(utmosInput(x, sampleRate), 1)))[0];
console.log(`GPU sessions created in ${((performance.now() - t0) / 1000).toFixed(1)} s`);

let worst = 0;
let audio = 0;
let cpuS = 0;
let gpuFirstS = 0;
let gpuRepeatS = 0;
console.log(['clip', 'seconds', 'ts', 'gpu', '|Δ|', 'gpu first s', 'gpu repeat s'].join('\t'));
for (const corpus of corpora) {
  for (const clip of loadCorpus(corpus, cache, limit)) {
    const seconds = clip.signal.length / clip.sampleRate;
    t0 = performance.now();
    const a = cpu(clip.signal, clip.sampleRate);
    cpuS += (performance.now() - t0) / 1000;
    t0 = performance.now();
    const b = await gpu(clip.signal, clip.sampleRate);
    const first = (performance.now() - t0) / 1000;
    t0 = performance.now();
    const again = await gpu(clip.signal, clip.sampleRate);
    const repeat = (performance.now() - t0) / 1000;
    if (again !== b) console.log(`  ${clip.id}: repeat run gave ${again}, first ${b}`);
    const d = Math.abs(a - b);
    worst = Math.max(worst, d);
    audio += seconds;
    gpuFirstS += first;
    gpuRepeatS += repeat;
    console.log([`${corpus}/${clip.id}`, seconds.toFixed(2), a.toFixed(4), b.toFixed(4), d.toFixed(4), first.toFixed(3), repeat.toFixed(3)].join('\t'));
  }
}
const per = (s: number): string => (s / audio).toFixed(4);
console.log(`max |Δ| ${worst.toFixed(4)} MOS over ${audio.toFixed(1)} s of audio`);
console.log(`compute per second of audio: TypeScript ${per(cpuS)} s, GPU first run ${per(gpuFirstS)} s, GPU repeat run ${per(gpuRepeatS)} s`);
if (worst > TOLERANCE) process.exitCode = 1;
