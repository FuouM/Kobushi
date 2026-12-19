/**
 * check-shs.ts — the GPU SHS tracker (dsp.ts shs) against src/shs.ts shsPitch.
 *
 *   node --experimental-strip-types --no-warnings bench/gpu/check-shs.ts [--limit 3] [--corpora ptdb,vctk,vocalset,vocadito]
 *
 * For the first --limit clips of each corpus, tracks the clip and its psola
 * outputs at −7 and +7 st both ways, the outputs as one batch. Prints, per
 * corpus: frames whose voicing differs, the largest and median f0 difference
 * in cents over frames voiced in both, and the compute time of both paths.
 * Exits non-zero when more than 0.1 % of the frames change voicing or the
 * median difference exceeds 0.01 cents.
 */

import { loadCorpus } from '../corpora/index.ts';
import { cacheRoot } from '../corpora/remote.ts';
import { pitchShift, shsPitch } from '../../src/index.ts';
import { loadGpuDsp } from './dsp.ts';

const args = process.argv.slice(2);
const opt = (name: string, def: string): string => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : def;
};
const limit = Number(opt('--limit', '3'));
const corpora = opt('--corpora', 'ptdb,vctk,vocalset,vocadito').split(',');

const gpu = await loadGpuDsp();
let failed = false;
for (const corpus of corpora) {
  let frames = 0;
  let flips = 0;
  let cpuMs = 0;
  let gpuMs = 0;
  let audio = 0;
  const cents: number[] = [];
  for (const clip of loadCorpus(corpus, cacheRoot(), limit)) {
    const { signal: x, sampleRate: sr } = clip;
    const signals = [x, pitchShift(x, sr, -7, { method: 'psola' }), pitchShift(x, sr, 7, { method: 'psola' })];
    const n = x.length;
    const flat = new Float32Array(signals.length * n);
    signals.forEach((s, b) => flat.set(s, b * n));
    audio += (signals.length * n) / sr;
    let t0 = performance.now();
    const cpu = signals.map((s) => shsPitch(s, sr));
    cpuMs += performance.now() - t0;
    t0 = performance.now();
    const tracks = await gpu.shs(flat, signals.length, sr);
    gpuMs += performance.now() - t0;
    cpu.forEach((a, b) => {
      const g = tracks[b];
      if (g.f0.length !== a.f0.length) throw new Error(`${clip.id}: ${g.f0.length} frames on the GPU, ${a.f0.length} on the CPU`);
      frames += a.f0.length;
      for (let i = 0; i < a.f0.length; i++) {
        if (a.voiced[i] !== g.voiced[i]) flips++;
        else if (a.voiced[i]) cents.push(Math.abs(1200 * Math.log2(g.f0[i] / a.f0[i])));
      }
    });
  }
  cents.sort((p, q) => p - q);
  const median = cents.length ? cents[cents.length >> 1] : 0;
  const worst = cents.length ? cents[cents.length - 1] : 0;
  const bad = flips > 0.001 * frames || median > 0.01;
  failed ||= bad;
  console.log(
    `${corpus}: voicing differs in ${flips} of ${frames} frames; f0 over ${cents.length} voiced frames: median ${median.toExponential(2)} cents, max ${worst.toFixed(4)} cents; ` +
      `ms per s of audio: CPU ${(cpuMs / audio).toFixed(1)}, GPU ${(gpuMs / audio).toFixed(1)}${bad ? '  OVER LIMIT' : ''}`,
  );
}
if (failed) process.exitCode = 1;
