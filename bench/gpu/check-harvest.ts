/**
 * check-harvest.ts — the Harvest graphs (bench/gpu/harvest.ts) against src/world/harvest.ts.
 *
 *   node --experimental-strip-types --no-warnings bench/gpu/check-harvest.ts [--limit 2] [--corpora ptdb,vctk,vocalset,vocadito] [--cache <dir>]
 *
 * Per corpus, over its clips' frames of WORLD_FRAME_MS: the frames whose
 * voicing differs, the median and the worst |f0 difference| in cents over the
 * frames voiced in both, and the time both take per clip: the library's
 * harvestRaw, then harvestOn split into its two device calls and the CPU
 * stages around them (the GPU's first clip of a sample rate, which loads and
 * compiles the graphs, is timed apart). Exits non-zero over the tolerances
 * below.
 */

import { loadCorpus } from '../corpora/index.ts';
import { cacheRoot } from '../corpora/remote.ts';
import { harvestRaw } from '../../src/world/harvest.ts';
import { harvestOn, loadHarvestDevice, type HarvestDevice } from './harvest.ts';
import { WORLD_FRAME_MS } from './world-shape.ts';

const args = process.argv.slice(2);
const opt = (name: string, def: string): string => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : def;
};
const limit = Number(opt('--limit', '2'));
const corpora = opt('--corpora', 'ptdb,vctk,vocalset,vocadito').split(',');
const cache = cacheRoot(args.includes('--cache') ? opt('--cache', '') : undefined);
/** Frames whose voicing differs, %; median |f0 difference| over frames voiced in both, cents. */
const TOLERANCE = { voicingPct: 1, medianCents: 1 };

const device = await loadHarvestDevice();
/** Time spent waiting on the device's two calls, ms. */
let deviceMs = 0;
const timed: Pick<HarvestDevice, 'bank' | 'refine'> = {
  async bank(y, length, sampleRate) {
    const t = performance.now();
    const raw = await device.bank(y, length, sampleRate);
    deviceMs += performance.now() - t;
    return raw;
  },
  async refine(y, length, plan, sampleRate) {
    const t = performance.now();
    const sums = await device.refine(y, length, plan, sampleRate);
    deviceMs += performance.now() - t;
    return sums;
  },
};
const harvest = harvestOn(timed);
const warmed = new Set<number>();
let failed = false;
for (const corpus of corpora) {
  const cents: number[] = [];
  let flips = 0;
  let frames = 0;
  let clips = 0;
  let audio = 0;
  let cpuMs = 0;
  let gpuMs = 0;
  let callsMs = 0;
  let loadMs = 0;
  for (const clip of loadCorpus(corpus, cache, limit)) {
    const { signal: x, sampleRate: sr } = clip;
    if (!warmed.has(sr)) {
      const t = performance.now();
      await harvest(x, sr);
      loadMs += performance.now() - t;
      warmed.add(sr);
    }
    let t0 = performance.now();
    const ref = harvestRaw(x, sr, { framePeriod: WORLD_FRAME_MS }).f0;
    cpuMs += performance.now() - t0;
    const d0 = deviceMs;
    t0 = performance.now();
    const f0 = await harvest(x, sr);
    gpuMs += performance.now() - t0;
    callsMs += deviceMs - d0;
    if (f0.length !== ref.length) throw new Error(`${corpus}: ${f0.length} frames from the GPU, ${ref.length} from the library`);
    clips++;
    audio += x.length / sr;
    frames += ref.length;
    for (let i = 0; i < ref.length; i++) {
      if (ref[i] > 0 !== f0[i] > 0) flips++;
      else if (ref[i] > 0) cents.push(Math.abs(1200 * Math.log2(f0[i] / ref[i])));
    }
  }
  if (clips === 0) throw new Error(`${corpus}: no clips`);
  cents.sort((a, b) => a - b);
  const median = cents.length ? cents[cents.length >> 1] : 0;
  const worst = cents.length ? cents[cents.length - 1] : 0;
  const flipsPct = (100 * flips) / frames;
  console.log(
    `${corpus}: ${clips} clips, ${audio.toFixed(1)} s; voicing differs in ${flips} of ${frames} frames (${flipsPct.toFixed(3)} %); ` +
      `|GPU - CPU| over ${cents.length} voiced frames: median ${median.toFixed(5)} cents, worst ${worst.toFixed(5)}; ` +
      `ms per clip: harvestRaw ${(cpuMs / clips).toFixed(0)}, harvestOn ${(gpuMs / clips).toFixed(0)} (device calls ${(callsMs / clips).toFixed(0)}, CPU stages ${((gpuMs - callsMs) / clips).toFixed(0)}); ` +
      `first run of new sample rates ${loadMs.toFixed(0)} ms`,
  );
  if (flipsPct > TOLERANCE.voicingPct || median > TOLERANCE.medianCents) failed = true;
}
await device.close();
if (failed) process.exitCode = 1;
