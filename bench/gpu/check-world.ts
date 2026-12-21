/**
 * check-world.ts — the WORLD graphs (bench/gpu/world.ts) against src/world.
 *
 *   node --experimental-strip-types --no-warnings bench/gpu/check-world.ts [--limit 2] [--corpora ptdb,vctk,vocalset,vocadito] [--cache <dir>]
 *
 * Per clip, with Harvest's f0 for both: CheapTrick's envelope and D4C's
 * aperiodicity (dB differences over the frames; D4C's voicing decisions that
 * differ; the graph returns D4C's bands, interpolated over the bins here as
 * d4c() does), then the shift itself at ±7 semitones (the difference signal's
 * level against the library's output). Prints the worst of each per corpus
 * and the time both take. Exits non-zero over the tolerances below.
 */

import { loadCorpus } from '../corpora/index.ts';
import { cacheRoot } from '../corpora/remote.ts';
import { cheapTrick, d4c, worldShift } from '../../src/index.ts';
import { getFFTSizeForCheapTrick } from '../../src/world/cheaptrick.ts';
import { interp1, kFrequencyInterval, kMySafeGuardMinimum } from '../../src/world/common.ts';
import { d4cLayout } from '../../src/world/d4c.ts';
import { harvestRaw } from '../../src/world/harvest.ts';
import { loadGpuWorld, worldPlan } from './world.ts';
import { WORLD_FRAME_MS } from './world-shape.ts';

const args = process.argv.slice(2);
const opt = (name: string, def: string): string => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : def;
};
const limit = Number(opt('--limit', '2'));
const corpora = opt('--corpora', 'ptdb,vctk,vocalset,vocadito').split(',');
const cache = cacheRoot(args.includes('--cache') ? opt('--cache', '') : undefined);
/** Median envelope difference, dB; frames whose D4C voicing differs, %; the shift's difference signal, dB below the output. */
const TOLERANCE = { envelopeDb: 0.05, voicingPct: 1, shiftDb: -30 };

const world = await loadGpuWorld();
const median = (v: number[]): number => v.slice().sort((a, b) => a - b)[v.length >> 1];
let failed = false;
for (const corpus of corpora) {
  const worst = { env: 0, envMax: 0, ap: 0, flips: 0, frames: 0, shift: -Infinity };
  let audio = 0;
  let cpuMs = 0;
  let gpuMs = 0;
  for (const clip of loadCorpus(corpus, cache, limit)) {
    const { signal: x, sampleRate: sr } = clip;
    audio += x.length / sr;
    const f0 = harvestRaw(x, sr, { framePeriod: WORLD_FRAME_MS }).f0;
    const positions = Array.from(f0, (_, i) => (i * WORLD_FRAME_MS) / 1000);
    const fftSize = getFFTSizeForCheapTrick(sr);
    const bins = fftSize / 2 + 1;
    const sp = cheapTrick(x, sr, positions, f0, { fftSize });
    const ap = d4c(x, sr, positions, f0, fftSize);
    const a = await world.analyse(x, sr, Float32Array.from(f0));
    const gsp = a.sp.data as Float32Array;
    const gbands = a.ap.data as Float32Array;
    // d4c()'s axes: 0 Hz at -60 dB, the bands, fs / 2 at its safeguard.
    const { bands } = d4cLayout(sr);
    const coarseAxis = Float64Array.from({ length: bands + 2 }, (_, k) => (k <= bands ? k * kFrequencyInterval : sr / 2));
    const axis = Float64Array.from({ length: bins }, (_, k) => (k * sr) / fftSize);
    const coarse = new Float64Array(bands + 2);
    coarse[0] = -60;
    coarse[bands + 1] = -kMySafeGuardMinimum;
    const gapDb = new Float64Array(bins);
    const envDiff: number[] = [];
    const apDiff: number[] = [];
    for (let i = 0; i < f0.length; i++) {
      let e = 0;
      for (let k = 0; k < bins; k++) e = Math.max(e, Math.abs(10 * Math.log10(gsp[i * bins + k] / sp[i][k])));
      envDiff.push(e);
      // A frame D4C calls aperiodic has 1 everywhere.
      const cpuVoiced = ap[i][0] < 0.5;
      const gpuVoiced = gbands[i * (bands + 1) + bands] > 0.5;
      if (cpuVoiced !== gpuVoiced) {
        worst.flips++;
        continue;
      }
      if (!cpuVoiced) continue;
      for (let k = 0; k < bands; k++) coarse[k + 1] = gbands[i * (bands + 1) + k];
      interp1(coarseAxis, coarse, bands + 2, axis, bins, gapDb);
      let d = 0;
      for (let k = 0; k < bins; k++) d = Math.max(d, Math.abs(gapDb[k] - 20 * Math.log10(ap[i][k])));
      apDiff.push(d);
    }
    worst.frames += f0.length;
    worst.env = Math.max(worst.env, median(envDiff));
    worst.envMax = Math.max(worst.envMax, Math.max(...envDiff));
    if (apDiff.length) worst.ap = Math.max(worst.ap, median(apDiff));
    for (const st of [-7, 7]) {
      const ratio = Math.pow(2, st / 12);
      let t0 = performance.now();
      const ref = worldShift(x, sr, ratio);
      cpuMs += performance.now() - t0;
      t0 = performance.now();
      const y = await world.shift(x, sr, worldPlan(x, sr, harvestRaw(x, sr, { framePeriod: WORLD_FRAME_MS }).f0, ratio));
      gpuMs += performance.now() - t0;
      let num = 0;
      let den = 0;
      for (let i = 0; i < x.length; i++) {
        num += (y[i] - ref[i]) ** 2;
        den += ref[i] ** 2;
      }
      worst.shift = Math.max(worst.shift, 10 * Math.log10(num / den));
    }
  }
  const flipsPct = (100 * worst.flips) / worst.frames;
  console.log(
    `${corpus}: envelope |GPU − CPU| median ${worst.env.toFixed(4)} dB (worst frame ${worst.envMax.toFixed(2)}), aperiodicity median ${worst.ap.toFixed(3)} dB, ` +
      `D4C voicing differs in ${worst.flips} of ${worst.frames} frames; shift difference ${worst.shift.toFixed(1)} dB; ` +
      `ms per s of audio and shift: CPU ${(cpuMs / audio / 2).toFixed(1)}, GPU (with Harvest on the CPU) ${(gpuMs / audio / 2).toFixed(1)}`,
  );
  if (worst.env > TOLERANCE.envelopeDb || flipsPct > TOLERANCE.voicingPct || worst.shift > TOLERANCE.shiftDb) failed = true;
}
if (failed) process.exitCode = 1;
