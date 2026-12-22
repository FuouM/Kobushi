/**
 * check-signalsmith.ts — the Signalsmith graphs (bench/gpu/signalsmith.ts) against src/signalsmith.ts.
 *
 *   node --experimental-strip-types --no-warnings bench/gpu/check-signalsmith.ts [--limit 2] [--corpora ptdb,vctk,vocalset,vocadito] [--cache <dir>]
 *
 * Per clip, `signalsmith` (the f0 track: the library's default tracker) at
 * −7, +7 and +12 semitones. The library's own output moves by up to −12 dB
 * when its input moves by float32's resolution (its phase re-prediction runs
 * from band to band and from block to block, and normalises every step), so
 * the GPU's output is held to that: the log-spectral distance between the
 * GPU's and the library's outputs against the one between the library's
 * outputs for the input and for the input with float32-sized noise. Prints
 * the worst of both, and of the difference signals' levels, per corpus, and
 * the time both take (the GPU's with its CPU walk, and the device runs
 * alone). Exits non-zero over the tolerance below.
 */

import { loadCorpus } from '../corpora/index.ts';
import { cacheRoot } from '../corpora/remote.ts';
import { pitchShift, trackF0 } from '../../src/index.ts';
import { mulberry32 } from '../../src/synth.ts';
import { logSpectralDistance } from '../metrics.ts';
import { deviceSeconds } from './device.ts';
import { loadSignalsmithDevice, signalsmithOn } from './signalsmith.ts';

const args = process.argv.slice(2);
const opt = (name: string, def: string): string => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : def;
};
const limit = Number(opt('--limit', '2'));
const corpora = opt('--corpora', 'ptdb,vctk,vocalset,vocadito').split(',');
const cache = cacheRoot(args.includes('--cache') ? opt('--cache', '') : undefined);
/**
 * How far the GPU's log-spectral distance from the library may exceed the
 * library's own under float32-sized noise, dB. Measured: 1.3 dB on one ptdb
 * clip at +12 st, where one block has a band whose energy is within 2e-7 of
 * the smoothed energy (a peak's edge that float32 decides the other way),
 * 0.5 dB or less elsewhere.
 */
const TOLERANCE_DB = 1.5;
/** The noise: each sample times 1 + u, u uniform within ± this (about float32's rounding of the intermediate values). */
const NOISE = 1e-6;
const SHIFTS = [-7, 7, 12];

const device = await loadSignalsmithDevice();
const shift = signalsmithOn(device);
let failed = false;
for (const corpus of corpora) {
  const worst = new Map<number, number>();
  const own = new Map<number, number>();
  let lsdGpu = 0;
  let lsdOwn = 0;
  let excess = -Infinity;
  let audio = 0;
  let cpuMs = 0;
  let gpuMs = 0;
  let deviceMs = 0;
  let warm = false;
  for (const clip of loadCorpus(corpus, cache, limit)) {
    const { signal: x, sampleRate: sr } = clip;
    const track = trackF0(x, sr);
    const rnd = mulberry32(clip.signal.length);
    const noisy = Float32Array.from(x, (v) => v * (1 + (rnd() - 0.5) * 2 * NOISE));
    // The first run of a session compiles its graph.
    if (!warm) await shift(x, sr, SHIFTS[0], track);
    warm = true;
    for (const st of SHIFTS) {
      let t0 = performance.now();
      const ref = pitchShift(x, sr, st, { method: 'signalsmith', f0: track });
      cpuMs += performance.now() - t0;
      t0 = performance.now();
      const d0 = deviceSeconds();
      const y = await shift(x, sr, st, track);
      gpuMs += performance.now() - t0;
      deviceMs += (deviceSeconds() - d0) * 1000;
      audio += x.length / sr;
      const moved = pitchShift(noisy, sr, st, { method: 'signalsmith', f0: track });
      const level = (a: Float32Array) => {
        let num = 0;
        let den = 0;
        for (let i = 0; i < x.length; i++) {
          num += (a[i] - ref[i]) ** 2;
          den += ref[i] ** 2;
        }
        return 10 * Math.log10(num / den);
      };
      worst.set(st, Math.max(worst.get(st) ?? -Infinity, level(y)));
      own.set(st, Math.max(own.get(st) ?? -Infinity, level(moved)));
      const a = logSpectralDistance(ref, y, sr);
      const b = logSpectralDistance(ref, moved, sr);
      lsdGpu = Math.max(lsdGpu, a);
      lsdOwn = Math.max(lsdOwn, b);
      excess = Math.max(excess, a - b);
    }
  }
  const levels = (m: Map<number, number>) => SHIFTS.map((st) => `${st > 0 ? '+' : ''}${st} st ${(m.get(st) ?? -Infinity).toFixed(1)} dB`).join(', ');
  console.log(
    `${corpus} signalsmith: log-spectral distance from the CPU output, worst: GPU ${lsdGpu.toFixed(2)} dB, CPU on the noisy input ${lsdOwn.toFixed(2)} dB ` +
      `(GPU over CPU at most ${excess.toFixed(2)} dB); difference signals: GPU ${levels(worst)}; noisy CPU ${levels(own)}; ` +
      `ms per s of audio: CPU ${(cpuMs / audio).toFixed(1)}, GPU ${(gpuMs / audio).toFixed(1)} (device ${(deviceMs / audio).toFixed(1)})`,
  );
  if (excess > TOLERANCE_DB) failed = true;
}
await device.close();
if (failed) process.exitCode = 1;
