/**
 * check-lpc.ts — the LPC graphs (bench/gpu/lpc.ts) against src/lpc.ts.
 *
 *   node --experimental-strip-types --no-warnings bench/gpu/check-lpc.ts [--limit 2] [--corpora ptdb,vctk,vocalset,vocadito] [--cache <dir>]
 *
 * Per clip, `lpc` (the f0 track: the library's default tracker) at −7, +7
 * and +12 semitones: the difference signal's level against the library's
 * output. Prints the worst per corpus and the time both take (the GPU's
 * with its CPU parts, and the device runs alone). Exits non-zero over the
 * tolerance below.
 */

import { loadCorpus } from '../corpora/index.ts';
import { cacheRoot } from '../corpora/remote.ts';
import { pitchShift, trackF0 } from '../../src/index.ts';
import { deviceSeconds } from './device.ts';
import { loadLpcDevice, lpcOn } from './lpc.ts';
import { loadPsolaDevice } from './psola.ts';

const args = process.argv.slice(2);
const opt = (name: string, def: string): string => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : def;
};
const limit = Number(opt('--limit', '2'));
const corpora = opt('--corpora', 'ptdb,vctk,vocalset,vocadito').split(',');
const cache = cacheRoot(args.includes('--cache') ? opt('--cache', '') : undefined);
/** The difference signal, dB below the library's output. */
const TOLERANCE_DB = -40;
const SHIFTS = [-7, 7, 12];

const device = await loadLpcDevice();
const psola = await loadPsolaDevice();
let failed = false;
for (const corpus of corpora) {
  const worst = new Map<number, number>();
  let audio = 0;
  let cpuMs = 0;
  let gpuMs = 0;
  let deviceMs = 0;
  let warm = false;
  for (const clip of loadCorpus(corpus, cache, limit)) {
    const { signal: x, sampleRate: sr } = clip;
    const track = trackF0(x, sr);
    // The first run of a session compiles its graph; a fresh shifter per clip, so each clip's analysis is timed.
    if (!warm) await lpcOn(device, psola)(x, sr, SHIFTS[0], track);
    warm = true;
    const shift = lpcOn(device, psola);
    for (const st of SHIFTS) {
      let t0 = performance.now();
      const ref = pitchShift(x, sr, st, { method: 'lpc', f0: track });
      cpuMs += performance.now() - t0;
      t0 = performance.now();
      const d0 = deviceSeconds();
      const y = await shift(x, sr, st, track);
      gpuMs += performance.now() - t0;
      deviceMs += (deviceSeconds() - d0) * 1000;
      audio += x.length / sr;
      let num = 0;
      let den = 0;
      for (let i = 0; i < x.length; i++) {
        num += (y[i] - ref[i]) ** 2;
        den += ref[i] ** 2;
      }
      worst.set(st, Math.max(worst.get(st) ?? -Infinity, 10 * Math.log10(num / den)));
    }
  }
  const levels = SHIFTS.map((st) => `${st > 0 ? '+' : ''}${st} st ${(worst.get(st) ?? -Infinity).toFixed(1)} dB`).join(', ');
  console.log(
    `${corpus} lpc: GPU − CPU against the CPU output: ${levels}; ` +
      `ms per s of audio: CPU ${(cpuMs / audio).toFixed(1)}, GPU ${(gpuMs / audio).toFixed(1)} (device ${(deviceMs / audio).toFixed(1)})`,
  );
  if (Math.max(...worst.values()) > TOLERANCE_DB) failed = true;
}
await device.close();
await psola.close();
if (failed) process.exitCode = 1;
