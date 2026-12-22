/**
 * check-pv.ts — the phase-vocoder graphs (bench/gpu/pv.ts) against src/phaseVocoder.ts.
 *
 *   node --experimental-strip-types --no-warnings bench/gpu/check-pv.ts [--limit 2] [--methods pv,pv-formant,pghi] [--corpora ptdb,vctk,vocalset,vocadito] [--cache <dir>]
 *
 * Per clip, `pv`, `pv-formant` and `pghi` at −7, +7 and +12 semitones, the
 * f0 track (the library's default tracker) given to the last two: the
 * difference signal's level against the library's output. Prints the worst
 * per corpus and method and the time both take (the GPU's with its plan, and
 * the device run alone). Exits non-zero over the tolerance below.
 */

import { loadCorpus } from '../corpora/index.ts';
import { cacheRoot } from '../corpora/remote.ts';
import { pitchShift, trackF0 } from '../../src/index.ts';
import { deviceSeconds } from './device.ts';
import { loadPvDevice, pvOn, type PvMethod } from './pv.ts';

const args = process.argv.slice(2);
const opt = (name: string, def: string): string => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : def;
};
const limit = Number(opt('--limit', '2'));
const corpora = opt('--corpora', 'ptdb,vctk,vocalset,vocadito').split(',');
const cache = cacheRoot(args.includes('--cache') ? opt('--cache', '') : undefined);
/**
 * The difference signal, dB below the library's output. PGHI's heap decides
 * between magnitudes of neighbouring bins and frames; where two of them are
 * closer than float32's DFT error (about 1e-6 of the frame's largest, 1e-5
 * of the bins themselves 60 dB below it), the GPU can pick the other one and
 * a region takes its phase from another root for a few frames (measured:
 * -37 dB on one of 24 clips, the rest -45 dB or below).
 */
const TOLERANCE_DB: Record<PvMethod, number> = { pv: -40, 'pv-formant': -40, pghi: -30 };
const SHIFTS = [-7, 7, 12];
const METHODS: readonly PvMethod[] = ['pv', 'pv-formant', 'pghi'];

const device = await loadPvDevice();
const shift = pvOn(device);
let failed = false;
for (const corpus of corpora) {
  for (const method of opt('--methods', METHODS.join(',')).split(',') as PvMethod[]) {
    const formant = method !== 'pv';
    const worst = new Map<number, number>();
    let audio = 0;
    let cpuMs = 0;
    let gpuMs = 0;
    let deviceMs = 0;
    let warm = false;
    for (const clip of loadCorpus(corpus, cache, limit)) {
      const { signal: x, sampleRate: sr } = clip;
      const track = formant ? trackF0(x, sr) : undefined;
      // The first run of a session compiles its graph.
      if (!warm) await shift(x, sr, SHIFTS[0], method, track);
      warm = true;
      for (const st of SHIFTS) {
        let t0 = performance.now();
        const ref = pitchShift(x, sr, st, track ? { method, f0: track } : { method });
        cpuMs += performance.now() - t0;
        t0 = performance.now();
        const d0 = deviceSeconds();
        const y = await shift(x, sr, st, method, track);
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
      `${corpus} ${method}: GPU − CPU against the CPU output: ${levels}; ` +
        `ms per s of audio: CPU ${(cpuMs / audio).toFixed(1)}, GPU ${(gpuMs / audio).toFixed(1)} (device ${(deviceMs / audio).toFixed(1)})`,
    );
    if (Math.max(...worst.values()) > TOLERANCE_DB[method]) failed = true;
  }
}
await device.close();
if (failed) process.exitCode = 1;
