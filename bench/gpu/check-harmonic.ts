/**
 * check-harmonic.ts — the whisp and hnm graphs (bench/gpu/harmonic.ts)
 * against src/whisp.ts and src/hnm.ts.
 *
 *   node --experimental-strip-types --no-warnings bench/gpu/check-harmonic.ts [--limit 2] [--corpora ptdb,vctk,vocalset,vocadito] [--cache <dir>]
 *
 * Per clip and method, with the SHS track the bench hands to both: the shift
 * at -7 and +7 semitones on the GPU against the library's (the difference
 * signal's level against the library's output). Prints the worst per corpus,
 * and per second of audio the library's time, the GPU path's wall time and
 * its time on the device: for the clip's first shift (which analyses it) and
 * for the second (which reuses the analysis). Each clip is shifted once
 * untimed before, on a copy, so that the times hold no session's load. Exits
 * non-zero when a difference is above the tolerance.
 */

import { loadCorpus } from '../corpora/index.ts';
import { cacheRoot } from '../corpora/remote.ts';
import { hnmShift, semitonesToRatio, trackF0, whispShift } from '../../src/index.ts';
import { deviceSeconds } from './device.ts';
import { harmonicOn, loadHarmonicDevice } from './harmonic.ts';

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
const SHIFTS = [-7, 7];

const device = await loadHarmonicDevice();
const harmonic = harmonicOn(device);
const methods = [
  { name: 'whisp', cpu: whispShift, gpu: harmonic.whisp },
  { name: 'hnm', cpu: hnmShift, gpu: harmonic.hnm },
];
let failed = false;
for (const corpus of corpora) {
  for (const method of methods) {
    let worst = -Infinity;
    let audio = 0;
    let cpuMs = 0;
    // Wall and device time of the first and of the second shift of a clip.
    const wallMs = SHIFTS.map(() => 0);
    const deviceMs = SHIFTS.map(() => 0);
    for (const clip of loadCorpus(corpus, cache, limit)) {
      const { signal: x, sampleRate: sr } = clip;
      const track = trackF0(x, sr);
      audio += x.length / sr;
      await method.gpu(x.slice(), sr, SHIFTS[0], track);
      for (let i = 0; i < SHIFTS.length; i++) {
        let t0 = performance.now();
        const ref = method.cpu(x, sr, semitonesToRatio(SHIFTS[i]), { f0Track: track });
        cpuMs += performance.now() - t0;
        t0 = performance.now();
        const busy = deviceSeconds();
        const y = await method.gpu(x, sr, SHIFTS[i], track);
        wallMs[i] += performance.now() - t0;
        deviceMs[i] += 1000 * (deviceSeconds() - busy);
        if (y.length !== ref.length) throw new Error(`${method.name}: ${y.length} samples from the GPU, ${ref.length} from the library`);
        let num = 0;
        let den = 0;
        for (let s = 0; s < ref.length; s++) {
          num += (y[s] - ref[s]) ** 2;
          den += ref[s] ** 2;
        }
        const db = 10 * Math.log10(num / den);
        worst = Math.max(worst, db);
        if (!(db <= TOLERANCE_DB)) console.log(`  ${corpus}/${clip.id} ${method.name} ${SHIFTS[i]} st: ${db.toFixed(1)} dB`);
      }
    }
    const per = (ms: number): string => (ms / audio).toFixed(1);
    console.log(
      `${corpus} ${method.name}: worst difference ${worst.toFixed(1)} dB; ms per s of audio and shift: CPU ${per(cpuMs / SHIFTS.length)}; ` +
        `GPU path, first shift of a clip ${per(wallMs[0])} (device ${per(deviceMs[0])}), second ${per(wallMs[1])} (device ${per(deviceMs[1])})`,
    );
    if (!(worst <= TOLERANCE_DB)) failed = true;
  }
}
await device.close();
if (failed) process.exitCode = 1;
