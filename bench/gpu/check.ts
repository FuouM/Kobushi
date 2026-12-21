/**
 * check.ts — the GPU analysis (dsp.ts) against the CPU metrics (metrics.ts).
 *
 *   node --experimental-strip-types --no-warnings bench/gpu/check.ts [--limit 2] [--corpora ptdb,vctk,vocalset,vocadito]
 *
 * For the first --limit clips of each corpus, shifts the clip with psola and
 * whisp by −7 and +7 st and scores input and outputs both ways. Prints, per
 * corpus, the largest difference of every bench number that comes from these
 * metrics (f0 cents, GPE, V/UV, envelope LSD, HNR, round-trip LSD), how many
 * f0 frames changed their voicing, and the compute time of both paths.
 * Exits non-zero when a difference exceeds a tenth of the metric's regression
 * tolerance in bench/report.ts (0.2 cents, 0.2 points, 0.03 dB LSD, 0.1 dB HNR).
 */

import { loadCorpus } from '../corpora/index.ts';
import { cacheRoot } from '../corpora/remote.ts';
import { pitchShift } from '../../src/index.ts';
import { f0Track, f0Scores, envelopeDistance, harmonicsToNoise, logSpectralDistance } from '../metrics.ts';
import { loadGpuDsp } from './dsp.ts';

const args = process.argv.slice(2);
const opt = (name: string, def: string): string => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : def;
};
const limit = Number(opt('--limit', '2'));
const corpora = opt('--corpora', 'ptdb,vctk,vocalset,vocadito').split(',');
const LIMITS = { cents: 0.2, gpe: 0.2, vuv: 0.2, env: 0.03, hnr: 0.1, lsd: 0.03 };
const METHODS = ['psola', 'whisp'] as const;
const SHIFTS = [-7, 7];

const gpu = await loadGpuDsp();
let failed = false;
for (const corpus of corpora) {
  const worst = { cents: 0, gpe: 0, vuv: 0, env: 0, hnr: 0, lsd: 0 };
  let frames = 0;
  let flips = 0;
  let cpuMs = 0;
  let gpuMs = 0;
  let audio = 0;
  for (const clip of loadCorpus(corpus, cacheRoot(), limit)) {
    const { signal: x, sampleRate: sr } = clip;
    const n = x.length;
    const outputs = METHODS.flatMap((method) => SHIFTS.map((st) => ({ st, y: pitchShift(x, sr, st, { method }) })));
    const rows = outputs.length;
    const ys = new Float32Array(rows * n);
    outputs.forEach((o, b) => ys.set(o.y, b * n));
    audio += ((rows + 1) * n) / sr;

    let t0 = performance.now();
    const cpuIn = { track: f0Track(x, sr), hnr: harmonicsToNoise(x, sr) };
    const cpu = outputs.map((o) => ({
      track: f0Track(o.y, sr),
      hnr: harmonicsToNoise(o.y, sr),
      env: envelopeDistance(x, o.y, sr),
      lsd: logSpectralDistance(x, o.y, sr),
    }));
    cpuMs += performance.now() - t0;

    t0 = performance.now();
    const [gpuIn] = await gpu.analyse(x, 1, sr);
    const ref = await gpu.reference(x, sr);
    const [analysis, env, lsd] = await Promise.all([gpu.analyse(ys, rows, sr), gpu.envelope(ref, ys, rows), gpu.lsd(ref, ys, rows)]);
    gpuMs += performance.now() - t0;

    const diff = (a: number, b: number): number => (Number.isNaN(a) && Number.isNaN(b) ? 0 : Math.abs(a - b));
    const voicing = (a: Uint8Array, b: Uint8Array): void => {
      frames += a.length;
      for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) flips++;
    };
    voicing(cpuIn.track.voiced, gpuIn.track.voiced);
    worst.hnr = Math.max(worst.hnr, diff(cpuIn.hnr, gpuIn.hnr));
    outputs.forEach((o, b) => {
      const ratio = Math.pow(2, o.st / 12);
      const a = f0Scores(cpuIn.track, cpu[b].track, ratio);
      const g = f0Scores(gpuIn.track, analysis[b].track, ratio);
      voicing(cpu[b].track.voiced, analysis[b].track.voiced);
      worst.cents = Math.max(worst.cents, diff(a.medianAbsCents, g.medianAbsCents));
      worst.gpe = Math.max(worst.gpe, diff(a.grossPitchErrorPct, g.grossPitchErrorPct));
      worst.vuv = Math.max(worst.vuv, diff(a.vuvErrorPct, g.vuvErrorPct));
      worst.hnr = Math.max(worst.hnr, diff(cpu[b].hnr, analysis[b].hnr));
      worst.env = Math.max(worst.env, diff(cpu[b].env, env[b]));
      worst.lsd = Math.max(worst.lsd, diff(cpu[b].lsd, lsd[b]));
    });
  }
  const over = (Object.keys(LIMITS) as (keyof typeof LIMITS)[]).filter((k) => !(worst[k] <= LIMITS[k]));
  failed ||= over.length > 0;
  console.log(
    `${corpus}: max |GPU − CPU|  f0 ${worst.cents.toFixed(4)} cents, GPE ${worst.gpe.toFixed(4)} pt, V/UV ${worst.vuv.toFixed(4)} pt, ` +
      `env ${worst.env.toExponential(2)} dB, HNR ${worst.hnr.toExponential(2)} dB, LSD ${worst.lsd.toExponential(2)} dB; ` +
      `voicing flips ${flips} of ${frames} frames; ms per s of audio: CPU ${(cpuMs / audio).toFixed(1)}, GPU ${(gpuMs / audio).toFixed(1)}` +
      (over.length ? `  OVER LIMIT: ${over.join(', ')}` : ''),
  );
}
if (failed) process.exitCode = 1;
