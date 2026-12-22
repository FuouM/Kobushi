/**
 * bench/ground-truth.ts — pitch shifting scored against the true answer.
 *
 * The synthetic voice (src/synth.ts) can be rendered at any f0 with the same
 * glottal pulse shape, formants, vibrato and unvoiced segment, so for every
 * input and shift there is a reference: the same voice synthesised at f0 × ratio.
 * A formant-preserving shifter should produce exactly that. Scores against it:
 *
 *   harm     harmonic-band distance to the reference, dB: the energy around
 *            each harmonic of the true f0, audible bands only, one gain removed
 *            per clip (metrics.ts). The reference against itself with other
 *            noise scores 0.00 clean and 2.5 breathy (1.5–3.9; breath fills
 *            the weak bands).
 *   LSD      log-spectral distance to the reference, dB (every bin's dB counts
 *            the same, so the depth of the valleys between harmonics, 70 dB
 *            down, weighs as much as the harmonics; the reference against
 *            itself with other noise scores 1.3 clean and 7.2 breathy)
 *   env      cepstral-envelope distance to the reference, dB (formants only)
 *   cents    median |cents| of the output f0 against the reference f0
 *   GPE      % of voiced frames more than 50 cents off
 *   ΔHNR     harmonics-to-noise ratio of the output minus the reference's, dB
 *            (negative = rougher / noisier than it should be)
 *
 * Inputs: f0 110 Hz steady, 160 Hz with ±3 % vibrato, 240 Hz with ±4 %
 * vibrato (5.5 Hz), each clean and with added breath noise; every input has
 * an unvoiced noise burst at 0.8–1.1 s. Shifts −12, −7, −3, +3, +7, +12 st.
 * The reference uses different noise realisations (glottal jitter, burst and
 * breath) from the input, so copying the input's noise sample for sample earns
 * nothing; only its level and spectrum count.
 * Methods that move formants (wsola, pv) are listed for completeness; the
 * reference keeps formants, so they score badly on LSD/env by design.
 *
 *   node --experimental-strip-types --no-warnings bench/ground-truth.ts [--methods a,b] [--variants] [--by-voice]
 */

import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { pitchShift, synthVoice, PITCH_SHIFT_METHODS, type PitchShiftOptions } from '../src/index.ts';
import { mulberry32 } from '../src/synth.ts';
import { f0Track, f0Scores, logSpectralDistance, envelopeDistance, harmonicsToNoise, harmonicBandDistance } from './metrics.ts';

const SR = 44100;
const SHIFTS = [-12, -7, -3, 3, 7, 12];

interface Voice {
  name: string;
  f0: number;
  vibrato: number;
  breath: number;
}

const VOICES: Voice[] = [
  { name: '110 Hz steady', f0: 110, vibrato: 0, breath: 0 },
  { name: '160 Hz vibrato', f0: 160, vibrato: 0.03, breath: 0 },
  { name: '240 Hz vibrato', f0: 240, vibrato: 0.04, breath: 0 },
  { name: '110 Hz breathy', f0: 110, vibrato: 0, breath: 0.02 },
  { name: '160 Hz breathy vibrato', f0: 160, vibrato: 0.03, breath: 0.02 },
  { name: '240 Hz breathy vibrato', f0: 240, vibrato: 0.04, breath: 0.02 },
];

/**
 * The reference uses other noise realisations (breath and the unvoiced burst)
 * than the input, so no shifter is rewarded for copying the input's noise
 * sample for sample; the noise only has to have the right level and spectrum.
 */
function render(v: Voice, f0: number, reference = false): { signal: Float32Array; f0: Float32Array } {
  const { signal, f0: track } = synthVoice({ sampleRate: SR, f0, vibratoDepth: v.vibrato, seed: reference ? 2 : 1 });
  if (v.breath > 0) {
    const rnd = mulberry32(reference ? 8 : 7);
    for (let i = 0; i < signal.length; i++) signal[i] += v.breath * (2 * rnd() - 1);
  }
  return { signal, f0: track };
}

export const GT_SHIFTERS: { id: string; opts: PitchShiftOptions }[] = PITCH_SHIFT_METHODS.map((method) => ({ id: method, opts: { method } }));

export const WHISP_VARIANTS: { id: string; opts: PitchShiftOptions }[] = [
  { id: 'whisp phase=nearest', opts: { method: 'whisp', whisp: { phase: 'nearest' } } },
  { id: 'whisp phase=source-filter', opts: { method: 'whisp', whisp: { phase: 'source-filter' } } },
  { id: 'whisp warp=false', opts: { method: 'whisp', whisp: { warp: false } } },
  { id: 'whisp residual=pitch-sync', opts: { method: 'whisp', whisp: { residual: 'pitch-sync' } } },
  { id: 'whisp residual=remodulate', opts: { method: 'whisp', whisp: { residual: 'remodulate' } } },
  { id: 'whisp refineF0=false', opts: { method: 'whisp', whisp: { refineF0: false } } },
  { id: 'whisp periods=4', opts: { method: 'whisp', whisp: { periods: 4 } } },
  { id: 'whisp sourceTilt=false', opts: { method: 'whisp', whisp: { sourceTilt: false } } },
  { id: 'hnm sourceTilt=false', opts: { method: 'hnm', hnm: { sourceTilt: false } } },
];

interface Row {
  harm: number;
  lsd: number;
  env: number;
  cents: number;
  gpe: number;
  dhnr: number;
}

/** Mean of the finite values (ΔHNR is NaN when an output has no periodic frame; counted separately). */
const mean = (a: number[]) => {
  const f = a.filter(Number.isFinite);
  return f.length ? f.reduce((s, v) => s + v, 0) / f.length : NaN;
};

function main(): void {
  const args = process.argv.slice(2);
  const pick = args.indexOf('--methods');
  const only = pick >= 0 ? args[pick + 1].split(',') : undefined;
  let shifters = [...GT_SHIFTERS, ...(args.includes('--variants') ? WHISP_VARIANTS : [])];
  if (only) shifters = shifters.filter((s) => only.includes(s.id));

  type Group = 'down' | 'up' | 'clean' | 'breathy';
  const results = new Map<string, Record<Group, Row[]>>();
  for (const s of shifters) results.set(s.id, { down: [], up: [], clean: [], breathy: [] });
  for (const v of VOICES) {
    const x = render(v, v.f0).signal;
    for (const st of SHIFTS) {
      const { signal: ref, f0: refF0 } = render(v, v.f0 * Math.pow(2, st / 12), true);
      const refTrack = f0Track(ref, SR);
      const refHnr = harmonicsToNoise(ref, SR);
      for (const s of shifters) {
        const y = pitchShift(x, SR, st, s.opts);
        if (y.length !== x.length) throw new Error(`${s.id}: length ${y.length} != ${x.length}`);
        const f = f0Scores(refTrack, f0Track(y, SR), 1);
        const row: Row = {
          harm: harmonicBandDistance(ref, y, refF0, SR),
          lsd: logSpectralDistance(ref, y, SR),
          env: envelopeDistance(ref, y, SR),
          cents: f.medianAbsCents,
          gpe: f.grossPitchErrorPct,
          dhnr: harmonicsToNoise(y, SR) - refHnr,
        };
        const g = results.get(s.id)!;
        g[st < 0 ? 'down' : 'up'].push(row);
        g[v.breath > 0 ? 'breathy' : 'clean'].push(row);
      }
    }
    process.stderr.write(`done: ${v.name}\n`);
  }

  console.log(`Ground truth: ${VOICES.length} synthetic voices × shifts ${SHIFTS.join(', ')} st; means over voices and shifts.\n`);
  console.log('| shifter | inputs / shifts | harm dB | LSD dB | env dB | cents | GPE % | ΔHNR dB | no HNR |');
  console.log('|---|---|---|---|---|---|---|---|---|');
  const groups: Group[] = args.includes('--by-voice') ? ['down', 'up', 'clean', 'breathy'] : ['down', 'up'];
  for (const s of shifters) {
    for (const grp of groups) {
      const rows = results.get(s.id)![grp];
      const fmt = (k: keyof Row, d = 2) => mean(rows.map((r) => r[k])).toFixed(d);
      const label = grp === 'down' ? 'all / down' : grp === 'up' ? 'all / up' : `${grp} / all`;
      const noHnr = rows.filter((r) => !Number.isFinite(r.dhnr)).length;
      console.log(`| ${s.id} | ${label} | ${fmt('harm')} | ${fmt('lsd')} | ${fmt('env')} | ${fmt('cents', 1)} | ${fmt('gpe', 1)} | ${fmt('dhnr', 1)} | ${noHnr} |`);
    }
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
