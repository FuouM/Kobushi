/**
 * world/shift.ts — pitch shifting with the WORLD vocoder: analyse
 * (f0, CheapTrick envelope, D4C aperiodicity on a 5 ms grid), multiply f0 by
 * the ratio, resynthesise. The envelope is untouched, so formants stay put.
 */

import type { F0Track } from '../yin.ts';
import { cheapTrick, getFFTSizeForCheapTrick } from './cheaptrick.ts';
import { d4c } from './d4c.ts';
import { harvestRaw } from './harvest.ts';
import { worldSynthesis } from './synthesis.ts';

export interface WorldOptions {
  /** Frame period, ms. Default 5. */
  framePeriod?: number;
  /** f0 to analyse with; unvoiced frames (voiced = 0) become f0 = 0. Default: Harvest. */
  f0Track?: F0Track;
}

export function worldShift(x: Float32Array, sampleRate: number, ratio: number | Float32Array, opts: WorldOptions = {}): Float32Array {
  const L = x.length;
  if (typeof ratio !== 'number' && ratio.length !== L) throw new Error('ratio curve must match input length');
  const framePeriod = opts.framePeriod ?? 5;
  let f0: Float64Array;
  if (opts.f0Track) {
    const tr = opts.f0Track;
    const n = Math.trunc((1000 * L) / sampleRate / framePeriod) + 1;
    f0 = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const k = Math.min(tr.f0.length - 1, Math.round(((i * framePeriod) / 1000) * (tr.sampleRate / tr.hop)));
      f0[i] = tr.voiced[k] ? tr.f0[k] : 0;
    }
  } else {
    f0 = harvestRaw(x, sampleRate, { framePeriod }).f0;
  }
  const n = f0.length;
  const positions = new Float64Array(n);
  for (let i = 0; i < n; i++) positions[i] = (i * framePeriod) / 1000;
  const fftSize = getFFTSizeForCheapTrick(sampleRate);
  const sp = cheapTrick(x, sampleRate, positions, f0, { fftSize });
  const ap = d4c(x, sampleRate, positions, f0, fftSize);
  const shifted = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const r = typeof ratio === 'number' ? ratio : ratio[Math.min(L - 1, Math.round(positions[i] * sampleRate))];
    shifted[i] = f0[i] * r;
  }
  const y = worldSynthesis(shifted, sp, ap, fftSize, framePeriod, sampleRate, L);
  return Float32Array.from(y);
}
