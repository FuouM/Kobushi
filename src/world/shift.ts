/**
 * world/shift.ts — pitch shifting with the WORLD vocoder: analyse
 * (f0, CheapTrick envelope, D4C aperiodicity on a 5 ms grid), multiply f0 by
 * the ratio, resynthesise. The envelope is untouched, so formants stay put.
 */

import { swiftF0 } from '../swiftf0.ts';
import type { F0Track } from '../yin.ts';
import { cheapTrick, getFFTSizeForCheapTrick } from './cheaptrick.ts';
import { d4c } from './d4c.ts';
import { harvestRaw } from './harvest.ts';
import { worldSynthesis } from './synthesis.ts';

export interface WorldOptions {
  /** Frame period, ms. Default 5. */
  framePeriod?: number;
  /**
   * f0 tracker when no `f0Track` is given. 'harvest' (default) is WORLD's own;
   * 'swiftf0' uses the SwiftF0 model instead (its 16 ms frames are
   * interpolated onto the WORLD frame grid).
   */
  f0Method?: 'harvest' | 'swiftf0';
  /** f0 to analyse with; unvoiced frames (voiced = 0) become f0 = 0. Overrides `f0Method`. */
  f0Track?: F0Track;
}

/**
 * Put an F0Track onto WORLD's frame grid (frame i at i·framePeriod ms).
 * Voicing comes from the nearest track frame; inside a voiced stretch f0 is
 * interpolated linearly between the two neighbouring track frames (on the
 * nearest one when the other is unvoiced), so a coarser track gives a smooth
 * contour rather than steps. Unvoiced frames get f0 = 0, as WORLD expects.
 */
export function f0TrackToWorld(tr: F0Track, length: number, sampleRate: number, framePeriod: number): Float64Array {
  const n = Math.trunc((1000 * length) / sampleRate / framePeriod) + 1;
  const f0 = new Float64Array(n);
  const last = tr.f0.length - 1;
  if (last < 0) return f0;
  const perFrame = ((framePeriod / 1000) * tr.sampleRate) / tr.hop;
  for (let i = 0; i < n; i++) {
    const pos = Math.min(last, i * perFrame);
    const k = Math.round(pos);
    if (!tr.voiced[k]) continue;
    const a = Math.floor(pos);
    const b = Math.min(last, a + 1);
    if (a !== b && tr.voiced[a] && tr.voiced[b]) {
      const t = pos - a;
      f0[i] = tr.f0[a] + (tr.f0[b] - tr.f0[a]) * t;
    } else {
      f0[i] = tr.f0[k];
    }
  }
  return f0;
}

export function worldShift(x: Float32Array, sampleRate: number, ratio: number | Float32Array, opts: WorldOptions = {}): Float32Array {
  const L = x.length;
  if (typeof ratio !== 'number' && ratio.length !== L) throw new Error('ratio curve must match input length');
  const framePeriod = opts.framePeriod ?? 5;
  let f0: Float64Array;
  if (opts.f0Track) {
    f0 = f0TrackToWorld(opts.f0Track, L, sampleRate, framePeriod);
  } else if (opts.f0Method === 'swiftf0') {
    f0 = f0TrackToWorld(swiftF0(x, sampleRate), L, sampleRate, framePeriod);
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
