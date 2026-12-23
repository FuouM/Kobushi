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
  /** Harvest search range when no f0 track is given, Hz. Defaults 71 and 800 (WORLD's). */
  harvest?: { fmin?: number; fmax?: number };
  /** CheapTrick q1 (spectral recovery; WORLD's default −0.15; 0 = plain smoothing). */
  q1?: number;
  /** D4C voicing threshold (WORLD's default 0.85; higher calls fewer frames voiced). */
  d4cThreshold?: number;
  /** FFT size for CheapTrick and D4C, a power of two ≥ 3·sampleRate/71 + 1. Default: WORLD's for the sample rate. */
  fftSize?: number;
  /**
   * Formant shift as a frequency ratio: the CheapTrick envelope is read at
   * f/formantShift before synthesis (1.2 ≈ formants up 3 st). Default 1.
   */
  formantShift?: number;
  /**
   * Multiplies the D4C aperiodicity (clamped below 1): above 1 is breathier,
   * below 1 cleaner and buzzier. Default 1.
   */
  aperiodicityScale?: number;
}

/** Envelope (bins 0..half) read at bin b/factor, linear interpolation, held at the top. */
export function warpEnvelope(sp: Float64Array, factor: number): Float64Array {
  const n = sp.length;
  const out = new Float64Array(n);
  for (let b = 0; b < n; b++) {
    const src = b / factor;
    const i0 = Math.floor(src);
    if (i0 >= n - 1) {
      out[b] = sp[n - 1];
      continue;
    }
    const t = src - i0;
    out[b] = sp[i0] + t * (sp[i0 + 1] - sp[i0]);
  }
  return out;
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
    f0 = harvestRaw(x, sampleRate, { ...opts.harvest, framePeriod }).f0;
  }
  const n = f0.length;
  const positions = new Float64Array(n);
  for (let i = 0; i < n; i++) positions[i] = (i * framePeriod) / 1000;
  const fftSize = opts.fftSize ?? getFFTSizeForCheapTrick(sampleRate);
  let sp = cheapTrick(x, sampleRate, positions, f0, opts.q1 === undefined ? { fftSize } : { fftSize, q1: opts.q1 });
  const ap = d4c(x, sampleRate, positions, f0, fftSize, opts.d4cThreshold === undefined ? {} : { threshold: opts.d4cThreshold });
  const formantShift = opts.formantShift ?? 1;
  if (formantShift !== 1) sp = sp.map((frame) => warpEnvelope(frame, formantShift));
  const apScale = opts.aperiodicityScale ?? 1;
  if (apScale !== 1) {
    for (const frame of ap) for (let b = 0; b < frame.length; b++) frame[b] = Math.min(1 - 1e-12, frame[b] * apScale);
  }
  const shifted = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const r = typeof ratio === 'number' ? ratio : ratio[Math.min(L - 1, Math.round(positions[i] * sampleRate))];
    shifted[i] = f0[i] * r;
  }
  const y = worldSynthesis(shifted, sp, ap, fftSize, framePeriod, sampleRate, L);
  return Float32Array.from(y);
}
