/**
 * world/cheaptrick.ts — CheapTrick spectral envelope estimator.
 *
 *   M. Morise, "CheapTrick, a spectral envelope estimator for high-quality
 *   speech synthesis," Speech Communication 67:1–7, 2015.
 *
 * TypeScript port of cheaptrick.cpp from WORLD by Masanori Morise
 * (https://github.com/mmorise/World). Copyright (c) 2010 M. Morise. Modified
 * BSD licence, reproduced in THIRD_PARTY_NOTICES.md (WORLD section).
 *
 * Per frame: F0-adaptive Hann window (3 periods), power spectrum with the
 * band below f0 folded back (DC correction), rectangular smoothing over
 * 2·f0/3, then liftering in the cepstrum (sinc smoothing + q1 recovery).
 */

import {
  dcCorrection,
  forwardReal,
  inverseRealUnnormalized,
  kDefaultF0,
  kEps,
  kFloorF0,
  kLog2,
  kMySafeGuardMinimum,
  kPi,
  linearSmoothing,
  matlabRound,
  Randn,
} from './common.ts';

export function getFFTSizeForCheapTrick(fs: number, f0Floor = kFloorF0): number {
  return Math.pow(2, 1 + Math.trunc(Math.log((3 * fs) / f0Floor + 1) / kLog2));
}

function getF0FloorForCheapTrick(fs: number, fftSize: number): number {
  return (3 * fs) / (fftSize - 3);
}

function smoothingWithRecovery(f0: number, fs: number, fftSize: number, q1: number, power: Float64Array, out: Float64Array): void {
  const half = fftSize / 2;
  const smoothingLifter = new Float64Array(half + 1);
  const compensationLifter = new Float64Array(half + 1);
  smoothingLifter[0] = 1;
  compensationLifter[0] = 1 - 2 * q1 + 2 * q1;
  for (let i = 1; i <= half; ++i) {
    const quefrency = i / fs;
    smoothingLifter[i] = Math.sin(kPi * f0 * quefrency) / (kPi * f0 * quefrency);
    compensationLifter[i] = 1 - 2 * q1 + 2 * q1 * Math.cos(2 * kPi * quefrency * f0);
  }
  const wave = new Float64Array(fftSize);
  for (let i = 0; i <= half; ++i) wave[i] = Math.log(power[i]);
  for (let i = 1; i < half; ++i) wave[fftSize - i] = wave[i];
  const spec = forwardReal(wave, fftSize);
  for (let i = 0; i <= half; ++i) {
    spec.re[i] = (spec.re[i] * smoothingLifter[i] * compensationLifter[i]) / fftSize;
    spec.im[i] = 0;
  }
  const cep = inverseRealUnnormalized(spec, fftSize);
  for (let i = 0; i <= half; ++i) out[i] = Math.exp(cep[i]);
}

function cheapTrickGeneralBody(
  x: Float32Array,
  fs: number,
  currentF0: number,
  fftSize: number,
  currentPosition: number,
  q1: number,
  randn: Randn,
  out: Float64Array,
): void {
  const xLength = x.length;
  const half = fftSize / 2;
  // GetWindowedWaveform
  const hw = matlabRound((1.5 * fs) / currentF0);
  const n = hw * 2 + 1;
  const window = new Float64Array(n);
  const origin = matlabRound(currentPosition * fs + 0.001);
  let average = 0;
  for (let i = 0; i < n; ++i) {
    const position = (i - hw) / 1.5 / fs;
    window[i] = 0.5 * Math.cos(kPi * position * currentF0) + 0.5;
    average += window[i] * window[i];
  }
  average = Math.sqrt(average);
  for (let i = 0; i < n; ++i) window[i] /= average;
  const wave = new Float64Array(fftSize);
  for (let i = 0; i < n; ++i) {
    const safe = Math.min(xLength - 1, Math.max(0, origin + i - hw));
    wave[i] = x[safe] * window[i] + randn.next() * kMySafeGuardMinimum;
  }
  let w1 = 0;
  let w2 = 0;
  for (let i = 0; i < n; ++i) {
    w1 += wave[i];
    w2 += window[i];
  }
  const coef = w1 / w2;
  for (let i = 0; i < n; ++i) wave[i] -= window[i] * coef;

  // GetPowerSpectrum
  const spec = forwardReal(wave, fftSize);
  const power = new Float64Array(half + 1);
  for (let i = 0; i <= half; ++i) power[i] = spec.re[i] * spec.re[i] + spec.im[i] * spec.im[i];
  dcCorrection(power, currentF0, fs, fftSize, power);
  linearSmoothing(power, (currentF0 * 2) / 3, fs, fftSize, power);
  for (let i = 0; i <= half; ++i) power[i] += Math.abs(randn.next()) * kEps;
  smoothingWithRecovery(currentF0, fs, fftSize, q1, power, out);
}

export interface CheapTrickOptions {
  /** Default −0.15. */
  q1?: number;
  /** Default getFFTSizeForCheapTrick(fs). */
  fftSize?: number;
}

/** Spectral envelope (power, bins 0..fftSize/2) at each temporal position; f0 = 0 marks unvoiced frames. */
export function cheapTrick(
  x: Float32Array,
  fs: number,
  temporalPositions: ArrayLike<number>,
  f0: ArrayLike<number>,
  opts: CheapTrickOptions = {},
): Float64Array[] {
  const fftSize = opts.fftSize ?? getFFTSizeForCheapTrick(fs);
  const q1 = opts.q1 ?? -0.15;
  const randn = new Randn();
  const f0Floor = getF0FloorForCheapTrick(fs, fftSize);
  const out: Float64Array[] = [];
  for (let i = 0; i < f0.length; ++i) {
    const currentF0 = f0[i] <= f0Floor ? kDefaultF0 : f0[i];
    const env = new Float64Array(fftSize / 2 + 1);
    cheapTrickGeneralBody(x, fs, currentF0, fftSize, temporalPositions[i], q1, randn, env);
    out.push(env);
  }
  return out;
}
