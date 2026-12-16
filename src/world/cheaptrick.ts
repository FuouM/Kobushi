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
  halfSpectrum,
  type HalfSpectrum,
} from './common.ts';

export function getFFTSizeForCheapTrick(fs: number, f0Floor = kFloorF0): number {
  return Math.pow(2, 1 + Math.trunc(Math.log((3 * fs) / f0Floor + 1) / kLog2));
}

function getF0FloorForCheapTrick(fs: number, fftSize: number): number {
  return (3 * fs) / (fftSize - 3);
}

/** Per-run caches and work buffers (lifters and window depend only on f0, which repeats a lot). */
class CheapTrickWork {
  readonly half: number;
  readonly wave: Float64Array;
  readonly spec: HalfSpectrum;
  readonly power: Float64Array;
  readonly cep: Float64Array;
  private lifterF0 = NaN;
  private lifterQ1 = NaN;
  readonly lifter: Float64Array;
  private windowF0 = NaN;
  window = new Float64Array(0);

  readonly fftSize: number;
  readonly compensation: Float64Array;

  constructor(fftSize: number) {
    this.fftSize = fftSize;
    this.half = fftSize / 2;
    this.compensation = new Float64Array(this.half + 1);
    this.wave = new Float64Array(fftSize);
    this.spec = halfSpectrum(fftSize);
    this.power = new Float64Array(this.half + 1);
    this.cep = new Float64Array(fftSize);
    this.lifter = new Float64Array(this.half + 1);
  }

  /** WORLD's smoothing (in `lifter`) and compensation lifters for this f0 and q1. */
  lifters(f0: number, fs: number, q1: number): void {
    if (f0 !== this.lifterF0 || q1 !== this.lifterQ1) {
      this.lifterF0 = f0;
      this.lifterQ1 = q1;
      const l = this.lifter;
      const c = this.compensation;
      l[0] = 1;
      c[0] = 1 - 2 * q1 + 2 * q1;
      for (let i = 1; i <= this.half; ++i) {
        const quefrency = i / fs;
        l[i] = Math.sin(kPi * f0 * quefrency) / (kPi * f0 * quefrency);
        c[i] = 1 - 2 * q1 + 2 * q1 * Math.cos(2 * kPi * quefrency * f0);
      }
    }
  }

  /** The normalised F0-adaptive Hann window (3 periods). */
  hann(f0: number, fs: number, hw: number): Float64Array {
    if (f0 !== this.windowF0) {
      this.windowF0 = f0;
      const n = hw * 2 + 1;
      const window = new Float64Array(n);
      let average = 0;
      for (let i = 0; i < n; ++i) {
        const position = (i - hw) / 1.5 / fs;
        window[i] = 0.5 * Math.cos(kPi * position * f0) + 0.5;
        average += window[i] * window[i];
      }
      average = Math.sqrt(average);
      for (let i = 0; i < n; ++i) window[i] /= average;
      this.window = window;
    }
    return this.window;
  }
}

function smoothingWithRecovery(f0: number, fs: number, fftSize: number, q1: number, power: Float64Array, out: Float64Array, w: CheapTrickWork): void {
  const half = fftSize / 2;
  w.lifters(f0, fs, q1);
  const lifter = w.lifter;
  const comp = w.compensation;
  const wave = w.wave;
  for (let i = 0; i <= half; ++i) wave[i] = Math.log(power[i]);
  for (let i = 1; i < half; ++i) wave[fftSize - i] = wave[i];
  const spec = forwardReal(wave, fftSize, fftSize, w.spec);
  for (let i = 0; i <= half; ++i) {
    spec.re[i] = (spec.re[i] * lifter[i] * comp[i]) / fftSize;
    spec.im[i] = 0;
  }
  const cep = inverseRealUnnormalized(spec, fftSize, w.cep);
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
  w: CheapTrickWork,
): void {
  const xLength = x.length;
  const half = fftSize / 2;
  // GetWindowedWaveform
  const hw = matlabRound((1.5 * fs) / currentF0);
  const n = hw * 2 + 1;
  const window = w.hann(currentF0, fs, hw);
  const origin = matlabRound(currentPosition * fs + 0.001);
  const wave = w.wave;
  wave.fill(0);
  let w1 = 0;
  let w2 = 0;
  for (let i = 0; i < n; ++i) {
    const safe = Math.min(xLength - 1, Math.max(0, origin + i - hw));
    const v = x[safe] * window[i] + randn.next() * kMySafeGuardMinimum;
    wave[i] = v;
    w1 += v;
    w2 += window[i];
  }
  const coef = w1 / w2;
  for (let i = 0; i < n; ++i) wave[i] -= window[i] * coef;

  // GetPowerSpectrum
  const spec = forwardReal(wave, fftSize, fftSize, w.spec);
  const power = w.power;
  for (let i = 0; i <= half; ++i) power[i] = spec.re[i] * spec.re[i] + spec.im[i] * spec.im[i];
  dcCorrection(power, currentF0, fs, fftSize, power);
  linearSmoothing(power, (currentF0 * 2) / 3, fs, fftSize, power);
  for (let i = 0; i <= half; ++i) power[i] += Math.abs(randn.next()) * kEps;
  smoothingWithRecovery(currentF0, fs, fftSize, q1, power, out, w);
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
  const work = new CheapTrickWork(fftSize);
  for (let i = 0; i < f0.length; ++i) {
    const currentF0 = f0[i] <= f0Floor ? kDefaultF0 : f0[i];
    const env = new Float64Array(fftSize / 2 + 1);
    cheapTrickGeneralBody(x, fs, currentF0, fftSize, temporalPositions[i], q1, randn, env, work);
    out.push(env);
  }
  return out;
}
