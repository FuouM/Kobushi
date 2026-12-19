/**
 * world/synthesis.ts — WORLD waveform synthesis from f0, spectral envelope
 * and aperiodicity.
 *
 *   M. Morise, F. Yokomori and K. Ozawa, "WORLD: a vocoder-based
 *   high-quality speech synthesis system for real-time applications," IEICE
 *   Trans. Inf. Syst. E99-D(7):1877–1884, 2016.
 *
 * TypeScript port of synthesis.cpp from WORLD by Masanori Morise
 * (https://github.com/mmorise/World). Copyright (c) 2010 M. Morise. Modified
 * BSD licence, reproduced in THIRD_PARTY_NOTICES.md (WORLD section).
 *
 * One response per pulse (pulses placed where the integrated f0 phase wraps;
 * 500 Hz pulses in unvoiced regions): a minimum-phase periodic response of
 * envelope·(1 − aperiodicity²) with a fractional-sample delay and its DC
 * removed, plus minimum-phase-filtered noise of envelope·aperiodicity²,
 * overlap-added at the pulse.
 */

import {
  forwardReal,
  getSafeAperiodicity,
  interp1,
  inverseRealUnnormalized,
  kDefaultF0,
  kMySafeGuardMinimum,
  kPi,
  minimumPhaseSpectrum,
  Randn,
  halfSpectrum,
} from './common.ts';

function fftshift(x: Float64Array, n: number, y: Float64Array): void {
  for (let i = 0; i < n / 2; ++i) {
    const a = x[i];
    y[i] = x[i + n / 2];
    y[i + n / 2] = a;
  }
}

export function getDCRemover(fftSize: number): Float64Array {
  const r = new Float64Array(fftSize);
  let dc = 0;
  for (let i = 0; i < fftSize / 2; ++i) {
    r[i] = 0.5 - 0.5 * Math.cos((2 * kPi * (i + 1)) / (1 + fftSize));
    r[fftSize - i - 1] = r[i];
    dc += r[i] * 2;
  }
  for (let i = 0; i < fftSize / 2; ++i) {
    r[i] /= dc;
    r[fftSize - i - 1] = r[i];
  }
  return r;
}

/** The pulses of a synthesis: `count` of them, between samples index[p] and index[p] + 1, `shift` seconds after the first. */
export interface TimeBase {
  count: number;
  locations: Float64Array;
  index: Int32Array;
  shift: Float64Array;
  vuv: Float64Array;
}

export function getTimeBase(f0: ArrayLike<number>, fs: number, framePeriod: number, yLength: number, lowestF0: number): TimeBase {
  const f0Length = f0.length;
  const timeAxis = new Float64Array(yLength);
  for (let i = 0; i < yLength; ++i) timeAxis[i] = i / fs;
  const coarseTime = new Float64Array(f0Length + 1);
  const coarseF0 = new Float64Array(f0Length + 1);
  const coarseVuv = new Float64Array(f0Length + 1);
  for (let i = 0; i < f0Length; ++i) {
    coarseTime[i] = i * framePeriod;
    coarseF0[i] = f0[i] < lowestF0 ? 0 : f0[i];
    coarseVuv[i] = coarseF0[i] === 0 ? 0 : 1;
  }
  coarseTime[f0Length] = f0Length * framePeriod;
  coarseF0[f0Length] = coarseF0[f0Length - 1] * 2 - coarseF0[f0Length - 2];
  coarseVuv[f0Length] = coarseVuv[f0Length - 1] * 2 - coarseVuv[f0Length - 2];
  const f0i = new Float64Array(yLength);
  const vuv = new Float64Array(yLength);
  interp1(coarseTime, coarseF0, f0Length + 1, timeAxis, yLength, f0i);
  interp1(coarseTime, coarseVuv, f0Length + 1, timeAxis, yLength, vuv);
  for (let i = 0; i < yLength; ++i) {
    vuv[i] = vuv[i] > 0.5 ? 1 : 0;
    f0i[i] = vuv[i] === 0 ? kDefaultF0 : f0i[i];
  }

  // GetPulseLocationsForTimeBase
  const locations = new Float64Array(yLength);
  const index = new Int32Array(yLength);
  const shift = new Float64Array(yLength);
  const twoPi = 2 * kPi;
  let total = (twoPi * f0i[0]) / fs;
  let prevWrap = total % twoPi;
  let count = 0;
  for (let i = 1; i < yLength; ++i) {
    total += (twoPi * f0i[i]) / fs;
    const wrap = total % twoPi;
    if (Math.abs(wrap - prevWrap) > kPi) {
      // Pulse between samples i − 1 and i.
      locations[count] = timeAxis[i - 1];
      index[count] = i - 1;
      const y1 = prevWrap - twoPi;
      const y2 = wrap;
      shift[count] = -y1 / (y2 - y1) / fs;
      ++count;
    }
    prevWrap = wrap;
  }
  return { count, locations, index, shift, vuv };
}

/** Synthesise `yLength` samples from WORLD parameters on a `framePeriod` (ms) grid. */
export function worldSynthesis(
  f0: ArrayLike<number>,
  spectrogram: Float64Array[],
  aperiodicity: Float64Array[],
  fftSize: number,
  framePeriod: number,
  fs: number,
  yLength: number,
): Float64Array {
  const randn = new Randn();
  const y = new Float64Array(yLength);
  const half = fftSize / 2;
  const f0Length = f0.length;
  const tb = getTimeBase(f0, fs, framePeriod / 1000, yLength, Math.trunc(fs / fftSize) + 1);
  const dcRemover = getDCRemover(fftSize);
  const fp = framePeriod / 1000;

  const env = new Float64Array(half + 1);
  const ap = new Float64Array(half + 1);
  const logSpec = new Float64Array(half + 1);
  const periodic = new Float64Array(fftSize);
  const aperiodic = new Float64Array(fftSize);
  const noise = new Float64Array(fftSize);
  const mp = halfSpectrum(fftSize);
  const ns = halfSpectrum(fftSize);
  const prod = halfSpectrum(fftSize);
  const response = new Float64Array(fftSize);

  for (let p = 0; p < tb.count; ++p) {
    const noiseSize = tb.index[Math.min(tb.count - 1, p + 1)] - tb.index[p];
    const t = tb.locations[p];
    const currentVuv = tb.vuv[tb.index[p]];

    // GetSpectralEnvelope / GetAperiodicRatio
    const lo = Math.min(f0Length - 1, Math.floor(t / fp));
    const hi = Math.min(f0Length - 1, Math.ceil(t / fp));
    const a = t / fp - lo;
    for (let i = 0; i <= half; ++i) {
      if (lo === hi) {
        env[i] = Math.abs(spectrogram[lo][i]);
        ap[i] = Math.pow(getSafeAperiodicity(aperiodicity[lo][i]), 2);
      } else {
        env[i] = (1 - a) * Math.abs(spectrogram[lo][i]) + a * Math.abs(spectrogram[hi][i]);
        ap[i] = Math.pow((1 - a) * getSafeAperiodicity(aperiodicity[lo][i]) + a * getSafeAperiodicity(aperiodicity[hi][i]), 2);
      }
    }

    // GetPeriodicResponse
    if (currentVuv <= 0.5 || ap[0] > 0.999) {
      periodic.fill(0);
    } else {
      for (let i = 0; i <= half; ++i) logSpec[i] = Math.log(env[i] * (1 - ap[i]) + kMySafeGuardMinimum) / 2;
      minimumPhaseSpectrum(logSpec, fftSize, mp);
      const coefficient = (2 * kPi * tb.shift[p] * fs) / fftSize;
      for (let i = 0; i <= half; ++i) {
        const re = mp.re[i];
        const im = mp.im[i];
        const re2 = Math.cos(coefficient * i);
        const im2 = Math.sqrt(1 - re2 * re2);
        mp.re[i] = re * re2 + im * im2;
        mp.im[i] = im * re2 - re * im2;
      }
      fftshift(inverseRealUnnormalized(mp, fftSize, response), fftSize, periodic);
      // RemoveDCComponent (in place, as in WORLD: the first half is replaced).
      let dc = 0;
      for (let i = half; i < fftSize; ++i) dc += periodic[i];
      for (let i = 0; i < half; ++i) periodic[i] = -dc * dcRemover[i];
      for (let i = half; i < fftSize; ++i) periodic[i] -= dc * dcRemover[i];
    }

    // GetAperiodicResponse
    noise.fill(0);
    let average = 0;
    for (let i = 0; i < noiseSize; ++i) {
      noise[i] = randn.next();
      average += noise[i];
    }
    average /= noiseSize;
    for (let i = 0; i < noiseSize; ++i) noise[i] -= average;
    forwardReal(noise, fftSize, fftSize, ns);
    if (currentVuv !== 0) for (let i = 0; i <= half; ++i) logSpec[i] = Math.log(env[i] * ap[i]) / 2;
    else for (let i = 0; i <= half; ++i) logSpec[i] = Math.log(env[i]) / 2;
    minimumPhaseSpectrum(logSpec, fftSize, mp);
    for (let i = 0; i <= half; ++i) {
      prod.re[i] = mp.re[i] * ns.re[i] - mp.im[i] * ns.im[i];
      prod.im[i] = mp.re[i] * ns.im[i] + mp.im[i] * ns.re[i];
    }
    fftshift(inverseRealUnnormalized(prod, fftSize, response), fftSize, aperiodic);

    const sq = Math.sqrt(noiseSize);
    const offset = tb.index[p] - half + 1;
    const lower = Math.max(0, -offset);
    const upper = Math.min(fftSize, yLength - offset);
    for (let j = lower; j < upper; ++j) y[j + offset] += (periodic[j] * sq + aperiodic[j]) / fftSize;
  }
  return y;
}
