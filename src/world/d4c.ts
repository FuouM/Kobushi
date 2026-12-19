/**
 * world/d4c.ts — D4C band-aperiodicity estimator.
 *
 *   M. Morise, "D4C, a band-aperiodicity estimator for high-quality speech
 *   synthesis," Speech Communication 84:57–65, 2016.
 *
 * TypeScript port of d4c.cpp from WORLD by Masanori Morise
 * (https://github.com/mmorise/World). Copyright (c) 2010 M. Morise. Modified
 * BSD licence, reproduced in THIRD_PARTY_NOTICES.md (WORLD section).
 *
 * Per voiced frame: the temporally static group delay (energy centroid of two
 * windows half a period apart over the smoothed power spectrum, minus its own
 * smoothed version) is windowed in 3 kHz bands; the share of the band's
 * group-delay "spectrum" that lies outside its strongest part gives that
 * band's aperiodicity (dB), interpolated over frequency. "Love train" first
 * marks frames whose 100–4000 Hz power share is low as unvoiced.
 */

import {
  dcCorrection,
  forwardReal,
  interp1,
  kFloorF0D4C,
  kFrequencyInterval,
  kLog2,
  kMySafeGuardMinimum,
  kPi,
  kSafeGuardD4C,
  kThreshold,
  kUpperLimit,
  linearSmoothing,
  matlabRound,
  nuttallWindow,
  Randn,
  halfSpectrum,
  type HalfSpectrum,
} from './common.ts';

const HANNING = 1;
const BLACKMAN = 2;

/** The last window of each kind (it depends only on type, ratio and f0, not on position). */
const windowCache = new Map<number, { f0: number; window: Float64Array }>();

function getWindow(fs: number, f0: number, windowType: number, ratio: number, hw: number): Float64Array {
  const key = windowType * 16 + ratio;
  const hit = windowCache.get(key);
  if (hit && hit.f0 === f0 && hit.window.length === hw * 2 + 1) return hit.window;
  const n = hw * 2 + 1;
  const window = new Float64Array(n);
  // Symmetric about hw (p and −p give cos values that match exactly), so compute half.
  for (let i = 0; i <= hw; ++i) {
    const p = (2 * (i - hw)) / ratio / fs;
    window[i] =
      windowType === HANNING
        ? 0.5 * Math.cos(kPi * p * f0) + 0.5
        : 0.42 + 0.5 * Math.cos(kPi * p * f0) + 0.08 * Math.cos(kPi * p * f0 * 2);
    window[n - 1 - i] = window[i];
  }
  windowCache.set(key, { f0, window });
  return window;
}

/** F0-adaptive window (Hann or Blackman, `ratio` periods long), DC removed; written to wave[0..2·half]. */
function getWindowedWaveform(
  x: Float32Array,
  fs: number,
  f0: number,
  position: number,
  windowType: number,
  ratio: number,
  wave: Float64Array,
  randn: Randn,
): void {
  const hw = matlabRound((ratio * fs) / f0 / 2);
  const n = hw * 2 + 1;
  const window = getWindow(fs, f0, windowType, ratio, hw);
  const origin = matlabRound(position * fs + 0.001);
  const last = x.length - 1;
  let w1 = 0;
  let w2 = 0;
  for (let i = 0; i < n; ++i) {
    const safe = Math.min(last, Math.max(0, origin + i - hw));
    const v = x[safe] * window[i] + randn.next() * kSafeGuardD4C;
    wave[i] = v;
    w1 += v;
    w2 += window[i];
  }
  const coef = w1 / w2;
  for (let i = 0; i < n; ++i) wave[i] -= window[i] * coef;
}

/** Per-size work buffers for one D4C frame. */
interface D4CWork {
  wave: Float64Array;
  a: HalfSpectrum;
  b: HalfSpectrum;
  c1: Float64Array;
  c2: Float64Array;
}
const d4cWork = new Map<number, D4CWork>();
function workFor(fftSize: number): D4CWork {
  let w = d4cWork.get(fftSize);
  if (!w) {
    const half = fftSize / 2;
    w = {
      wave: new Float64Array(fftSize),
      a: halfSpectrum(fftSize),
      b: halfSpectrum(fftSize),
      c1: new Float64Array(half + 1),
      c2: new Float64Array(half + 1),
    };
    d4cWork.set(fftSize, w);
  }
  return w;
}

function getCentroid(x: Float32Array, fs: number, f0: number, fftSize: number, position: number, out: Float64Array, randn: Randn): void {
  const half = fftSize / 2;
  const w = workFor(fftSize);
  const wave = w.wave;
  wave.fill(0);
  getWindowedWaveform(x, fs, f0, position, BLACKMAN, 4, wave, randn);
  const m = matlabRound((2 * fs) / f0) * 2;
  let power = 0;
  for (let i = 0; i <= m; ++i) power += wave[i] * wave[i];
  const norm = Math.sqrt(power);
  for (let i = 0; i <= m; ++i) wave[i] /= norm;
  const a = forwardReal(wave, fftSize, fftSize, w.a);
  // wave is zero past m, so only the first m + 1 samples change.
  for (let i = 0; i <= m; ++i) wave[i] *= i + 1;
  const b = forwardReal(wave, fftSize, fftSize, w.b);
  for (let i = 0; i <= half; ++i) out[i] = b.re[i] * a.re[i] + a.im[i] * b.im[i];
}

function getStaticCentroid(x: Float32Array, fs: number, f0: number, fftSize: number, position: number, out: Float64Array, randn: Randn): void {
  const half = fftSize / 2;
  const { c1, c2 } = workFor(fftSize);
  getCentroid(x, fs, f0, fftSize, position - 0.25 / f0, c1, randn);
  getCentroid(x, fs, f0, fftSize, position + 0.25 / f0, c2, randn);
  for (let i = 0; i <= half; ++i) out[i] = c1[i] + c2[i];
  dcCorrection(out, f0, fs, fftSize, out);
}

function getSmoothedPowerSpectrum(x: Float32Array, fs: number, f0: number, fftSize: number, position: number, out: Float64Array, randn: Randn): void {
  const half = fftSize / 2;
  const w = workFor(fftSize);
  const wave = w.wave;
  wave.fill(0);
  getWindowedWaveform(x, fs, f0, position, HANNING, 4, wave, randn);
  const s = forwardReal(wave, fftSize, fftSize, w.a);
  for (let i = 0; i <= half; ++i) out[i] = s.re[i] * s.re[i] + s.im[i] * s.im[i];
  dcCorrection(out, f0, fs, fftSize, out);
  linearSmoothing(out, f0, fs, fftSize, out);
}

function getStaticGroupDelay(centroid: Float64Array, power: Float64Array, fs: number, f0: number, fftSize: number, out: Float64Array): void {
  const half = fftSize / 2;
  for (let i = 0; i <= half; ++i) out[i] = centroid[i] / power[i];
  linearSmoothing(out, f0 / 2, fs, fftSize, out);
  const smoothed = workFor(fftSize).c1;
  linearSmoothing(out, f0, fs, fftSize, smoothed);
  for (let i = 0; i <= half; ++i) out[i] -= smoothed[i];
}

/**
 * Rearrange a[lo..hi] so that a[k] holds the value it would have after an
 * ascending sort, with nothing larger before it and nothing smaller after it.
 */
function selectKth(a: Float64Array, k: number, lo: number, hi: number): void {
  while (hi > lo) {
    // Median of three as pivot.
    const mid = (lo + hi) >>> 1;
    if (a[mid] < a[lo]) swap(a, mid, lo);
    if (a[hi] < a[lo]) swap(a, hi, lo);
    if (a[hi] < a[mid]) swap(a, hi, mid);
    const pivot = a[mid];
    let i = lo;
    let j = hi;
    while (i <= j) {
      while (a[i] < pivot) i++;
      while (a[j] > pivot) j--;
      if (i <= j) {
        swap(a, i, j);
        i++;
        j--;
      }
    }
    if (k <= j) hi = j;
    else if (k >= i) lo = i;
    else return;
  }
}

function swap(a: Float64Array, i: number, j: number): void {
  const t = a[i];
  a[i] = a[j];
  a[j] = t;
}

/**
 * Per 3 kHz band: share of the windowed group delay's power spectrum outside
 * its `boundary + 1` strongest bins, in dB. WORLD sorts the spectrum and reads
 * two cumulative sums; a selection gives the same split in linear time, and
 * the two sums then differ from WORLD's only in summation order (≈1e-15).
 */
function getCoarseAperiodicity(
  groupDelay: Float64Array,
  fs: number,
  fftSize: number,
  count: number,
  window: Float64Array,
  out: Float64Array,
  outOffset: number,
): void {
  const half = fftSize / 2;
  const windowLength = window.length;
  const boundary = matlabRound((fftSize * 8) / windowLength);
  const hw = Math.trunc(windowLength / 2);
  const w = workFor(fftSize);
  const wave = w.wave;
  wave.fill(0);
  const power = w.c2;
  const keep = half - boundary; // bins 0..keep−1 of the sorted spectrum form the numerator
  for (let i = 0; i < count; ++i) {
    const center = Math.trunc((kFrequencyInterval * (i + 1) * fftSize) / fs);
    for (let j = 0; j <= hw * 2; ++j) wave[j] = groupDelay[center - hw + j] * window[j];
    const s = forwardReal(wave, fftSize, hw * 2 + 1, w.a);
    for (let j = 0; j <= half; ++j) power[j] = s.re[j] * s.re[j] + s.im[j] * s.im[j];
    selectKth(power, keep - 1, 0, half);
    let low = 0;
    for (let j = 0; j < keep; ++j) low += power[j];
    let high = 0;
    for (let j = keep; j <= half; ++j) high += power[j];
    out[outOffset + i] = 10 * Math.log10(low / (low + high));
  }
}

const LOVE_TRAIN_FLOOR = 40;

/** The sizes D4C works with at a sample rate: its FFT, the love train's, and the aperiodicity bands with their window. */
export function d4cLayout(fs: number): { fftSize: number; loveTrainFftSize: number; bands: number; window: Float64Array } {
  const fftSize = Math.pow(2, 1 + Math.trunc(Math.log((4 * fs) / kFloorF0D4C + 1) / kLog2));
  return {
    fftSize,
    loveTrainFftSize: Math.pow(2, 1 + Math.trunc(Math.log((3 * fs) / LOVE_TRAIN_FLOOR + 1) / kLog2)),
    bands: Math.trunc(Math.min(kUpperLimit, fs / 2 - kFrequencyInterval) / kFrequencyInterval),
    window: nuttallWindow(Math.trunc((kFrequencyInterval * fftSize) / fs) * 2 + 1),
  };
}

function d4cLoveTrain(x: Float32Array, fs: number, f0: ArrayLike<number>, positions: ArrayLike<number>, randn: Randn): Float64Array {
  const lowestF0 = LOVE_TRAIN_FLOOR;
  const fftSize = d4cLayout(fs).loveTrainFftSize;
  const b0 = Math.ceil((100 * fftSize) / fs);
  const b1 = Math.ceil((4000 * fftSize) / fs);
  const b2 = Math.ceil((7900 * fftSize) / fs);
  const out = new Float64Array(f0.length);
  const wave = new Float64Array(fftSize);
  const power = new Float64Array(fftSize);
  for (let i = 0; i < f0.length; ++i) {
    if (f0[i] === 0) {
      out[i] = 0;
      continue;
    }
    const cf0 = Math.max(f0[i], lowestF0);
    const windowLength = matlabRound((1.5 * fs) / cf0) * 2 + 1;
    getWindowedWaveform(x, fs, cf0, positions[i], BLACKMAN, 3, wave, randn);
    wave.fill(0, windowLength);
    const s = forwardReal(wave, fftSize);
    for (let k = 0; k <= b0; ++k) power[k] = 0;
    for (let k = b0 + 1; k < fftSize / 2 + 1; ++k) power[k] = s.re[k] * s.re[k] + s.im[k] * s.im[k];
    for (let k = b0; k <= b2; ++k) power[k] += power[k - 1];
    out[i] = power[b1] / power[b2];
  }
  return out;
}

export interface D4COptions {
  /** Love-train voicing threshold. Default 0.85. */
  threshold?: number;
}

/** Aperiodicity (linear amplitude ratio, bins 0..fftSize/2) at each temporal position. */
export function d4c(
  x: Float32Array,
  fs: number,
  temporalPositions: ArrayLike<number>,
  f0: ArrayLike<number>,
  fftSize: number,
  opts: D4COptions = {},
): Float64Array[] {
  const threshold = opts.threshold ?? kThreshold;
  const randn = new Randn();
  const half = fftSize / 2;
  const out: Float64Array[] = [];
  for (let i = 0; i < f0.length; ++i) out.push(new Float64Array(half + 1).fill(1 - kMySafeGuardMinimum));

  const { fftSize: fftSizeD4C, bands: count, window } = d4cLayout(fs);

  const ap0 = d4cLoveTrain(x, fs, f0, temporalPositions, randn);

  const coarse = new Float64Array(count + 2);
  coarse[0] = -60;
  coarse[count + 1] = -kMySafeGuardMinimum;
  const coarseAxis = new Float64Array(count + 2);
  for (let i = 0; i <= count; ++i) coarseAxis[i] = i * kFrequencyInterval;
  coarseAxis[count + 1] = fs / 2;
  const axis = new Float64Array(half + 1);
  for (let i = 0; i <= half; ++i) axis[i] = (i * fs) / fftSize;

  const hd = fftSizeD4C / 2;
  const centroid = new Float64Array(hd + 1);
  const power = new Float64Array(hd + 1);
  const groupDelay = new Float64Array(hd + 1);
  for (let i = 0; i < f0.length; ++i) {
    if (f0[i] === 0 || ap0[i] <= threshold) continue;
    const cf0 = Math.max(kFloorF0D4C, f0[i]);
    getStaticCentroid(x, fs, cf0, fftSizeD4C, temporalPositions[i], centroid, randn);
    getSmoothedPowerSpectrum(x, fs, cf0, fftSizeD4C, temporalPositions[i], power, randn);
    getStaticGroupDelay(centroid, power, fs, cf0, fftSizeD4C, groupDelay);
    getCoarseAperiodicity(groupDelay, fs, fftSizeD4C, count, window, coarse, 1);
    for (let k = 1; k <= count; ++k) coarse[k] = Math.min(0, coarse[k] + (cf0 - 100) / 50);
    interp1(coarseAxis, coarse, count + 2, axis, half + 1, out[i]);
    for (let k = 0; k <= half; ++k) out[i][k] = Math.pow(10, out[i][k] / 20);
  }
  return out;
}
