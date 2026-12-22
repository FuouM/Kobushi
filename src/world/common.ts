/**
 * world/common.ts — helpers shared by the WORLD port (Harvest, CheapTrick,
 * D4C, synthesis): the MATLAB-compatible functions of matlabfunctions.cpp
 * and the spectral utilities of common.cpp.
 *
 * TypeScript port of WORLD by Masanori Morise (https://github.com/mmorise/World).
 * Copyright (c) 2010 M. Morise. All rights reserved.
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted under the modified BSD license reproduced in
 * THIRD_PARTY_NOTICES.md (WORLD section).
 *
 * FFT conventions: WORLD's forward real FFT is X[k] = Σ x[n]·e^{−2πikn/N}
 * (bins 0..N/2) and its inverse real FFT is unnormalised (×N relative to a
 * true inverse); `forwardReal` / `inverseRealUnnormalized` reproduce both.
 */

import { getFFT } from '../fft.ts';

export const kPi = 3.1415926535897932384;
export const kMySafeGuardMinimum = 0.000000000001;
export const kEps = 0.00000000000000022204460492503131;
export const kFloorF0 = 71.0;
export const kCeilF0 = 800.0;
export const kLog2 = 0.69314718055994529;
export const kDefaultF0 = 500.0;
export const kFrequencyInterval = 3000.0;
export const kUpperLimit = 15000.0;
export const kThreshold = 0.85;
export const kFloorF0D4C = 47.0;
export const kSafeGuardD4C = 0.000001;

/** WORLD GetSafeAperiodicity: clamp to [0.001, 1 − 1e-12]. */
export const getSafeAperiodicity = (x: number): number => Math.max(0.001, Math.min(0.999999999999, x));

export const matlabRound = (x: number): number => (x > 0 ? Math.trunc(x + 0.5) : Math.trunc(x - 0.5));

export const getSuitableFFTSize = (sample: number): number => Math.pow(2, Math.trunc(Math.log(sample) / kLog2) + 1);

export function nuttallWindow(n: number): Float64Array {
  const y = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / (n - 1);
    y[i] = 0.355768 - 0.487396 * Math.cos(2 * kPi * t) + 0.144232 * Math.cos(4 * kPi * t) - 0.012604 * Math.cos(6 * kPi * t);
  }
  return y;
}

/** Complex half spectrum (bins 0..size/2). */
export interface HalfSpectrum {
  re: Float64Array;
  im: Float64Array;
}

/** cos/sin(2πk/size) for k ≤ size/2, per size (real-FFT packing twiddles). */
const twiddleCache = new Map<number, { c: Float64Array; s: Float64Array }>();
function twiddles(size: number): { c: Float64Array; s: Float64Array } {
  let t = twiddleCache.get(size);
  if (!t) {
    const h = size / 2;
    t = { c: new Float64Array(h + 1), s: new Float64Array(h + 1) };
    for (let k = 0; k <= h; k++) {
      t.c[k] = Math.cos((2 * Math.PI * k) / size);
      t.s[k] = Math.sin((2 * Math.PI * k) / size);
    }
    twiddleCache.set(size, t);
  }
  return t;
}

/** Interleaved complex work buffer of 2·n doubles, one per size (reused between calls). */
interface Work {
  /** FFT input, 2n values (interleaved or split, see FFT.transformInto). */
  z: Float64Array;
  re: Float64Array;
  im: Float64Array;
}
const workCache = new Map<number, Work>();
function work(n: number): Work {
  let w = workCache.get(n);
  if (!w) {
    w = { z: new Float64Array(2 * n), re: new Float64Array(n), im: new Float64Array(n) };
    workCache.set(n, w);
  }
  return w;
}

/** Allocate a half spectrum (bins 0..size/2). */
export function halfSpectrum(size: number): HalfSpectrum {
  return { re: new Float64Array(size / 2 + 1), im: new Float64Array(size / 2 + 1) };
}

/**
 * WORLD/FFTW r2c: forward transform of `size` real samples (input zero-padded).
 * Computed as one complex FFT of size/2 on the even/odd samples, then unpacked.
 * The even/odd samples as (re, im) pairs are just the input in order, so the
 * packing is a plain copy. Pass `out` to reuse its arrays.
 */
export function forwardReal(x: ArrayLike<number>, size: number, length = Math.min(x.length, size), out?: HalfSpectrum): HalfSpectrum {
  const h = size / 2;
  const { z, re: zr, im: zi } = work(h);
  if (x instanceof Float64Array || x instanceof Float32Array) {
    z.set(length === x.length ? x : x.subarray(0, length));
  } else {
    for (let n = 0; n < length; n++) z[n] = x[n];
  }
  z.fill(0, length);
  getFFT(h).transformInto(z, true, 1, zr, zi);
  const { c, s } = twiddles(size);
  const res = out ?? halfSpectrum(size);
  const re = res.re;
  const im = res.im;
  // Bins 0 and h both read Z[0] (k mod h = 0).
  const z0r = zr[0];
  const z0i = zi[0];
  unpack(z0r, z0i, z0r, z0i, c[0], s[0], re, im, 0);
  for (let k = 1; k < h; k++) unpack(zr[k], zi[k], zr[h - k], zi[h - k], c[k], s[k], re, im, k);
  unpack(z0r, z0i, z0r, z0i, c[h], s[h], re, im, h);
  return res;
}

function unpack(ar: number, ai: number, br: number, bi: number, c: number, s: number, re: Float64Array, im: Float64Array, k: number): void {
  // E = (Z[k] + conj Z[h−k]) / 2, O = (Z[k] − conj Z[h−k]) / (2i)
  const er = (ar + br) / 2;
  const ei = (ai - bi) / 2;
  const or = (ai + bi) / 2;
  const oi = -(ar - br) / 2;
  // X[k] = E + e^{−2πik/size}·O
  re[k] = er + c * or + s * oi;
  im[k] = ei + c * oi - s * or;
}

/**
 * WORLD/FFTW c2r: unnormalised inverse of a Hermitian half spectrum; returns
 * `size` samples (into `out` when given).
 */
export function inverseRealUnnormalized(spec: HalfSpectrum, size: number, out?: Float64Array): Float64Array {
  const h = size / 2;
  const { c, s } = twiddles(size);
  const { z, re: zr, im: zi } = work(h);
  const sre = spec.re;
  const sim = spec.im;
  for (let k = 0; k < h; k++) {
    // Imaginary parts of bins 0 and size/2 are ignored (c2r).
    const xr = sre[k];
    const xi = k === 0 ? 0 : sim[k];
    const yr = sre[h - k];
    const yi = k === 0 ? 0 : -sim[h - k];
    // E = (X[k] + conj X[h−k]) / 2, O = (X[k] − conj X[h−k])·e^{+2πik/size} / 2
    const er = (xr + yr) / 2;
    const ei = (xi + yi) / 2;
    const dr = (xr - yr) / 2;
    const di = (xi - yi) / 2;
    const or = dr * c[k] - di * s[k];
    const oi = dr * s[k] + di * c[k];
    // Z[k] = E + i·O
    z[2 * k] = er - oi;
    z[2 * k + 1] = ei + or;
  }
  getFFT(h).transformInto(z, true, -1, zr, zi);
  // (v · 1/h) · size, as the split-array inverse did it.
  const scale = 1 / h;
  const y = out ?? new Float64Array(size);
  for (let m = 0; m < h; m++) {
    y[2 * m] = zr[m] * scale * size;
    y[2 * m + 1] = zi[m] * scale * size;
  }
  return y;
}

/** MATLAB histc as used by interp1 (1-based bin indices). */
function histc(x: ArrayLike<number>, xLength: number, edges: ArrayLike<number>, edgesLength: number, index: Int32Array): void {
  let count = 1;
  let i = 0;
  for (; i < edgesLength; ++i) {
    index[i] = 1;
    if (edges[i] >= x[0]) break;
  }
  for (; i < edgesLength; ++i) {
    if (edges[i] < x[count]) {
      index[i] = count;
    } else {
      index[i--] = count++;
    }
    if (count === xLength) break;
  }
  count--;
  for (i++; i < edgesLength; ++i) index[i] = count;
}

/** MATLAB interp1 (linear, with extrapolation from the end segments). */
export function interp1(x: ArrayLike<number>, y: ArrayLike<number>, xLength: number, xi: ArrayLike<number>, xiLength: number, yi: Float64Array): void {
  const h = new Float64Array(xLength - 1);
  const k = new Int32Array(xiLength);
  for (let i = 0; i < xLength - 1; ++i) h[i] = x[i + 1] - x[i];
  histc(x, xLength, xi, xiLength, k);
  for (let i = 0; i < xiLength; ++i) {
    const s = (xi[i] - x[k[i] - 1]) / h[k[i] - 1];
    yi[i] = y[k[i] - 1] + s * (y[k[i]] - y[k[i] - 1]);
  }
}

/** interp1 on a uniform grid: x0 + shift·i. */
export function interp1Q(x: number, shift: number, y: ArrayLike<number>, xLength: number, xi: ArrayLike<number>, xiLength: number, yi: Float64Array): void {
  const deltaY = new Float64Array(xLength);
  for (let i = 0; i < xLength - 1; ++i) deltaY[i] = y[i + 1] - y[i];
  deltaY[xLength - 1] = 0;
  for (let i = 0; i < xiLength; ++i) {
    const pos = (xi[i] - x) / shift;
    const base = Math.trunc(pos);
    yi[i] = y[base] + deltaY[base] * (pos - base);
  }
}

const DECIMATE_COEFFS: Record<number, [number[], number[]]> = {
  11: [[2.450743295230728, -2.06794904601978, 0.59574774438332101], [0.0026822508007163792, 0.0080467524021491377]],
  12: [[2.4981398605924205, -2.1368928194784025, 0.62187513816221485], [0.0021097275904709001, 0.0063291827714127002]],
  10: [[2.3936475118069387, -1.9873904075111861, 0.5658879979027055], [0.0034818622251927556, 0.010445586675578267]],
  9: [[2.3236003491759578, -1.8921545617463598, 0.53148928133729068], [0.0046331164041389372, 0.013899349212416812]],
  8: [[2.2357462340187593, -1.7780899984041358, 0.49152555365968692], [0.0063522763407111993, 0.019056829022133598]],
  7: [[2.1225239019534703, -1.6395144861046302, 0.44469707800587366], [0.0090366882681608418, 0.027110064804482525]],
  6: [[1.9715352749512141, -1.4686795689225347, 0.3893908434965701], [0.013469181309343825, 0.040407543928031475]],
  5: [[1.7610939654280557, -1.2554914843859768, 0.3237186507788215], [0.021334858522387423, 0.06400457556716227]],
  4: [[1.4499664446880227, -0.98943497080950582, 0.24578252340690215], [0.036710750339322612, 0.11013225101796784]],
  3: [[0.95039378983237421, -0.67429146741526791, 0.15412211621346475], [0.071221945171178636, 0.21366583551353591]],
  2: [[0.041156734567757189, -0.42599112459189636, 0.041037215479961225], [0.16797464681802227, 0.50392394045406674]],
};

function filterForDecimate(x: Float64Array, r: number, y: Float64Array): void {
  const [a, b] = DECIMATE_COEFFS[r] ?? [
    [0, 0, 0],
    [0, 0],
  ];
  let w0 = 0;
  let w1 = 0;
  let w2 = 0;
  for (let i = 0; i < x.length; ++i) {
    const wt = x[i] + a[0] * w0 + a[1] * w1 + a[2] * w2;
    y[i] = b[0] * wt + b[1] * w0 + b[1] * w1 + b[0] * w2;
    w2 = w1;
    w1 = w0;
    w0 = wt;
  }
}

/** MATLAB decimate (zero-phase IIR low-pass, then keep every r-th sample). */
export function decimate(x: ArrayLike<number>, r: number, y: Float64Array): void {
  const kNFact = 9;
  const L = x.length;
  const n = L + 2 * kNFact;
  const tmp1 = new Float64Array(n);
  const tmp2 = new Float64Array(n);
  for (let i = 0; i < kNFact; ++i) tmp1[i] = 2 * x[0] - x[kNFact - i];
  for (let i = kNFact; i < kNFact + L; ++i) tmp1[i] = x[i - kNFact];
  for (let i = kNFact + L; i < n; ++i) tmp1[i] = 2 * x[L - 1] - x[L - 2 - (i - (kNFact + L))];
  filterForDecimate(tmp1, r, tmp2);
  for (let i = 0; i < n; ++i) tmp1[i] = tmp2[n - i - 1];
  filterForDecimate(tmp1, r, tmp2);
  for (let i = 0; i < n; ++i) tmp1[i] = tmp2[n - i - 1];
  const nout = Math.trunc((L - 1) / r) + 1;
  const nbeg = r - r * nout + L;
  let count = 0;
  for (let i = nbeg; i < L + kNFact; i += r) y[count++] = tmp1[i + kNFact - 1];
}

let smoothSeg = new Float64Array(0);

/**
 * Rectangular smoothing of a power spectrum over `width` Hz (common.cpp
 * LinearSmoothing). `output` may be `input`. Same arithmetic as WORLD's
 * mirror → cumulative sum → two interp1Q lookups, without the temporaries.
 */
export function linearSmoothing(input: ArrayLike<number>, width: number, fs: number, fftSize: number, output: Float64Array): void {
  const boundary = Math.trunc((width * fftSize) / fs) + 1;
  const half = fftSize / 2;
  const len = half + boundary * 2 + 1;
  if (smoothSeg.length < len) smoothSeg = new Float64Array(len);
  const seg = smoothSeg;
  // Cumulative sum of the mirrored spectrum (input reflected at 0 and at half).
  seg[0] = (input[boundary] * fs) / fftSize;
  for (let i = 1; i < boundary; ++i) seg[i] = (input[boundary - i] * fs) / fftSize + seg[i - 1];
  for (let i = Math.max(1, boundary); i < half + boundary; ++i) seg[i] = (input[i - boundary] * fs) / fftSize + seg[i - 1];
  for (let i = half + boundary; i < len; ++i) seg[i] = (input[half - (i - (half + boundary))] * fs) / fftSize + seg[i - 1];
  const origin = (-(boundary - 0.5) * fs) / fftSize;
  const df = fs / fftSize;
  const last = len - 1;
  for (let i = 0; i <= half; ++i) {
    const lowF = (i / fftSize) * fs - width / 2;
    const highF = lowF + width;
    let pos = (lowF - origin) / df;
    let base = Math.trunc(pos);
    const lo = seg[base] + (base < last ? seg[base + 1] - seg[base] : 0) * (pos - base);
    pos = (highF - origin) / df;
    base = Math.trunc(pos);
    const hi = seg[base] + (base < last ? seg[base + 1] - seg[base] : 0) * (pos - base);
    output[i] = (hi - lo) / width;
  }
}

/** Fold the spectrum below f0 back onto itself (common.cpp DCCorrection). */
export function dcCorrection(input: Float64Array, f0: number, fs: number, fftSize: number, output: Float64Array): void {
  const upperLimit = 2 + Math.trunc((f0 * fftSize) / fs);
  const lowAxis = new Float64Array(upperLimit);
  for (let i = 0; i < upperLimit; ++i) lowAxis[i] = (i * fs) / fftSize;
  const upperLimitReplica = upperLimit - 1;
  const replica = new Float64Array(upperLimitReplica);
  interp1Q(f0 - lowAxis[0], -fs / fftSize, input, upperLimit + 1, lowAxis, upperLimitReplica, replica);
  for (let i = 0; i < upperLimitReplica; ++i) output[i] = input[i] + replica[i];
}

/** WORLD's xorshift Gaussian generator (matlabfunctions.cpp randn). */
export class Randn {
  private x = 123456789;
  private y = 362436069;
  private z = 521288629;
  private w = 88675123;

  reseed(): void {
    this.x = 123456789;
    this.y = 362436069;
    this.z = 521288629;
    this.w = 88675123;
  }

  /** One draw: the sum of 12 uniform 28-bit values, minus 6 (12 xorshift128 steps, unrolled on locals). */
  next(): number {
    let x = this.x;
    let y = this.y;
    let z = this.z;
    let w = this.w;
    let tmp = 0;
    for (let i = 0; i < 12; ++i) {
      const t = (x ^ (x << 11)) >>> 0;
      x = y;
      y = z;
      z = w;
      w = (w ^ (w >>> 19) ^ (t ^ (t >>> 8))) >>> 0;
      tmp += w >>> 4;
    }
    this.x = x;
    this.y = y;
    this.z = z;
    this.w = w;
    return tmp / 268435456.0 - 6.0;
  }
}

const cepstrumWorkCache = new Map<number, { seq: Float64Array; spec: HalfSpectrum }>();
function cepstrumWork(size: number): { seq: Float64Array; spec: HalfSpectrum } {
  let w = cepstrumWorkCache.get(size);
  if (!w) cepstrumWorkCache.set(size, (w = { seq: new Float64Array(size), spec: halfSpectrum(size) }));
  return w;
}

/**
 * Minimum-phase spectrum of a log-amplitude spectrum (bins 0..size/2),
 * common.cpp GetMinimumPhaseSpectrum. Pass `out` to reuse its arrays.
 */
export function minimumPhaseSpectrum(logSpectrum: Float64Array, size: number, out?: HalfSpectrum): HalfSpectrum {
  const half = size / 2;
  const { seq, spec } = cepstrumWork(size);
  // Real cepstrum of the mirrored log spectrum: real and even, so its transform is real.
  for (let i = 0; i <= half; i++) seq[i] = logSpectrum[i];
  for (let i = half + 1; i < size; i++) seq[i] = logSpectrum[size - i];
  forwardReal(seq, size, size, spec);
  // Folded to the causal side (still real), and back.
  seq[0] = spec.re[0];
  for (let i = 1; i < half; ++i) seq[i] = spec.re[i] * 2;
  seq[half] = spec.re[half];
  const { re, im } = forwardReal(seq, size, half + 1, spec);
  const res = out ?? halfSpectrum(size);
  for (let i = 0; i <= half; ++i) {
    const mag = Math.exp(re[i] / size);
    const ph = im[i] / size;
    res.re[i] = mag * Math.cos(ph);
    res.im[i] = mag * Math.sin(ph);
  }
  return res;
}

/** Fast FIR filtering by FFT (matlabfunctions.cpp fast_fftfilt): returns `fftSize` samples. */
export function fastFftFilter(x: ArrayLike<number>, h: ArrayLike<number>, fftSize: number): Float64Array {
  const X = forwardReal(Array.from(x, (v) => v / fftSize), fftSize);
  const H = forwardReal(Array.from(h, (v) => v / fftSize), fftSize);
  const half = fftSize / 2;
  const Y: HalfSpectrum = { re: new Float64Array(half + 1), im: new Float64Array(half + 1) };
  for (let i = 0; i <= half; i++) {
    Y.re[i] = X.re[i] * H.re[i] - X.im[i] * H.im[i];
    Y.im[i] = X.re[i] * H.im[i] + X.im[i] * H.re[i];
  }
  return inverseRealUnnormalized(Y, fftSize);
}
