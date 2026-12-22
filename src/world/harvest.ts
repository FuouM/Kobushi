/**
 * world/harvest.ts — Harvest f0 estimator.
 *
 *   M. Morise, "Harvest: A high-performance fundamental frequency estimator
 *   from speech signals," Proc. Interspeech 2017, pp. 2321–2325.
 *
 * TypeScript port of harvest.cpp from WORLD by Masanori Morise
 * (https://github.com/mmorise/World). Copyright (c) 2010 M. Morise. All rights
 * reserved. Redistribution and use in source and binary forms, with or without
 * modification, are permitted under the modified BSD license reproduced in
 * THIRD_PARTY_NOTICES.md (WORLD section).
 *
 * Outline: band-pass the (decimated) signal around 40 bands per octave; in
 * each band, zero crossings, peaks and dips give four interval-based f0
 * estimates whose agreement makes an f0 candidate; candidates are refined by
 * instantaneous frequency over 6 harmonics, unreliable ones dropped, the
 * contour fixed in four steps (rapid changes, short voiced runs, extension
 * along continuity, short gaps) and smoothed by a zero-phase Butterworth.
 */

import type { F0Track } from '../yin.ts';
import {
  decimate,
  forwardReal,
  getSuitableFFTSize,
  interp1,
  inverseRealUnnormalized,
  kCeilF0,
  kFloorF0,
  kLog2,
  kMySafeGuardMinimum,
  kPi,
  matlabRound,
  nuttallWindow,
  halfSpectrum,
  type HalfSpectrum,
} from './common.ts';
import { withArena, type Arena, type Block64 } from '../wasm/signal.ts';

export interface HarvestOptions {
  /** Hz. Default 71 (WORLD kFloorF0). */
  fmin?: number;
  /** Hz. Default 800 (WORLD kCeilF0). */
  fmax?: number;
  /** Frame period, ms. Default 5. */
  framePeriod?: number;
}

interface IntervalSet {
  locations: Float64Array;
  intervals: Float64Array;
  count: number;
}

/** Harvest's working signal: `x` decimated by `r` with its mean removed (yLength samples, zero-padded to fftSize), and its spectrum. */
export function getWaveformAndSpectrum(x: Float32Array, yLength: number, fftSize: number, r: number): { y: Float64Array; spec: HalfSpectrum } {
  const y = new Float64Array(fftSize);
  const xLength = x.length;
  if (r === 1) {
    for (let i = 0; i < xLength; ++i) y[i] = x[i];
  } else {
    const lag = Math.ceil(140 / r) * r;
    const newLength = xLength + lag * 2;
    const newX = new Float64Array(newLength);
    for (let i = 0; i < lag; ++i) newX[i] = x[0];
    for (let i = lag; i < lag + xLength; ++i) newX[i] = x[i - lag];
    for (let i = lag + xLength; i < newLength; ++i) newX[i] = x[xLength - 1];
    const newY = new Float64Array(newLength);
    decimate(newX, r, newY);
    for (let i = 0; i < yLength; ++i) y[i] = newY[lag / r + i];
  }
  let mean = 0;
  for (let i = 0; i < yLength; ++i) mean += y[i];
  mean /= yLength;
  for (let i = 0; i < yLength; ++i) y[i] -= mean;
  for (let i = yLength; i < fftSize; ++i) y[i] = 0;
  return { y, spec: forwardReal(y, fftSize) };
}

/** Work buffers for getFilteredSignal, per FFT size (one band at a time). */
interface FilterWork {
  B: HalfSpectrum;
  prod: HalfSpectrum;
  filtered: Float64Array;
  out: Float64Array;
}
const filterWork = new Map<number, FilterWork>();

/** Band-pass the signal around boundaryF0; the result (valid to yLength) is reused by the next call. */
function getFilteredSignal(boundaryF0: number, fftSize: number, fs: number, ySpec: HalfSpectrum, yLength: number): Float64Array {
  let w = filterWork.get(fftSize);
  if (!w) {
    w = { B: halfSpectrum(fftSize), prod: halfSpectrum(fftSize), filtered: new Float64Array(fftSize), out: new Float64Array(fftSize) };
    filterWork.set(fftSize, w);
  }
  const half = matlabRound((fs / boundaryF0) * 2);
  const bp = nuttallWindow(half * 2 + 1);
  for (let i = -half; i <= half; ++i) bp[i + half] *= Math.cos((2 * kPi * boundaryF0 * i) / fs);
  const B = forwardReal(bp, fftSize, bp.length, w.B);
  const n = fftSize / 2;
  const pr = w.prod.re;
  const pi = w.prod.im;
  const yr = ySpec.re;
  const yi = ySpec.im;
  const br = B.re;
  const bi = B.im;
  for (let i = 0; i <= n; ++i) {
    pr[i] = yr[i] * br[i] - yi[i] * bi[i];
    pi[i] = yr[i] * bi[i] + yi[i] * br[i];
  }
  const filtered = inverseRealUnnormalized(w.prod, fftSize, w.filtered);
  const bias = half + 1;
  const out = w.out;
  out.set(filtered.subarray(bias, bias + yLength));
  return out;
}

let edgeBuf = new Int32Array(0);

function zeroCrossingEngine(s: Float64Array, yLength: number, fs: number): IntervalSet {
  if (edgeBuf.length < yLength) edgeBuf = new Int32Array(yLength);
  const edges = edgeBuf;
  let count = 0;
  for (let i = 0; i < yLength - 1; ++i) if (0 < s[i] && s[i + 1] <= 0) edges[count++] = i + 1;
  const locations = new Float64Array(Math.max(0, count - 1));
  const intervals = new Float64Array(Math.max(0, count - 1));
  if (count < 2) return { locations, intervals, count: 0 };
  let e = edges[0];
  let prev = e - s[e - 1] / (s[e] - s[e - 1]);
  for (let i = 0; i < count - 1; ++i) {
    e = edges[i + 1];
    const fine = e - s[e - 1] / (s[e] - s[e - 1]);
    intervals[i] = fs / (fine - prev);
    locations[i] = (prev + fine) / 2 / fs;
    prev = fine;
  }
  return { locations, intervals, count: count - 1 };
}

function fourZeroCrossings(s: Float64Array, yLength: number, fs: number): IntervalSet[] {
  const negative = zeroCrossingEngine(s, yLength, fs);
  for (let i = 0; i < yLength; ++i) s[i] = -s[i];
  const positive = zeroCrossingEngine(s, yLength, fs);
  for (let i = 0; i < yLength - 1; ++i) s[i] = s[i] - s[i + 1];
  const peak = zeroCrossingEngine(s, yLength - 1, fs);
  for (let i = 0; i < yLength - 1; ++i) s[i] = -s[i];
  const dip = zeroCrossingEngine(s, yLength - 1, fs);
  return [negative, positive, peak, dip];
}

function f0CandidateContour(zc: IntervalSet[], boundaryF0: number, f0Floor: number, f0Ceil: number, tp: Float64Array, out: Float64Array): void {
  const n = tp.length;
  if (zc.some((z) => z.count - 2 <= 0)) {
    out.fill(0);
    return;
  }
  const sets = zc.map((z) => {
    const yi = new Float64Array(n);
    interp1(z.locations, z.intervals, z.count, tp, n, yi);
    return yi;
  });
  const upper = boundaryF0 * 1.1;
  const lower = boundaryF0 * 0.9;
  for (let i = 0; i < n; ++i) {
    const c = (sets[0][i] + sets[1][i] + sets[2][i] + sets[3][i]) / 4;
    out[i] = c > upper || c < lower || c > f0Ceil || c < f0Floor ? 0 : c;
  }
}

/** Per frame, the mean of each run of 10 or more adjacent channels that agree (raw[channel][frame] > 0) -> cands[frame]; returns the most a frame has. */
export function detectOfficialCandidates(raw: Float64Array[], nCh: number, f0Length: number, maxCand: number, cands: Float64Array[]): number {
  let numberOfCandidates = 0;
  const vuv = new Int32Array(nCh);
  const st = new Int32Array(nCh);
  const ed = new Int32Array(nCh);
  for (let i = 0; i < f0Length; ++i) {
    for (let j = 0; j < nCh; ++j) vuv[j] = raw[j][i] > 0 ? 1 : 0;
    vuv[0] = vuv[nCh - 1] = 0;
    let sections = 0;
    for (let j = 1; j < nCh; ++j) {
      const d = vuv[j] - vuv[j - 1];
      if (d === 1) st[sections] = j;
      if (d === -1) ed[sections++] = j;
    }
    let n = 0;
    for (let s = 0; s < sections; ++s) {
      if (ed[s] - st[s] < 10) continue;
      let f = 0;
      for (let j = st[s]; j < ed[s]; ++j) f += raw[j][i];
      cands[i][n++] = f / (ed[s] - st[s]);
    }
    for (let k = n; k < maxCand; ++k) cands[i][k] = 0;
    numberOfCandidates = Math.max(numberOfCandidates, n);
  }
  return numberOfCandidates;
}

/** Copy each frame's `n` candidates to the three frames either side (7·n per frame afterwards). */
export function overlapCandidates(f0Length: number, n: number, cands: Float64Array[]): void {
  const N = 3;
  for (let i = 1; i <= N; ++i) {
    for (let j = 0; j < n; ++j) {
      for (let k = i; k < f0Length; ++k) cands[k][j + n * i] = cands[k - i][j];
      for (let k = 0; k < f0Length - i; ++k) cands[k][j + n * (i + N)] = cands[k + i][j];
    }
  }
}

/** cos/sin(2πk/n) for k < n, per n (refinedF0's DFT kernels and window phases). */
const unitCircle = new Map<number, { c: Float64Array; s: Float64Array }>();
function circle(n: number): { c: Float64Array; s: Float64Array } {
  let t = unitCircle.get(n);
  if (!t) {
    t = { c: new Float64Array(n), s: new Float64Array(n) };
    for (let k = 0; k < n; k++) {
      t.c[k] = Math.cos((2 * kPi * k) / n);
      t.s[k] = Math.sin((2 * kPi * k) / n);
    }
    unitCircle.set(n, t);
  }
  return t;
}

/** What refinedF0 keeps in kernel memory over the candidates of one signal. */
interface RefineWork {
  m: Arena;
  /** The windowed frame and its derivative-windowed twin. */
  a: Block64;
  b: Block64;
  out: Block64;
  /** (cos, sin)(2πj/N) for j < N, for the largest frame FFT size N; smaller sizes read it with a stride. */
  tw: Block64;
  size: number;
}

function refineWork(m: Arena, fs: number, lowestF0: number): RefineWork {
  const longest = refineLength(fs, lowestF0);
  const size = refineSize(longest);
  const { c, s } = circle(size);
  const tw = m.f64(2 * size);
  for (let j = 0; j < size; j++) {
    tw.data[2 * j] = c[j];
    tw.data[2 * j + 1] = s[j];
  }
  return { m, a: m.f64(longest), b: m.f64(longest), out: m.f64(4), tw, size };
}

/** Frame length for a candidate: 3 periods, odd. */
const refineLength = (fs: number, f0: number) => Math.trunc((1.5 * fs) / f0 + 1) * 2 + 1;
/** WORLD's FFT size for a frame of that length. */
const refineSize = (length: number) => Math.trunc(Math.pow(2, 2 + Math.trunc(Math.log(length) / kLog2)));

/**
 * Instantaneous-frequency refinement of one candidate (harvest.cpp
 * GetRefinedF0). WORLD takes two FFTs of the windowed frame and reads only the
 * ≤ 6 bins at the harmonics; this evaluates those bins directly as DFT sums
 * (exact twiddles from a table), which is the same quantity with different
 * rounding (≈1e-13 relative) and ~20× less work. The Blackman window's phase is
 * split as cos(φ0 + 2πi/L) so it needs no per-sample Math.cos.
 */
function refinedF0(w: RefineWork, y: Float64Array, yLength: number, fs: number, position: number, f0: number, f0Floor: number, f0Ceil: number): [number, number] {
  if (f0 <= 0) return [0, 0];
  const baseLength = refineLength(fs, f0);
  const halfLen = (baseLength - 1) / 2;
  const windowLengthInTime = baseLength / fs;
  const fftSize = refineSize(baseLength);
  const basicIndex = matlabRound((position - halfLen / fs) * fs + 0.001);
  const a = w.a.data;
  const b = w.b.data;
  // Main window w[i] = 0.42 + 0.5·cos θi + 0.08·cos 2θi, θi = 2π((basicIndex + i − 1)/fs − position)/W.
  const phi0 = (2 * kPi * ((basicIndex - 1) / fs - position)) / windowLengthInTime;
  const cp = Math.cos(phi0);
  const sp = Math.sin(phi0);
  const win = circle(baseLength);
  // Keep the main window in b for the difference below.
  for (let i = 0; i < baseLength; ++i) {
    const c = cp * win.c[i] - sp * win.s[i];
    b[i] = 0.42 + 0.5 * c + 0.08 * (2 * c * c - 1);
  }
  // a = x·w, b = x·(−dw/di) (central differences, one-sided at the ends).
  let prev = b[0];
  for (let i = 0; i < baseLength; ++i) {
    const v = y[Math.max(0, Math.min(yLength - 1, basicIndex + i - 1))];
    const cur = b[i];
    const d = i === 0 ? -b[1] / 2 : i === baseLength - 1 ? prev / 2 : -(b[i + 1] - prev) / 2;
    a[i] = v * cur;
    b[i] = v * d;
    prev = cur;
  }
  const stride = w.size / fftSize;
  const mask = w.size - 1;
  const bin = w.out.data;
  const nh = Math.min(Math.trunc(fs / 2 / f0), 6);
  let num = 0;
  let den = 0;
  let score = 0;
  for (let h = 0; h < nh; ++h) {
    const idx = matlabRound(((f0 * fftSize) / fs) * (h + 1));
    // M = Σ a[i]·e^{−2πi·idx·i/N}, D likewise for b.
    w.m.bin(w.out, w.a, w.b, w.tw, baseLength, idx * stride, mask);
    const mr = bin[0];
    const mi = -bin[1];
    const dr = bin[2];
    const di = -bin[3];
    const power = mr * mr + mi * mi;
    const numI = mr * di - mi * dr;
    const inst = power === 0 ? 0 : (idx * fs) / fftSize + ((numI / power) * fs) / 2 / kPi;
    const amp = Math.sqrt(power);
    num += amp * inst;
    den += amp * (h + 1);
    score += Math.abs((inst / (h + 1) - f0) / f0);
  }
  const refined = num / (den + kMySafeGuardMinimum);
  const sc = 1 / (score / nh + kMySafeGuardMinimum);
  if (refined < f0Floor || refined > f0Ceil || sc < 2.5) return [0, 0];
  return [refined, sc];
}

function selectBestF0(reference: number, cands: Float64Array, n: number, allowedRange: number): [number, number] {
  let best = 0;
  let bestError = allowedRange;
  for (let i = 0; i < n; ++i) {
    const e = Math.abs(reference - cands[i]) / reference;
    if (e > bestError) continue;
    best = cands[i];
    bestError = e;
  }
  return [best, bestError];
}

/** Zero the refined candidates that neither neighbouring frame continues within 5 %. */
export function removeUnreliable(f0Length: number, n: number, cands: Float64Array[], scores: Float64Array[]): void {
  const tmp = cands.map((c) => c.slice());
  for (let i = 1; i < f0Length - 1; ++i) {
    for (let j = 0; j < n; ++j) {
      const ref = cands[i][j];
      if (ref === 0) continue;
      const e1 = selectBestF0(ref, tmp[i + 1], n, 1)[1];
      const e2 = selectBestF0(ref, tmp[i - 1], n, 1)[1];
      if (Math.min(e1, e2) <= 0.05) continue;
      cands[i][j] = 0;
      scores[i][j] = 0;
    }
  }
}

function boundaryList(f0: ArrayLike<number>, f0Length: number): number[] {
  const out: number[] = [];
  const vuv = new Int32Array(f0Length);
  for (let i = 0; i < f0Length; ++i) vuv[i] = f0[i] > 0 ? 1 : 0;
  vuv[0] = vuv[f0Length - 1] = 0;
  for (let i = 1; i < f0Length; ++i) {
    if (vuv[i] - vuv[i - 1] !== 0) out.push(i - (out.length % 2));
  }
  return out;
}

function multiChannelF0(f0: Float64Array, f0Length: number, bl: number[]): Float64Array[] {
  const out: Float64Array[] = [];
  for (let i = 0; i < bl.length / 2; ++i) {
    const c = new Float64Array(f0Length);
    for (let j = bl[i * 2]; j <= bl[i * 2 + 1]; ++j) c[j] = f0[j];
    out.push(c);
  }
  return out;
}

function extendF0(origin: number, lastPoint: number, shift: number, cands: Float64Array[], n: number, allowedRange: number, ext: Float64Array): number {
  const threshold = 4;
  let tmpF0 = ext[origin];
  let shiftedOrigin = origin;
  const distance = Math.abs(lastPoint - origin);
  let count = 0;
  for (let i = 0; i <= distance; ++i) {
    const idx = origin + shift * i + shift;
    ext[idx] = selectBestF0(tmpF0, cands[idx], n, allowedRange)[0];
    if (ext[idx] === 0) {
      count++;
    } else {
      tmpF0 = ext[idx];
      count = 0;
      shiftedOrigin = idx;
    }
    if (count === threshold) break;
  }
  return shiftedOrigin;
}

function searchScore(f0: number, cands: Float64Array, scores: Float64Array, n: number): number {
  let s = 0;
  for (let i = 0; i < n; ++i) if (f0 === cands[i] && s < scores[i]) s = scores[i];
  return s;
}

function fixStep3(f0Step2: Float64Array, f0Length: number, n: number, cands: Float64Array[], allowedRange: number, scores: Float64Array[]): Float64Array {
  const out = f0Step2.slice();
  const bl = boundaryList(f0Step2, f0Length);
  const sections = bl.length / 2;
  const channels = multiChannelF0(f0Step2, f0Length, bl);
  // Extend(): extend each section both ways along candidate continuity.
  const threshold = 100;
  for (let i = 0; i < sections; ++i) {
    const ed = extendF0(bl[i * 2 + 1], Math.min(f0Length - 2, bl[i * 2 + 1] + threshold), 1, cands, n, allowedRange, channels[i]);
    const st = extendF0(bl[i * 2], Math.max(1, bl[i * 2] - threshold), -1, cands, n, allowedRange, channels[i]);
    bl[i * 2 + 1] = ed;
    bl[i * 2] = st;
  }
  // ExtendSub(): keep sections long enough for their mean f0 (in place, like the C swap).
  let count = 0;
  let meanF0 = 0;
  for (let i = 0; i < sections; ++i) {
    const st = bl[i * 2];
    const ed = bl[i * 2 + 1];
    for (let j = st; j < ed; ++j) meanF0 += channels[i][j];
    meanF0 /= ed - st;
    if (2200 / meanF0 < ed - st) {
      [channels[count], channels[i]] = [channels[i], channels[count]];
      [bl[count * 2], bl[i * 2]] = [bl[i * 2], bl[count * 2]];
      [bl[count * 2 + 1], bl[i * 2 + 1]] = [bl[i * 2 + 1], bl[count * 2 + 1]];
      count++;
    }
  }
  if (count === 0) return out;
  // MergeF0().
  const order = Array.from({ length: count }, (_, i) => i);
  for (let i = 1; i < count; ++i) {
    for (let j = i - 1; j >= 0; --j) {
      if (bl[order[j] * 2] > bl[order[i] * 2]) [order[i], order[j]] = [order[j], order[i]];
      else break;
    }
  }
  for (let i = 0; i < f0Length; ++i) out[i] = channels[0][i];
  for (let i = 1; i < count; ++i) {
    const o = order[i];
    if (bl[o * 2] - bl[1] > 0) {
      for (let j = bl[o * 2]; j <= bl[o * 2 + 1]; ++j) out[j] = channels[o][j];
      bl[0] = bl[o * 2];
      bl[1] = bl[o * 2 + 1];
    } else {
      const [st1, ed1, st2, ed2] = [bl[0], bl[1], bl[o * 2], bl[o * 2 + 1]];
      if (st1 <= st2 && ed1 >= ed2) {
        bl[1] = ed1;
        continue;
      }
      let s1 = 0;
      let s2 = 0;
      for (let k = st2; k <= ed1; ++k) {
        s1 += searchScore(out[k], cands[k], scores[k], n);
        s2 += searchScore(channels[o][k], cands[k], scores[k], n);
      }
      if (s1 > s2) for (let k = ed1; k <= ed2; ++k) out[k] = channels[o][k];
      else for (let k = st2; k <= ed2; ++k) out[k] = channels[o][k];
      bl[1] = ed2;
    }
  }
  return out;
}

/** The contour from the refined candidates and their scores (Harvest's four fixing steps). */
export function fixF0Contour(cands: Float64Array[], scores: Float64Array[], f0Length: number, n: number): Float64Array {
  // SearchF0Base.
  const base = new Float64Array(f0Length);
  for (let i = 0; i < f0Length; ++i) {
    let best = 0;
    for (let j = 0; j < n; ++j) {
      if (scores[i][j] > best) {
        base[i] = cands[i][j];
        best = scores[i][j];
      }
    }
  }
  // Step 1: rapid changes → 0.
  const step1 = new Float64Array(f0Length);
  const allowed1 = 0.008;
  for (let i = 2; i < f0Length; ++i) {
    if (base[i] === 0) continue;
    const ref = base[i - 1] * 2 - base[i - 2];
    step1[i] = Math.abs((base[i] - ref) / ref) > allowed1 && Math.abs(base[i] - base[i - 1]) / base[i - 1] > allowed1 ? 0 : base[i];
  }
  // Step 2: short voiced runs removed.
  const step2 = step1.slice();
  const bl2 = boundaryList(step1, f0Length);
  for (let i = 0; i < bl2.length / 2; ++i) {
    if (bl2[i * 2 + 1] - bl2[i * 2] >= 6) continue;
    for (let j = bl2[i * 2]; j <= bl2[i * 2 + 1]; ++j) step2[j] = 0;
  }
  // Step 3: extension along continuity.
  const step3 = fixStep3(step2, f0Length, n, cands, 0.18, scores);
  // Step 4: short unvoiced gaps filled by a line.
  const step4 = step3.slice();
  const bl4 = boundaryList(step3, f0Length);
  for (let i = 0; i < bl4.length / 2 - 1; ++i) {
    const distance = bl4[(i + 1) * 2] - bl4[i * 2 + 1] - 1;
    if (distance >= 9) continue;
    const t0 = step3[bl4[i * 2 + 1]] + 1;
    const t1 = step3[bl4[(i + 1) * 2]] - 1;
    const coef = (t1 - t0) / (distance + 1);
    let c = 1;
    for (let j = bl4[i * 2 + 1] + 1; j <= bl4[(i + 1) * 2] - 1; ++j) step4[j] = t0 + coef * c++;
  }
  return step4;
}

/** Zero-phase Butterworth smoothing of each voiced section. */
export function smoothF0Contour(f0: Float64Array, f0Length: number): Float64Array {
  const b = [0.0078202080334971724, 0.015640416066994345];
  const a = [1.7347257688092754, -0.76600660094326412];
  const lag = 300;
  const n = f0Length + lag * 2;
  const contour = new Float64Array(n);
  contour.set(f0, lag);
  const smoothed = new Float64Array(f0Length);
  const bl = boundaryList(contour, n);
  const channels = multiChannelF0(contour, n, bl);
  const tmp = new Float64Array(n);
  for (let s = 0; s < bl.length / 2; ++s) {
    const x = channels[s];
    const st = bl[s * 2];
    const ed = bl[s * 2 + 1];
    for (let i = 0; i < st; ++i) x[i] = x[st];
    for (let i = ed + 1; i < n; ++i) x[i] = x[ed];
    let w0 = 0;
    let w1 = 0;
    for (let i = 0; i < n; ++i) {
      const wt = x[i] + a[0] * w0 + a[1] * w1;
      tmp[n - i - 1] = b[0] * wt + b[1] * w0 + b[0] * w1;
      w1 = w0;
      w0 = wt;
    }
    w0 = w1 = 0;
    for (let i = 0; i < n; ++i) {
      const wt = tmp[i] + a[0] * w0 + a[1] * w1;
      contour[n - i - 1] = b[0] * wt + b[1] * w0 + b[0] * w1;
      w1 = w0;
      w0 = wt;
    }
    for (let j = st; j <= ed; ++j) smoothed[j - lag] = contour[j];
  }
  return smoothed;
}

function harvestGeneralBody(x: Float32Array, fs: number, framePeriod: number, f0Floor: number, f0Ceil: number, channelsInOctave: number, speed: number): Float64Array {
  const adjFloor = f0Floor * 0.9;
  const adjCeil = f0Ceil * 1.1;
  const nCh = 1 + Math.trunc((Math.log(adjCeil / adjFloor) / kLog2) * channelsInOctave);
  const boundaries = Array.from({ length: nCh }, (_, i) => adjFloor * Math.pow(2, (i + 1) / channelsInOctave));
  const r = Math.max(Math.min(speed, 12), 1);
  const yLength = Math.ceil(x.length / r);
  const actualFs = fs / r;
  const fftSize = getSuitableFFTSize(yLength + 5 + 2 * Math.trunc((2 * actualFs) / boundaries[0]));
  const { y, spec } = getWaveformAndSpectrum(x, yLength, fftSize, r);
  const f0Length = Math.trunc((1000 * x.length) / fs / framePeriod) + 1;
  const tp = new Float64Array(f0Length);
  for (let i = 0; i < f0Length; ++i) tp[i] = (i * framePeriod) / 1000;

  const overlap = 7;
  const maxCand = matlabRound(nCh / 10) * overlap;
  const raw = boundaries.map((bf) => {
    const filtered = getFilteredSignal(bf, fftSize, actualFs, spec, yLength);
    const zc = fourZeroCrossings(filtered, yLength, actualFs);
    const out = new Float64Array(f0Length);
    f0CandidateContour(zc, bf, f0Floor, f0Ceil, tp, out);
    return out;
  });
  const cands = Array.from({ length: f0Length }, () => new Float64Array(maxCand));
  const n = detectOfficialCandidates(raw, nCh, f0Length, maxCand, cands) * overlap;
  overlapCandidates(f0Length, n / overlap, cands);

  const scores = Array.from({ length: f0Length }, () => new Float64Array(maxCand));
  withArena((m) => {
    let lowest = Infinity;
    for (const c of cands) for (let j = 0; j < n; ++j) if (c[j] > 0 && c[j] < lowest) lowest = c[j];
    if (lowest === Infinity) return;
    const w = refineWork(m, actualFs, lowest);
    for (let i = 0; i < f0Length; i++) {
      for (let j = 0; j < n; ++j) {
        const [f, s] = refinedF0(w, y, yLength, actualFs, tp[i], cands[i][j], f0Floor, f0Ceil);
        cands[i][j] = f;
        scores[i][j] = s;
      }
    }
  });
  removeUnreliable(f0Length, n, cands, scores);
  return smoothF0Contour(fixF0Contour(cands, scores, f0Length, n), f0Length);
}

/** Harvest over a whole signal; frame i is at i·framePeriod ms (f0 = 0 where unvoiced). */
export function harvestRaw(x: Float32Array, fs: number, opts: HarvestOptions = {}): { f0: Float64Array; framePeriod: number } {
  const f0Floor = opts.fmin ?? kFloorF0;
  const f0Ceil = opts.fmax ?? kCeilF0;
  const framePeriod = opts.framePeriod ?? 5;
  const speed = matlabRound(fs / 8000);
  const channelsInOctave = 40;
  if (framePeriod === 1) return { f0: harvestGeneralBody(x, fs, 1, f0Floor, f0Ceil, channelsInOctave, speed), framePeriod };
  const basic = harvestGeneralBody(x, fs, 1, f0Floor, f0Ceil, channelsInOctave, speed);
  const f0Length = Math.trunc((1000 * x.length) / fs / framePeriod) + 1;
  const f0 = new Float64Array(f0Length);
  for (let i = 0; i < f0Length; ++i) f0[i] = basic[Math.min(basic.length - 1, matlabRound(i * framePeriod))];
  return { f0, framePeriod };
}

/** Harvest as an F0Track (unvoiced frames keep the nearest voiced f0, `voiced` = 0). */
export function harvest(x: Float32Array, sampleRate: number, opts: HarvestOptions = {}): F0Track {
  const { f0: raw, framePeriod } = harvestRaw(x, sampleRate, opts);
  const n = raw.length;
  const f0 = new Float32Array(n);
  const voiced = new Uint8Array(n);
  const aperiodicity = new Float32Array(n);
  let last = 0;
  for (let i = 0; i < n; i++) {
    voiced[i] = raw[i] > 0 ? 1 : 0;
    if (voiced[i]) last = raw[i];
    f0[i] = voiced[i] ? raw[i] : last;
    aperiodicity[i] = voiced[i] ? 0 : 1;
  }
  return { f0, voiced, aperiodicity, hop: (framePeriod / 1000) * sampleRate, sampleRate };
}
