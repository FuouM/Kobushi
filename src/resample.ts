/**
 * resample.ts — band-limited (windowed-sinc) and linear resampling.
 *
 * Windowed-sinc interpolation with a Kaiser window, as in
 *   J. O. Smith and P. Gossett, "A flexible sampling-rate conversion method,"
 *   Proc. IEEE ICASSP 1984, pp. 112–115
 * and the Kaiser window from
 *   J. F. Kaiser, "Nonrecursive digital filter design using the I0-sinh window
 *   function," Proc. IEEE ISCAS 1974, pp. 20–23.
 *
 * When reading faster than the source rate (step > 1) the kernel is widened
 * and its cutoff lowered to 1/step so the output does not alias.
 * The kernel is tabulated (oversampled, linearly interpolated) for speed.
 *
 * Latency: halfWidth/min(1, 1/step) input samples (16 taps → ~0.4 ms at 44.1 kHz).
 */

import { besselI0 } from './fft.ts';

export interface SincOptions {
  /** Zero crossings on each side of the kernel at the cutoff. Default 16. */
  halfWidth?: number;
  /** Kaiser β. Default 8.6 (≈ 90 dB side-lobe rejection). */
  beta?: number;
  /** Cutoff relative to the lower Nyquist, < 1 leaves a transition band. Default 0.94. */
  rolloff?: number;
}

/** Kernel table points per zero crossing. */
export const TABLE_RES = 512;

export interface KernelTable {
  table: Float32Array;
  halfWidth: number;
}

const kernelCache = new Map<string, KernelTable>();

/** The Kaiser-windowed sinc, tabulated from its centre at TABLE_RES points per zero crossing (two points past the last). */
export function getKernel(halfWidth: number, beta: number): KernelTable {
  const key = `${halfWidth}:${beta}`;
  const hit = kernelCache.get(key);
  if (hit) return hit;
  const n = halfWidth * TABLE_RES + 2;
  const table = new Float32Array(n);
  const i0b = besselI0(beta);
  for (let i = 0; i < n; i++) {
    const v = i / TABLE_RES; // distance in zero crossings
    const sinc = v === 0 ? 1 : Math.sin(Math.PI * v) / (Math.PI * v);
    const t = v / halfWidth;
    const win = t >= 1 ? 0 : besselI0(beta * Math.sqrt(1 - t * t)) / i0b;
    table[i] = sinc * win;
  }
  const k = { table, halfWidth };
  kernelCache.set(key, k);
  return k;
}

/** Band-limited value of `input` at fractional position t, cutoff fc (× input Nyquist). */
function sincAt(input: Float32Array, table: Float32Array, halfWidth: number, t: number, fc: number): number {
  const reach = halfWidth / fc; // kernel half-support in input samples
  const kLo = Math.max(0, Math.ceil(t - reach));
  const kHi = Math.min(input.length - 1, Math.floor(t + reach));
  const tableMax = table.length - 2;
  let acc = 0;
  for (let k = kLo; k <= kHi; k++) {
    const v = Math.abs(t - k) * fc * TABLE_RES;
    const vi = Math.floor(v);
    if (vi >= tableMax) continue;
    const frac = v - vi;
    acc += input[k] * (table[vi] + frac * (table[vi + 1] - table[vi]));
  }
  return acc * fc;
}

/**
 * Read `input` at positions t_n = n * step (n = 0..outLength-1) with a
 * band-limited interpolator. step < 1 slows down (lowers pitch when played at
 * the original rate), step > 1 speeds up.
 */
export function resampleByStep(
  input: Float32Array,
  step: number,
  outLength: number,
  opts: SincOptions = {},
): Float32Array {
  const halfWidth = opts.halfWidth ?? 16;
  const { table } = getKernel(halfWidth, opts.beta ?? 8.6);
  const fc = Math.min(1, 1 / step) * (opts.rolloff ?? 0.94);
  const out = new Float32Array(outLength);
  for (let n = 0; n < outLength; n++) out[n] = sincAt(input, table, halfWidth, n * step, fc);
  return out;
}

/**
 * Read `input` at increasing positions `tau[0..outLength-1]` (a time map, see
 * `timeMap`). The cutoff follows the local step tau[n+1] − tau[n], so reading
 * faster than the source rate does not alias.
 */
export function resampleAt(input: Float32Array, tau: Float64Array, outLength: number, opts: SincOptions = {}): Float32Array {
  const halfWidth = opts.halfWidth ?? 16;
  const { table } = getKernel(halfWidth, opts.beta ?? 8.6);
  const rolloff = opts.rolloff ?? 0.94;
  const out = new Float32Array(outLength);
  for (let n = 0; n < outLength; n++) {
    const step = tau[n + 1] - tau[n];
    out[n] = sincAt(input, table, halfWidth, tau[n], Math.min(1, 1 / step) * rolloff);
  }
  return out;
}

/**
 * Time map for a time-varying "stretch by r, read r× faster" pitch shift:
 * tau[n] = Σ_{m<n} ratio[m], n = 0..L (length L + 1). Input sample n lands at
 * position tau[n] of the stretched signal; reading the stretched signal at
 * tau[0..L−1] restores the input timing with every frequency × ratio(n).
 */
export function timeMap(ratio: Float32Array): Float64Array {
  const tau = new Float64Array(ratio.length + 1);
  for (let n = 0; n < ratio.length; n++) tau[n + 1] = tau[n] + ratio[n];
  return tau;
}

/** Input time t (fractional samples) with tau(t) = u; clamps outside [tau[0], tau[L]]. */
export function invertTimeMap(tau: Float64Array, u: number): number {
  const last = tau.length - 1;
  if (u <= tau[0]) return 0;
  if (u >= tau[last]) return last + (u - tau[last]);
  let lo = 0;
  let hi = last;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (tau[mid] <= u) lo = mid;
    else hi = mid;
  }
  return lo + (u - tau[lo]) / (tau[hi] - tau[lo]);
}

/** Sample-rate conversion from `fromRate` to `toRate`. */
export function resampleRate(
  input: Float32Array,
  fromRate: number,
  toRate: number,
  opts: SincOptions = {},
): Float32Array {
  if (fromRate === toRate) return new Float32Array(input);
  const step = fromRate / toRate;
  const outLength = Math.floor(input.length / step);
  return resampleByStep(input, step, outLength, opts);
}

/** Linear-interpolation version of resampleByStep (fast, aliases). */
export function linearResampleByStep(
  input: Float32Array,
  step: number,
  outLength: number,
): Float32Array {
  const out = new Float32Array(outLength);
  const L = input.length;
  for (let n = 0; n < outLength; n++) {
    const t = n * step;
    const i = Math.floor(t);
    const f = t - i;
    const a = i < L ? input[i] : 0;
    const b = i + 1 < L ? input[i + 1] : 0;
    out[n] = a + f * (b - a);
  }
  return out;
}
