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
import { withArena, type Arena, type Block32, type Block64 } from './wasm/signal.ts';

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

/** Positions interpolated per kernel call. */
const CHUNK = 4096;

/**
 * Band-limited reads of one signal at arbitrary positions, for callers that
 * read it many times: the signal and the kernel table are loaded once.
 * Fill `tau.data` with up to `capacity` + 1 positions and call `read`.
 */
export class SincReader {
  readonly tau: Block64;
  readonly out: Block32;
  private readonly arena: Arena;
  private readonly x: Block32;
  private readonly table: Block32;
  private readonly halfWidth: number;
  private readonly rolloff: number;

  constructor(arena: Arena, input: Float32Array, capacity: number, opts: SincOptions = {}) {
    this.arena = arena;
    this.halfWidth = opts.halfWidth ?? 16;
    this.rolloff = opts.rolloff ?? 0.94;
    this.x = arena.f32(input);
    this.table = arena.f32(getKernel(this.halfWidth, opts.beta ?? 8.6).table);
    this.tau = arena.f64(capacity + 1);
    this.out = arena.f32(capacity);
  }

  /**
   * out.data[i] = x(tau.data[i]) for i < n. With `step` the cutoff suits a
   * constant reading speed; without, it follows tau[i + 1] − tau[i] (so
   * tau.data[n] must be set).
   */
  read(n: number, step?: number): void {
    const fc = step === undefined ? 0 : Math.min(1, 1 / step) * this.rolloff;
    this.arena.sinc(this.out, this.x, this.table, this.tau, n, this.halfWidth, fc, this.rolloff, TABLE_RES);
  }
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
  return withArena((a) => {
    const rd = new SincReader(a, input, Math.min(CHUNK, outLength), opts);
    const out = new Float32Array(outLength);
    for (let s = 0; s < outLength; s += CHUNK) {
      const n = Math.min(CHUNK, outLength - s);
      const tau = rd.tau.data;
      for (let i = 0; i < n; i++) tau[i] = (s + i) * step;
      rd.read(n, step);
      out.set(rd.out.data.subarray(0, n), s);
    }
    return out;
  });
}

/**
 * Read `input` at increasing positions `tau[0..outLength-1]` (a time map, see
 * `timeMap`; tau[outLength] is read too). The cutoff follows the local step
 * tau[n+1] − tau[n], so reading faster than the source rate does not alias.
 */
export function resampleAt(input: Float32Array, tau: Float64Array, outLength: number, opts: SincOptions = {}): Float32Array {
  return withArena((a) => {
    const rd = new SincReader(a, input, Math.min(CHUNK, outLength), opts);
    const out = new Float32Array(outLength);
    for (let s = 0; s < outLength; s += CHUNK) {
      const n = Math.min(CHUNK, outLength - s);
      rd.tau.data.set(tau.subarray(s, s + n + 1));
      rd.read(n);
      out.set(rd.out.data.subarray(0, n), s);
    }
    return out;
  });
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
  let g = fromRate;
  for (let r = toRate; r > 0; ) [g, r] = [r, g % r];
  const phases = toRate / g;
  const integers = Number.isInteger(fromRate) && Number.isInteger(toRate);
  if (integers && phases <= MAX_PHASES && outLength > phases) return resamplePolyphase(input, fromRate / g, phases, outLength, opts);
  return resampleByStep(input, step, outLength, opts);
}

const MAX_PHASES = 640;

/**
 * resampleByStep for the rational step p/q (in lowest terms): the read
 * positions n·p/q have only q different fractional parts, so the kernel is
 * evaluated once per part and each output sample is one dot product.
 */
function resamplePolyphase(input: Float32Array, p: number, q: number, outLength: number, opts: SincOptions): Float32Array {
  const halfWidth = opts.halfWidth ?? 16;
  const { table } = getKernel(halfWidth, opts.beta ?? 8.6);
  const fc = Math.min(1, q / p) * (opts.rolloff ?? 0.94);
  const reach = halfWidth / fc;
  // Taps −before..+after around the integer part of the position.
  const before = Math.floor(reach);
  const taps = 2 * before + 2;
  return withArena((a) => {
    const x = a.f32(input);
    const filters = a.f32(q * taps);
    for (let r = 0; r < q; r++) {
      for (let j = 0; j < taps; j++) {
        const v = Math.abs(r / q - (j - before)) * fc * TABLE_RES;
        const vi = Math.floor(v);
        if (vi < table.length - 2) filters.data[r * taps + j] = fc * (table[vi] + (v - vi) * (table[vi + 1] - table[vi]));
      }
    }
    const out = new Float32Array(outLength);
    for (let n = 0; n < outLength; n++) {
      const r = (n * p) % q;
      const start = (n * p - r) / q - before;
      const lo = Math.max(0, -start);
      const hi = Math.min(taps, input.length - start);
      if (hi > lo) out[n] = a.dot32(x, start + lo, filters, r * taps + lo, hi - lo);
    }
    return out;
  });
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
