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

const TABLE_RES = 512; // table points per zero crossing

interface KernelTable {
  table: Float32Array;
  halfWidth: number;
}

const kernelCache = new Map<string, KernelTable>();

function getKernel(halfWidth: number, beta: number): KernelTable {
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
  const beta = opts.beta ?? 8.6;
  const rolloff = opts.rolloff ?? 0.94;
  const { table } = getKernel(halfWidth, beta);
  const fc = Math.min(1, 1 / step) * rolloff; // cutoff in units of input Nyquist
  const reach = halfWidth / fc; // kernel half-support in input samples
  const out = new Float32Array(outLength);
  const L = input.length;
  const tableMax = table.length - 2;
  for (let n = 0; n < outLength; n++) {
    const t = n * step;
    const kLo = Math.max(0, Math.ceil(t - reach));
    const kHi = Math.min(L - 1, Math.floor(t + reach));
    let acc = 0;
    for (let k = kLo; k <= kHi; k++) {
      const v = Math.abs(t - k) * fc * TABLE_RES;
      const vi = Math.floor(v);
      if (vi >= tableMax) continue;
      const frac = v - vi;
      const h = table[vi] + frac * (table[vi + 1] - table[vi]);
      acc += input[k] * h;
    }
    out[n] = acc * fc;
  }
  return out;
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
