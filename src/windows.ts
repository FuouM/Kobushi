/**
 * windows.ts — window shapes shared by the shifters' `window` options.
 *
 * Every shape is a raised cosine sum (or the triangle) of the angle
 * θ = π·u, u ∈ [−1, 1] from one edge through the centre (θ = 0) to the
 * other, so the same shape can be laid out symmetrically (`makeWindow`) or
 * with different left and right half-lengths (PSOLA's grains, `taper`).
 * 'hann' reproduces `hann()` in fft.ts exactly.
 */

import { hann } from './fft.ts';

export type WindowShape = 'hann' | 'hamming' | 'blackman' | 'blackman-harris' | 'triangular';

export const WINDOW_SHAPES: readonly WindowShape[] = ['hann', 'hamming', 'blackman', 'blackman-harris', 'triangular'];

/** Window value at angle θ = π·u from the centre, |θ| ≤ π. */
export function taper(shape: WindowShape, theta: number): number {
  switch (shape) {
    case 'hann':
      return 0.5 + 0.5 * Math.cos(theta);
    case 'hamming':
      return 0.54 + 0.46 * Math.cos(theta);
    case 'blackman':
      return 0.42 + 0.5 * Math.cos(theta) + 0.08 * Math.cos(2 * theta);
    case 'blackman-harris':
      return 0.35875 + 0.48829 * Math.cos(theta) + 0.14128 * Math.cos(2 * theta) + 0.01168 * Math.cos(3 * theta);
    case 'triangular':
      return Math.max(0, 1 - Math.abs(theta) / Math.PI);
    default: {
      const never: never = shape;
      throw new RangeError(`unknown window shape ${String(never)}`);
    }
  }
}

/**
 * Length-n window of the given shape. `periodic` (DFT-even) spans n samples
 * of one period, as for overlap-add; otherwise it is symmetric (both ends at
 * the edge value).
 */
export function makeWindow(shape: WindowShape, n: number, periodic = true): Float64Array {
  if (shape === 'hann') return hann(n, periodic);
  const w = new Float64Array(n);
  const d = periodic ? n : n - 1;
  if (d <= 0) {
    w.fill(1);
    return w;
  }
  // Index i ↦ θ = 2π·i/d − π (θ = −π at i = 0, the centre at i = d/2).
  for (let i = 0; i < n; i++) w[i] = taper(shape, (2 * Math.PI * i) / d - Math.PI);
  return w;
}
