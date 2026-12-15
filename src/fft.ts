/**
 * fft.ts — radix-2 complex FFT / IFFT with precomputed twiddles, plus small
 * real-signal helpers and analysis windows.
 *
 * Algorithm: iterative decimation-in-time Cooley–Tukey.
 *   J. W. Cooley and J. W. Tukey, "An algorithm for the machine calculation of
 *   complex Fourier series," Mathematics of Computation, 19(90):297–301, 1965.
 *
 * All transforms operate in place on split real/imaginary Float64Arrays.
 * `inverse` includes the 1/N scale, so inverse(forward(x)) === x.
 */

/** Complex FFT of a fixed power-of-two size. Reuse one instance per size. */
export class FFT {
  readonly size: number;
  private readonly cosTable: Float64Array;
  private readonly sinTable: Float64Array;
  private readonly rev: Uint32Array;

  constructor(size: number) {
    if (!isPowerOfTwo(size)) {
      throw new Error(`FFT size must be a power of two, got ${size}`);
    }
    this.size = size;
    const half = size >> 1;
    this.cosTable = new Float64Array(half);
    this.sinTable = new Float64Array(half);
    for (let i = 0; i < half; i++) {
      const a = (-2 * Math.PI * i) / size;
      this.cosTable[i] = Math.cos(a);
      this.sinTable[i] = Math.sin(a);
    }
    // Bit-reversal permutation table.
    this.rev = new Uint32Array(size);
    let bits = 0;
    while (1 << bits < size) bits++;
    for (let i = 0; i < size; i++) {
      let r = 0;
      for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
      this.rev[i] = r;
    }
  }

  /** In-place forward transform: X[k] = sum_n x[n] e^{-2πikn/N}. */
  forward(re: Float64Array, im: Float64Array): void {
    this.transform(re, im, false);
  }

  /** In-place inverse transform, scaled by 1/N. */
  inverse(re: Float64Array, im: Float64Array): void {
    this.transform(re, im, true);
    const s = 1 / this.size;
    for (let i = 0; i < this.size; i++) {
      re[i] *= s;
      im[i] *= s;
    }
  }

  private transform(re: Float64Array, im: Float64Array, inv: boolean): void {
    const n = this.size;
    const rev = this.rev;
    for (let i = 0; i < n; i++) {
      const j = rev[i];
      if (j > i) {
        let t = re[i];
        re[i] = re[j];
        re[j] = t;
        t = im[i];
        im[i] = im[j];
        im[j] = t;
      }
    }
    const cosT = this.cosTable;
    const sinT = this.sinTable;
    const sign = inv ? -1 : 1;
    for (let len = 2; len <= n; len <<= 1) {
      const halfLen = len >> 1;
      const step = n / len;
      for (let start = 0; start < n; start += len) {
        for (let k = 0; k < halfLen; k++) {
          const wr = cosT[k * step];
          const wi = sign * sinT[k * step];
          const a = start + k;
          const b = a + halfLen;
          const xr = re[b] * wr - im[b] * wi;
          const xi = re[b] * wi + im[b] * wr;
          re[b] = re[a] - xr;
          im[b] = im[a] - xi;
          re[a] += xr;
          im[a] += xi;
        }
      }
    }
  }
}

const fftCache = new Map<number, FFT>();

/** Shared FFT instance for a size (twiddles computed once per size). */
export function getFFT(size: number): FFT {
  let f = fftCache.get(size);
  if (!f) {
    f = new FFT(size);
    fftCache.set(size, f);
  }
  return f;
}

export function isPowerOfTwo(n: number): boolean {
  return n > 0 && (n & (n - 1)) === 0;
}

export function nextPowerOfTwo(n: number): number {
  let p = 1;
  while (p < n) p <<= 1;
  return p;
}

/**
 * Forward FFT of a real signal (zero-padded / truncated to `size`).
 * Returns full-length split spectra; bins 0..size/2 are the useful half.
 */
export function rfft(
  input: ArrayLike<number>,
  size: number,
): { re: Float64Array; im: Float64Array } {
  const re = new Float64Array(size);
  const im = new Float64Array(size);
  const n = Math.min(size, input.length);
  for (let i = 0; i < n; i++) re[i] = input[i];
  getFFT(size).forward(re, im);
  return { re, im };
}

/**
 * Inverse of a Hermitian-symmetric spectrum given as its non-negative half
 * (size/2+1 bins). Writes the real result into `out` (length >= size).
 */
export function irfftHalf(
  halfRe: Float64Array,
  halfIm: Float64Array,
  size: number,
  out: Float64Array,
  scratchRe?: Float64Array,
  scratchIm?: Float64Array,
): void {
  const re = scratchRe ?? new Float64Array(size);
  const im = scratchIm ?? new Float64Array(size);
  const half = size >> 1;
  for (let k = 0; k <= half; k++) {
    re[k] = halfRe[k];
    im[k] = halfIm[k];
  }
  im[0] = 0;
  im[half] = 0;
  for (let k = 1; k < half; k++) {
    re[size - k] = halfRe[k];
    im[size - k] = -halfIm[k];
  }
  getFFT(size).inverse(re, im);
  for (let i = 0; i < size; i++) out[i] = re[i];
}

/**
 * Hann window. `periodic` (default) gives the DFT-even form that sums to a
 * constant at hop N/2 and N/4, which is what overlap-add analysis wants.
 */
export function hann(n: number, periodic = true): Float64Array {
  const w = new Float64Array(n);
  const d = periodic ? n : n - 1;
  if (d <= 0) {
    w.fill(1);
    return w;
  }
  for (let i = 0; i < n; i++) w[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / d);
  return w;
}

/** Zeroth-order modified Bessel function of the first kind (power series). */
export function besselI0(x: number): number {
  let sum = 1;
  let term = 1;
  const y = (x * x) / 4;
  for (let k = 1; k < 64; k++) {
    term *= y / (k * k);
    sum += term;
    if (term < sum * 1e-16) break;
  }
  return sum;
}

/** Kaiser window value at position t in [-1, 1] (0 outside). */
export function kaiserValue(t: number, beta: number, i0Beta: number): number {
  if (t <= -1 || t >= 1) return 0;
  return besselI0(beta * Math.sqrt(1 - t * t)) / i0Beta;
}

/** Wrap a phase to (-π, π]. */
export function princArg(phase: number): number {
  return phase - 2 * Math.PI * Math.round(phase / (2 * Math.PI));
}
