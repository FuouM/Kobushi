/**
 * fft.ts — complex FFT / IFFT with precomputed twiddles, plus small
 * real-signal helpers and analysis windows.
 *
 * Algorithm: iterative decimation-in-time Cooley–Tukey, radix 4 (with one
 * radix-2 stage first when log2 N is odd).
 *   J. W. Cooley and J. W. Tukey, "An algorithm for the machine calculation of
 *   complex Fourier series," Mathematics of Computation, 19(90):297–301, 1965.
 *
 * All transforms operate in place on split real/imaginary Float64Arrays.
 * `inverse` includes the 1/N scale, so inverse(forward(x)) === x.
 *
 * From N = 64 up the transform runs in a WebAssembly SIMD kernel when the
 * runtime supports it (see wasm/kernels.ts); the kernel does the same
 * arithmetic in the same order, so both paths give identical results.
 */

import { heapF64, kernels, permanentF64, permanentU32, scratch } from './wasm/runtime.ts';

/** Smallest size handed to the WebAssembly kernel (copying costs more below). */
const WASM_MIN_SIZE = 64;

/** Twiddle and bit-reversal tables in kernel memory, per size. */
const wasmTables = new Map<number, { tw: number; rev: number }>();

/** Complex FFT of a fixed power-of-two size. Reuse one instance per size. */
export class FFT {
  readonly size: number;
  private readonly log2: number;
  private readonly rev: Uint32Array;
  /** Per radix-4 stage of quarter-length q: for k < q, W^k and W^2k of length 4q, as (re, im) pairs. */
  private readonly tw: Float64Array;

  constructor(size: number) {
    if (!isPowerOfTwo(size)) {
      throw new Error(`FFT size must be a power of two, got ${size}`);
    }
    this.size = size;
    let bits = 0;
    while (1 << bits < size) bits++;
    this.log2 = bits;
    // Bit-reversal permutation table.
    this.rev = new Uint32Array(size);
    for (let i = 0; i < size; i++) {
      let r = 0;
      for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
      this.rev[i] = r;
    }
    const tw: number[] = [];
    for (let q = bits & 1 ? 2 : 1; q < size; q *= 4) {
      for (let k = 0; k < q; k++) {
        for (let m = 1; m <= 2; m++) {
          const a = (-2 * Math.PI * k * m) / (4 * q);
          tw.push(Math.cos(a), Math.sin(a));
        }
      }
    }
    this.tw = new Float64Array(tw);
  }

  /** In-place forward transform: X[k] = sum_n x[n] e^{-2πikn/N}. */
  forward(re: Float64Array, im: Float64Array): void {
    this.transform(re, im, 1, 1);
  }

  /** In-place inverse transform, scaled by 1/N. */
  inverse(re: Float64Array, im: Float64Array): void {
    this.transform(re, im, -1, 1 / this.size);
  }

  /** Twiddle and bit-reversal tables in kernel memory (twiddles in the kernel's paired layout). */
  private wasmTables(): { tw: number; rev: number } {
    let t = wasmTables.get(this.size);
    if (!t) {
      // Stages with q ≥ 2 run two butterflies (k, k+1) per SIMD step and read
      // their twiddles as (w1r, w1r′, w1i, w1i′, w2r, w2r′, w2i, w2i′).
      const src = this.tw;
      const tw = new Float64Array(src.length);
      let off = 0;
      for (let q = this.log2 & 1 ? 2 : 1; q < this.size; q *= 4) {
        if (q === 1) {
          tw.set(src.subarray(off, off + 4), off);
        } else {
          for (let k = 0; k < q; k += 2) {
            const a = off + 4 * k;
            for (let c = 0; c < 4; c++) {
              tw[a + 2 * c] = src[a + c];
              tw[a + 2 * c + 1] = src[a + 4 + c];
            }
          }
        }
        off += 4 * q;
      }
      t = { tw: permanentF64(tw), rev: permanentU32(this.rev) };
      wasmTables.set(this.size, t);
    }
    return t;
  }

  private transform(re: Float64Array, im: Float64Array, sg: number, scale: number): void {
    const n = this.size;
    const k = n >= WASM_MIN_SIZE ? kernels() : null;
    if (k) {
      const t = this.wasmTables();
      // Layout: source re, source im, result re, result im (n doubles each).
      const z = scratch(32 * n);
      const o = z / 8;
      let h = heapF64();
      h.set(re, o);
      h.set(im, o + n);
      k.fft(z + 16 * n, z + 24 * n, z, 0, t.tw, t.rev, n, this.log2, sg);
      h = heapF64();
      if (scale === 1) {
        re.set(h.subarray(o + 2 * n, o + 3 * n));
        im.set(h.subarray(o + 3 * n, o + 4 * n));
      } else {
        for (let i = 0; i < n; i++) {
          re[i] = h[o + 2 * n + i] * scale;
          im[i] = h[o + 3 * n + i] * scale;
        }
      }
      return;
    }
    this.transformJs(re, im, sg);
    if (scale !== 1) {
      for (let i = 0; i < n; i++) {
        re[i] *= scale;
        im[i] *= scale;
      }
    }
  }

  /**
   * Unscaled transform of `size` complex values from `src` into split
   * `re`/`im` (sign 1 = forward, −1 = inverse without the 1/N). `src` holds
   * the input either interleaved (re, im, re, im, …) or split (all re, then
   * all im), 2·size values. Same arithmetic, in the same order, as
   * forward/inverse, so results match them bit for bit; it only saves the
   * copies, which cost more than the butterflies at the sizes WORLD uses.
   */
  transformInto(src: Float64Array, interleaved: boolean, sign: 1 | -1, re: Float64Array, im: Float64Array): void {
    const n = this.size;
    const k = n >= WASM_MIN_SIZE ? kernels() : null;
    if (k) {
      const t = this.wasmTables();
      const z = scratch(32 * n);
      const o = z / 8;
      heapF64().set(src.length === 2 * n ? src : src.subarray(0, 2 * n), o);
      k.fft(z + 16 * n, z + 24 * n, z, interleaved ? 1 : 0, t.tw, t.rev, n, this.log2, sign);
      const h = heapF64();
      re.set(h.subarray(o + 2 * n, o + 3 * n));
      im.set(h.subarray(o + 3 * n, o + 4 * n));
      return;
    }
    if (interleaved) {
      for (let i = 0; i < n; i++) {
        re[i] = src[2 * i];
        im[i] = src[2 * i + 1];
      }
    } else {
      re.set(src.subarray(0, n));
      im.set(src.subarray(n, 2 * n));
    }
    this.transformJs(re, im, sign);
  }

  private transformJs(re: Float64Array, im: Float64Array, sg: number): void {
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
    let q = 1;
    if (this.log2 & 1) {
      for (let a = 0; a < n; a += 2) {
        const xr = re[a + 1];
        const xi = im[a + 1];
        re[a + 1] = re[a] - xr;
        im[a + 1] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
      q = 2;
    }
    const tw = this.tw;
    let off = 0;
    for (; q < n; q *= 4) {
      const L = 4 * q;
      for (let s = 0; s < n; s += L) {
        for (let k = 0; k < q; k++) {
          const o = off + 4 * k;
          const w1r = tw[o];
          const w1i = sg * tw[o + 1];
          const w2r = tw[o + 2];
          const w2i = sg * tw[o + 3];
          const i0 = s + k;
          const i1 = i0 + q;
          const i2 = i1 + q;
          const i3 = i2 + q;
          // Two radix-2 butterflies of length 2q (twiddle W_{2q}^k = w2) …
          const ar = re[i0];
          const ai = im[i0];
          const br = re[i1] * w2r - im[i1] * w2i;
          const bi = re[i1] * w2i + im[i1] * w2r;
          const cr = re[i2];
          const ci = im[i2];
          const dr = re[i3] * w2r - im[i3] * w2i;
          const di = re[i3] * w2i + im[i3] * w2r;
          const e0r = ar + br;
          const e0i = ai + bi;
          const e1r = ar - br;
          const e1i = ai - bi;
          const f0r = cr + dr;
          const f0i = ci + di;
          const f1r = cr - dr;
          const f1i = ci - di;
          // … then one of length 4q: W_{4q}^k = w1, and W_{4q}^{k+q} = ∓i·w1.
          const g0r = f0r * w1r - f0i * w1i;
          const g0i = f0r * w1i + f0i * w1r;
          const h1r = f1r * w1r - f1i * w1i;
          const h1i = f1r * w1i + f1i * w1r;
          const g1r = sg * h1i;
          const g1i = -sg * h1r;
          re[i0] = e0r + g0r;
          im[i0] = e0i + g0i;
          re[i2] = e0r - g0r;
          im[i2] = e0i - g0i;
          re[i1] = e1r + g1r;
          im[i1] = e1i + g1i;
          re[i3] = e1r - g1r;
          im[i3] = e1i - g1i;
        }
      }
      off += 4 * q;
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
