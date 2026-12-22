/**
 * signal.ts — the signal kernels (dot products, windowed-sinc interpolation,
 * harmonic oscillator bank) with the memory they work on.
 *
 * A caller opens an arena, puts its signals in it once and then calls the
 * kernels as often as it likes, without copying per call:
 *
 *   withArena((a) => {
 *     const x = a.f32(input);
 *     ... a.dot32(x, i, x, j, n) ...
 *   });
 *
 * Without WebAssembly the blocks are plain typed arrays and the calls run the
 * JavaScript loops below, which do the same arithmetic in the same order
 * (four lanes), so both paths give bit-identical results. Arenas nest like a
 * stack. A block's `data` is replaced when the memory grows: read it from the
 * block again after every allocation or nested arena.
 */

import { signalModuleBytes } from './kernels.ts';
import { instantiate, kernels, type WasmMemory } from './runtime.ts';

interface SignalKernels {
  dot32(a: number, b: number, n: number): number;
  dot64(a: number, b: number, n: number): number;
  sinc(out: number, x: number, L: number, table: number, tau: number, n: number, halfWidth: number, fc: number, rolloff: number, res: number): void;
  bank(out: number, c1: number, s1: number, n: number, state: number, stride: number, K: number): void;
  bin(out: number, a: number, b: number, tw: number, n: number, step: number, mask: number): void;
  rows(out: number, n: number, terms: number, count: number, init: number): void;
}

export interface Block<T extends Float32Array | Float64Array> {
  data: T;
  /** Byte offset in the kernel memory (0 on the JavaScript path). */
  readonly ptr: number;
}
export type Block32 = Block<Float32Array>;
export type Block64 = Block<Float64Array>;

/** A memory larger than this is dropped when the last arena closes (it can't shrink). */
const KEEP_BYTES = 32 * 1024 * 1024;

let inst: { exports: SignalKernels; memory: WasmMemory } | null = null;
let top = 16;
let depth = 0;
const live: Block<Float32Array | Float64Array>[] = [];

export class Arena {
  /** The kernels, or null on the JavaScript path. */
  readonly k: SignalKernels | null;

  constructor(k: SignalKernels | null) {
    this.k = k;
  }

  private alloc(bytes: number): number {
    const ptr = (top + 15) & ~15;
    const memory = inst!.memory;
    const need = Math.ceil((ptr + bytes) / 65536) - memory.buffer.byteLength / 65536;
    if (need > 0) {
      memory.grow(need);
      for (const b of live) {
        const { length } = shape.get(b)!;
        b.data = b.data instanceof Float32Array ? new Float32Array(memory.buffer, b.ptr, length) : new Float64Array(memory.buffer, b.ptr, length);
      }
    }
    top = ptr + bytes;
    return ptr;
  }

  /** A block of f32: zeroed, of the given length, or a copy of `init`. */
  f32(init: number | ArrayLike<number>): Block32 {
    const n = typeof init === 'number' ? init : init.length;
    let block: Block32;
    if (this.k) {
      const ptr = this.alloc(4 * n);
      block = { data: new Float32Array(inst!.memory.buffer, ptr, n), ptr };
      shape.set(block, { length: n });
      live.push(block);
      if (typeof init === 'number') block.data.fill(0);
    } else block = { data: new Float32Array(n), ptr: 0 };
    if (typeof init !== 'number') block.data.set(init);
    return block;
  }

  f64(init: number | ArrayLike<number>): Block64 {
    const n = typeof init === 'number' ? init : init.length;
    let block: Block64;
    if (this.k) {
      const ptr = this.alloc(8 * n);
      block = { data: new Float64Array(inst!.memory.buffer, ptr, n), ptr };
      shape.set(block, { length: n });
      live.push(block);
      if (typeof init === 'number') block.data.fill(0);
    } else block = { data: new Float64Array(n), ptr: 0 };
    if (typeof init !== 'number') block.data.set(init);
    return block;
  }

  /** Σ a[ai + i]·b[bi + i], i < n. The ranges must lie inside the blocks. */
  dot32(a: Block32, ai: number, b: Block32, bi: number, n: number): number {
    return this.k ? this.k.dot32(a.ptr + 4 * ai, b.ptr + 4 * bi, n) : dot32Js(a.data, ai, b.data, bi, n);
  }

  dot64(a: Block64, ai: number, b: Block64, bi: number, n: number): number {
    return this.k ? this.k.dot64(a.ptr + 8 * ai, b.ptr + 8 * bi, n) : dot64Js(a.data, ai, b.data, bi, n);
  }

  /**
   * Windowed-sinc interpolation: out[i] = x(tau[i]), i < n, with a kernel
   * tabulated at `res` points per zero crossing. fc > 0 is the cutoff (× the
   * Nyquist of x); 0 takes min(1, 1/(tau[i + 1] − tau[i]))·rolloff.
   */
  sinc(out: Block32, x: Block32, table: Block32, tau: Block64, n: number, halfWidth: number, fc: number, rolloff: number, res: number): void {
    if (this.k) this.k.sinc(out.ptr, x.ptr, x.data.length, table.ptr, tau.ptr, n, halfWidth, fc, rolloff, res);
    else sincJs(out.data, x.data, table.data, tau.data, n, halfWidth, fc, rolloff, res);
  }

  /** The oscillator bank of kernels.ts: `state` is six rows of `stride` values, K a multiple of 4. */
  bank(out: Block64, c1: Block64, s1: Block64, n: number, state: Block64, stride: number, K: number): void {
    if (this.k) this.k.bank(out.ptr, c1.ptr, s1.ptr, n, state.ptr, stride, K);
    else bankJs(out.data, c1.data, s1.data, n, state.data, stride, K);
  }

  /**
   * One DFT bin of a[0..n) and b[0..n): out.data = (Σ a·c, Σ a·s, Σ b·c,
   * Σ b·s), (c, s) = (tw[2j], tw[2j + 1]) at j = (i·step) & mask.
   */
  bin(out: Block64, a: Block64, b: Block64, tw: Block64, n: number, step: number, mask: number): void {
    if (this.k) this.k.bin(out.ptr, a.ptr, b.ptr, tw.ptr, n, step, mask);
    else binJs(out.data, a.data, b.data, tw.data, n, step, mask);
  }
}

/**
 * Σ_t w_t·row_t for many short lists of rows (the convolutions of
 * onnx-runtime.ts). WebAssembly only: `null` tells the caller to run its own
 * loop.
 */
export class RowSum {
  private readonly k: SignalKernels;
  private readonly terms: Block64;
  private readonly address: Int32Array;
  private count = 0;

  static create(m: Arena, maxTerms: number): RowSum | null {
    return m.k ? new RowSum(m, m.k, maxTerms) : null;
  }

  private constructor(m: Arena, k: SignalKernels, maxTerms: number) {
    this.k = k;
    this.terms = m.f64(2 * maxTerms);
    // Allocate nothing in the arena after this: the view would go stale.
    this.address = new Int32Array(this.terms.data.buffer, this.terms.ptr, 4 * maxTerms);
  }

  clear(): void {
    this.count = 0;
  }

  add(weight: number, x: Block64, offset: number): void {
    this.terms.data[2 * this.count] = weight;
    this.address[4 * this.count + 2] = x.ptr + 8 * offset;
    this.count++;
  }

  /** out[0..n) = init + the terms; reads and writes up to 7 values past n. */
  run(out: Block64, n: number, init: number): void {
    this.k.rows(out.ptr, n, this.terms.ptr, this.count, init);
  }
}

const shape = new WeakMap<object, { length: number }>();

/** Run `f` with an arena; its blocks are released when `f` returns. */
export function withArena<T>(f: (a: Arena) => T): T {
  const wasm = kernels() !== null;
  if (wasm && !inst) inst = instantiate<SignalKernels>(signalModuleBytes(), 4);
  const top0 = top;
  const live0 = live.length;
  depth++;
  try {
    return f(new Arena(wasm ? inst!.exports : null));
  } finally {
    depth--;
    top = top0;
    live.length = live0;
    if (depth === 0 && inst && inst.memory.buffer.byteLength > KEEP_BYTES) inst = null;
  }
}

// One copy per element type: a shared loop would see both array types and run slower.
function dot32Js(a: Float32Array, ai: number, b: Float32Array, bi: number, n: number): number {
  let s0 = 0;
  let s1 = 0;
  let s2 = 0;
  let s3 = 0;
  const end = n & -4;
  let i = 0;
  for (; i < end; i += 4) {
    s0 += a[ai + i] * b[bi + i];
    s1 += a[ai + i + 1] * b[bi + i + 1];
    s2 += a[ai + i + 2] * b[bi + i + 2];
    s3 += a[ai + i + 3] * b[bi + i + 3];
  }
  for (; i < n; i++) s0 += a[ai + i] * b[bi + i];
  return s0 + s2 + (s1 + s3);
}

function dot64Js(a: Float64Array, ai: number, b: Float64Array, bi: number, n: number): number {
  let s0 = 0;
  let s1 = 0;
  let s2 = 0;
  let s3 = 0;
  const end = n & -4;
  let i = 0;
  for (; i < end; i += 4) {
    s0 += a[ai + i] * b[bi + i];
    s1 += a[ai + i + 1] * b[bi + i + 1];
    s2 += a[ai + i + 2] * b[bi + i + 2];
    s3 += a[ai + i + 3] * b[bi + i + 3];
  }
  for (; i < n; i++) s0 += a[ai + i] * b[bi + i];
  return s0 + s2 + (s1 + s3);
}

function sincJs(
  out: Float32Array,
  x: Float32Array,
  table: Float32Array,
  tau: Float64Array,
  n: number,
  halfWidth: number,
  fcFixed: number,
  rolloff: number,
  res: number,
): void {
  const L = x.length;
  for (let i = 0; i < n; i++) {
    const t = tau[i];
    const fc = fcFixed === 0 ? Math.min(1, 1 / (tau[i + 1] - t)) * rolloff : fcFixed;
    const reach = halfWidth / fc; // kernel half-support in input samples
    let k = Math.max(0, Math.ceil(t - reach));
    const hi = Math.min(L, Math.floor(t + reach) + 1);
    let s0 = 0;
    let s1 = 0;
    let s2 = 0;
    let s3 = 0;
    const scale = fc * res;
    let v = 0;
    let vi = 0;
    let lo = 0;
    if (k < hi) {
      const end = k + ((hi - k) & -4);
      for (; k < end; k += 4) {
        v = Math.abs(t - k) * scale;
        vi = Math.floor(v);
        lo = table[vi];
        s0 += x[k] * (lo + (v - vi) * (table[vi + 1] - lo));
        v = Math.abs(t - (k + 1)) * scale;
        vi = Math.floor(v);
        lo = table[vi];
        s1 += x[k + 1] * (lo + (v - vi) * (table[vi + 1] - lo));
        v = Math.abs(t - (k + 2)) * scale;
        vi = Math.floor(v);
        lo = table[vi];
        s2 += x[k + 2] * (lo + (v - vi) * (table[vi + 1] - lo));
        v = Math.abs(t - (k + 3)) * scale;
        vi = Math.floor(v);
        lo = table[vi];
        s3 += x[k + 3] * (lo + (v - vi) * (table[vi + 1] - lo));
      }
      for (; k < hi; k++) {
        v = Math.abs(t - k) * scale;
        vi = Math.floor(v);
        lo = table[vi];
        s0 += x[k] * (lo + (v - vi) * (table[vi + 1] - lo));
      }
    }
    out[i] = (s0 + s2 + (s1 + s3)) * fc;
  }
}

function bankJs(out: Float64Array, c1: Float64Array, s1: Float64Array, n: number, state: Float64Array, W: number, K: number): void {
  const kr = new Float64Array(4);
  const ki = new Float64Array(4);
  const acc = new Float64Array(4);
  for (let s = 0; s < n; s++) {
    const c = c1[s];
    const d = s1[s];
    kr[0] = c;
    ki[0] = d;
    for (let h = 1; h < 4; h++) {
      kr[h] = kr[h - 1] * c - ki[h - 1] * d;
      ki[h] = kr[h - 1] * d + ki[h - 1] * c;
    }
    const zr = kr[3];
    const zi = ki[3];
    acc.fill(0);
    for (let k = 0; k < K; k += 4) {
      for (let h = 0; h < 4; h++) {
        const i = k + h;
        const er = state[2 * W + i];
        const ei = state[3 * W + i];
        const rr = state[4 * W + i];
        const ri = state[5 * W + i];
        const p = kr[h];
        const q = ki[h];
        acc[h] += (state[i] + state[W + i] * s) * (p * er - q * ei);
        state[2 * W + i] = er * rr - ei * ri;
        state[3 * W + i] = er * ri + ei * rr;
        kr[h] = p * zr - q * zi;
        ki[h] = p * zi + q * zr;
      }
    }
    out[s] = acc[0] + acc[2] + (acc[1] + acc[3]);
  }
}

function binJs(out: Float64Array, a: Float64Array, b: Float64Array, tw: Float64Array, n: number, step: number, mask: number): void {
  let ac = 0;
  let as = 0;
  let bc = 0;
  let bs = 0;
  let ac1 = 0;
  let as1 = 0;
  let bc1 = 0;
  let bs1 = 0;
  for (let i = 0, j = 0; i < n; i += 2) {
    ac += tw[2 * j] * a[i];
    as += tw[2 * j + 1] * a[i];
    bc += tw[2 * j] * b[i];
    bs += tw[2 * j + 1] * b[i];
    j = (j + step) & mask;
    if (i + 1 === n) break;
    ac1 += tw[2 * j] * a[i + 1];
    as1 += tw[2 * j + 1] * a[i + 1];
    bc1 += tw[2 * j] * b[i + 1];
    bs1 += tw[2 * j + 1] * b[i + 1];
    j = (j + step) & mask;
  }
  out[0] = ac + ac1;
  out[1] = as + as1;
  out[2] = bc + bc1;
  out[3] = bs + bs1;
}
