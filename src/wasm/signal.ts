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
  private readonly k: SignalKernels | null;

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
    return this.k ? this.k.dot32(a.ptr + 4 * ai, b.ptr + 4 * bi, n) : dotJs(a.data, ai, b.data, bi, n);
  }

  dot64(a: Block64, ai: number, b: Block64, bi: number, n: number): number {
    return this.k ? this.k.dot64(a.ptr + 8 * ai, b.ptr + 8 * bi, n) : dotJs(a.data, ai, b.data, bi, n);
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

function dotJs(a: Float32Array | Float64Array, ai: number, b: Float32Array | Float64Array, bi: number, n: number): number {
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
    const tap = (j: number): number => {
      const v = Math.abs(t - j) * scale;
      const vi = Math.floor(v);
      const lo = table[vi];
      return x[j] * (lo + (v - vi) * (table[vi + 1] - lo));
    };
    if (k < hi) {
      const end = k + ((hi - k) & -4);
      for (; k < end; k += 4) {
        s0 += tap(k);
        s1 += tap(k + 1);
        s2 += tap(k + 2);
        s3 += tap(k + 3);
      }
      for (; k < hi; k++) s0 += tap(k);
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
