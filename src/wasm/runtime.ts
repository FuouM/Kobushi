/**
 * runtime.ts — loads the SIMD kernels and owns their memory.
 *
 * The module is ~2 KB, so it compiles synchronously on first use (browsers
 * allow sync compilation of small modules even on the main thread). Anything
 * that goes wrong — no WebAssembly, no SIMD, a Content-Security-Policy that
 * forbids it — leaves the plain JavaScript path in place. Both paths give
 * bit-identical results, so the choice only affects speed.
 */

import { kernelModuleBytes } from './kernels.ts';

// The lib target is plain ES2022, which has no WebAssembly typings; declare
// the few members used here (module-scoped, so it can't clash with lib.dom).
export interface WasmMemory {
  readonly buffer: ArrayBuffer;
  grow(pages: number): number;
}
declare const WebAssembly: {
  validate(bytes: Uint8Array<ArrayBuffer>): boolean;
  Memory: new (d: { initial: number }) => WasmMemory;
  Module: new (bytes: Uint8Array<ArrayBuffer>) => object;
  Instance: new (m: object, imports: object) => { exports: object };
};

export interface Kernels {
  fft(re: number, im: number, src: number, interleaved: number, tw: number, rev: number, n: number, log2: number, sign: number): void;
}

/** 'auto' uses WebAssembly when it works, 'js' never does, 'wasm' insists. */
export type AccelerationMode = 'auto' | 'js' | 'wasm';

let mode: AccelerationMode = 'auto';
let loaded: Kernels | null | undefined; // undefined = not tried yet
let loadError: unknown = null;
let memory: WasmMemory | null = null;
let f64: Float64Array = new Float64Array(0);
let u32: Uint32Array = new Uint32Array(0);
/** End of the permanent area (tables); scratch space starts here. */
let top = 64;

/** Throws where SIMD is missing. */
function compile(bytes: Uint8Array<ArrayBuffer>): object {
  if (typeof WebAssembly !== 'object') throw new Error('WebAssembly is not available');
  if (!WebAssembly.validate(bytes)) throw new Error('WebAssembly SIMD is not supported');
  return new WebAssembly.Module(bytes);
}

/** A module (importing only `env.memory`) on a new memory of `pages` pages; throws where SIMD is missing. */
export function instantiate<T>(bytes: Uint8Array<ArrayBuffer>, pages: number): { exports: T; memory: WasmMemory } {
  const module = compile(bytes);
  const memory = new WebAssembly.Memory({ initial: pages });
  return { exports: new WebAssembly.Instance(module, { env: { memory } }).exports as T, memory };
}

/** A module that imports nothing and has its own memory; throws where SIMD is missing. */
export function instantiateStandalone<T>(bytes: Uint8Array<ArrayBuffer>): T {
  return new WebAssembly.Instance(compile(bytes), {}).exports as T;
}

function load(): Kernels | null {
  if (loaded !== undefined) return loaded;
  loaded = null;
  try {
    const inst = instantiate<Kernels>(kernelModuleBytes(), 16);
    memory = inst.memory;
    loaded = inst.exports;
    views();
  } catch (e) {
    loadError = e;
    memory = null;
  }
  return loaded;
}

function views(): void {
  if (memory && f64.buffer !== memory.buffer) {
    f64 = new Float64Array(memory.buffer);
    u32 = new Uint32Array(memory.buffer);
  }
}

/** Choose the backend. 'wasm' throws if the kernels can't run here. */
export function setAcceleration(m: AccelerationMode): void {
  if (m === 'wasm' && !load()) throw new Error(`WebAssembly kernels unavailable: ${String(loadError)}`);
  mode = m;
}

/** The backend in use: 'wasm' when the kernels are active, else 'js'. */
export function getAcceleration(): 'wasm' | 'js' {
  return kernels() ? 'wasm' : 'js';
}

/** The kernels, or null when the JavaScript path should run. */
export function kernels(): Kernels | null {
  return mode === 'js' ? null : load();
}

function ensure(bytes: number): void {
  const need = Math.ceil(bytes / 65536) - memory!.buffer.byteLength / 65536;
  if (need > 0) memory!.grow(need);
  views();
}

/** Copy a table into the permanent area; returns its byte offset (8-aligned). */
export function permanentF64(data: Float64Array): number {
  const off = (top + 15) & ~15;
  ensure(off + data.length * 8);
  f64.set(data, off / 8);
  top = off + data.length * 8;
  return off;
}

export function permanentU32(data: Uint32Array): number {
  const off = top;
  ensure(off + data.length * 4);
  u32.set(data, off / 4);
  top = (off + data.length * 4 + 15) & ~15;
  return off;
}

/**
 * Scratch space of `bytes` bytes, valid until the next scratch() or permanent*()
 * call. Returns its byte offset; read and write it through heapF64().
 */
export function scratch(bytes: number): number {
  const off = (top + 15) & ~15;
  ensure(off + bytes);
  return off;
}

/** Float64 view of the kernel memory (refreshed if the memory grew). */
export function heapF64(): Float64Array {
  views();
  return f64;
}
