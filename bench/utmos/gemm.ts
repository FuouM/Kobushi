/**
 * gemm.ts — float32 matrix multiply for the UTMOS port, as a WebAssembly
 * SIMD kernel (built with src/wasm/emit.ts) plus the plain JavaScript
 * reference it must match bit for bit (test/utmos-gemm.test.ts).
 *
 *   sgemm(c, a, b, M, K, N, lda, ldc)   C[M×N] += A[M×K] · B[K×N]
 *
 * Pointers are byte offsets into the Heap's memory; sizes and strides count
 * floats. A is row-major with row stride `lda` (a strided view, so a
 * convolution reads its windows straight from a time-major signal). B is
 * pre-packed by packB: N/8 panels of 8 columns, each K rows of 8 contiguous
 * floats; N must be a multiple of 8. C has row stride `ldc` and is
 * accumulated into, so callers seed it with the bias (or zeros).
 *
 * Schedule: K in blocks of KC; per block, per 8-column panel, MR rows at a
 * time with MR×8 accumulators (f32x4 lanes), then leftover rows one at a
 * time. Each product is rounded before it is added (no fused multiply-add),
 * the same in both paths.
 */

import { Body, encodeModule, I32, V128 } from '../../src/wasm/emit.ts';

// The lib target has no WebAssembly typings (see src/wasm/runtime.ts).
interface WasmMemory {
  readonly buffer: ArrayBuffer;
  grow(pages: number): number;
}
declare const WebAssembly: {
  validate(bytes: Uint8Array<ArrayBuffer>): boolean;
  Memory: new (d: { initial: number }) => WasmMemory;
  Module: new (bytes: Uint8Array<ArrayBuffer>) => object;
  Instance: new (m: object, imports: object) => { exports: object };
};

/** Depth of a K block. */
const KC = 256;
/** Rows per register block. */
const MR = 4;

export type Sgemm = (c: number, a: number, b: number, M: number, K: number, N: number, lda: number, ldc: number) => void;

function sgemmKernel(): Body {
  const b = new Body([I32, I32, I32, I32, I32, I32, I32, I32]);
  const [C, A, B, M, K, N, LDA, LDC] = [0, 1, 2, 3, 4, 5, 6, 7];
  const k0 = b.local(I32);
  const kn = b.local(I32);
  const j = b.local(I32);
  const i = b.local(I32);
  const pbj = b.local(I32);
  const pb = b.local(I32);
  const pc = b.local(I32);
  const end = b.local(I32);
  const lda4 = b.local(I32);
  const ldc4 = b.local(I32);
  const pa = Array.from({ length: MR }, () => b.local(I32));
  const acc = Array.from({ length: 2 * MR }, () => b.local(V128));
  const b0 = b.local(V128);
  const b1 = b.local(V128);
  const av = b.local(V128);

  /** Rows `rows` of the block at row i: load C, run the K block, store C. */
  const block = (rows: number): void => {
    // pa[0] = A + 4·(i·lda + k0), pa[r] = pa[r-1] + 4·lda
    b.get(A).get(i).get(LDA).mul().get(k0).add().i32(2).shl().add().set(pa[0]);
    for (let r = 1; r < rows; r++) b.get(pa[r - 1]).get(lda4).add().set(pa[r]);
    b.get(C).get(i).get(LDC).mul().get(j).add().i32(2).shl().add().set(pc);
    for (let r = 0; r < rows; r++) {
      if (r > 0) b.get(pc).get(ldc4).add().set(pc);
      b.get(pc).v128Load().set(acc[2 * r]);
      b.get(pc).v128Load(16).set(acc[2 * r + 1]);
    }
    b.get(pa[0]).get(kn).i32(2).shl().add().set(end);
    b.get(pbj).set(pb);
    b.block(() =>
      b.loop(() => {
        b.get(pa[0]).get(end).geU().brIf(1);
        b.get(pb).v128Load().set(b0);
        b.get(pb).v128Load(16).set(b1);
        for (let r = 0; r < rows; r++) {
          b.get(pa[r]).v128Load32Splat().set(av);
          b.get(acc[2 * r]).get(av).get(b0).f32x4Mul().f32x4Add().set(acc[2 * r]);
          b.get(acc[2 * r + 1]).get(av).get(b1).f32x4Mul().f32x4Add().set(acc[2 * r + 1]);
          b.get(pa[r]).i32(4).add().set(pa[r]);
        }
        b.get(pb).i32(32).add().set(pb);
        b.br(0);
      }),
    );
    // Store back, walking pc up from the last row.
    for (let r = rows - 1; r >= 0; r--) {
      b.get(pc).get(acc[2 * r]).v128Store();
      b.get(pc).get(acc[2 * r + 1]).v128Store(16);
      if (r > 0) b.get(pc).get(ldc4).sub().set(pc);
    }
  };

  b.get(LDA).i32(2).shl().set(lda4);
  b.get(LDC).i32(2).shl().set(ldc4);
  b.i32(0).set(k0);
  b.block(() =>
    b.loop(() => {
      b.get(k0).get(K).geU().brIf(1);
      b.get(K).get(k0).sub().set(kn);
      b.get(kn).i32(KC).gtU().if(() => b.i32(KC).set(kn));
      b.i32(0).set(j);
      b.block(() =>
        b.loop(() => {
          b.get(j).get(N).geU().brIf(1);
          b.get(B).get(j).get(K).mul().get(k0).i32(3).shl().add().i32(2).shl().add().set(pbj);
          b.i32(0).set(i);
          b.block(() =>
            b.loop(() => {
              b.get(i).i32(MR).add().get(M).gtU().brIf(1);
              block(MR);
              b.get(i).i32(MR).add().set(i);
              b.br(0);
            }),
          );
          b.block(() =>
            b.loop(() => {
              b.get(i).get(M).geU().brIf(1);
              block(1);
              b.get(i).i32(1).add().set(i);
              b.br(0);
            }),
          );
          b.get(j).i32(8).add().set(j);
          b.br(0);
        }),
      );
      b.get(k0).i32(KC).add().set(k0);
      b.br(0);
    }),
  );
  return b;
}

/** The JavaScript reference on `heap`'s memory: the kernel's exact schedule and rounding. */
export function jsSgemm(heap: Heap): Sgemm {
  const fr = Math.fround;
  return (c, a, bp, M, K, N, lda, ldc) => {
    const H = heap.f32;
    const C0 = c >> 2;
    const A0 = a >> 2;
    const B0 = bp >> 2;
    for (let k0 = 0; k0 < K; k0 += KC) {
      const kn = Math.min(KC, K - k0);
      for (let j = 0; j < N; j += 8) {
        const pbj = B0 + j * K + k0 * 8;
        for (let i = 0; i < M; i++) {
          const pa = A0 + i * lda + k0;
          const pc = C0 + i * ldc + j;
          for (let n = 0; n < 8; n++) {
            let s = H[pc + n];
            for (let k = 0; k < kn; k++) s = fr(s + fr(H[pa + k] * H[pbj + k * 8 + n]));
            H[pc + n] = s;
          }
        }
      }
    }
  };
}

/**
 * Float32 memory shared by the kernel and the model: a bump allocator whose
 * `f32` view is refreshed whenever an allocation grows the memory.
 */
export class Heap {
  readonly memory: WasmMemory;
  f32: Float32Array;
  private top = 64;

  constructor() {
    this.memory = new WebAssembly.Memory({ initial: 1 });
    this.f32 = new Float32Array(this.memory.buffer);
  }

  /** `floats` floats, 16-byte aligned; returns the byte offset. */
  alloc(floats: number): number {
    const off = (this.top + 15) & ~15;
    this.top = off + floats * 4;
    const need = Math.ceil(this.top / 65536) - this.memory.buffer.byteLength / 65536;
    if (need > 0) this.memory.grow(need);
    if (this.f32.buffer !== this.memory.buffer) this.f32 = new Float32Array(this.memory.buffer);
    return off;
  }

  /** Current allocation mark, for release(). */
  mark(): number {
    return this.top;
  }

  /** Free everything allocated since `mark`. */
  release(mark: number): void {
    this.top = mark;
  }
}

/** The SIMD kernel on `heap`'s memory; throws where WebAssembly SIMD is unavailable. */
export function wasmSgemm(heap: Heap): Sgemm {
  const bytes = encodeModule({ sgemm: sgemmKernel() });
  if (!WebAssembly.validate(bytes)) throw new Error('WebAssembly SIMD is not supported');
  const inst = new WebAssembly.Instance(new WebAssembly.Module(bytes), { env: { memory: heap.memory } });
  // The module built above exports exactly this function.
  const exports = inst.exports as { sgemm: Sgemm };
  return exports.sgemm;
}

/**
 * Pack a K×N matrix given by `at(k, n)` into the panel layout sgemm reads,
 * at byte offset `dst` of `heap` (K·N floats; N a multiple of 8).
 */
export function packB(heap: Heap, dst: number, K: number, N: number, at: (k: number, n: number) => number): void {
  const H = heap.f32;
  let o = dst >> 2;
  for (let j = 0; j < N; j += 8) {
    for (let k = 0; k < K; k++) {
      for (let n = 0; n < 8; n++) H[o++] = at(k, j + n);
    }
  }
}
