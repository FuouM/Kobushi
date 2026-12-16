/**
 * The UTMOS port's float32 GEMM (bench/utmos/gemm.ts): the WebAssembly SIMD
 * kernel must match its JavaScript reference bit for bit, and both must
 * compute C += A·B for strided, overlapping A rows (convolution windows),
 * ragged M and K, and a C row stride wider than N.
 *
 * Skipped where WebAssembly SIMD is unavailable.
 */

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Heap, jsSgemm, packB, wasmSgemm, type Sgemm } from '../bench/utmos/gemm.ts';

function random(n: number, seed: number): Float32Array {
  const out = new Float32Array(n);
  let s = seed >>> 0;
  for (let i = 0; i < n; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    out[i] = s / 2 ** 32 - 0.5;
  }
  return out;
}

let wasm: Sgemm | null = null;
const heap = new Heap();
try {
  wasm = wasmSgemm(heap);
} catch {
  wasm = null;
}

test('wasm sgemm equals the JavaScript reference and the exact product', { skip: wasm === null }, () => {
  const js = jsSgemm(heap);
  // [M, K, N, lda, ldc]: square, ragged M and K > KC, conv-style overlapping rows, wide C.
  const cases: [number, number, number, number, number][] = [
    [8, 64, 16, 64, 16],
    [7, 300, 24, 300, 24],
    [13, 1536, 8, 1024, 40],
    [1, 513, 32, 513, 32],
  ];
  for (const [M, K, N, lda, ldc] of cases) {
    const aData = random((M - 1) * lda + K, M * 7 + K);
    const bData = random(K * N, N * 3 + K);
    const seed = random(M * ldc, M + N);
    const a = heap.alloc(aData.length);
    const b = heap.alloc(K * N);
    const c1 = heap.alloc(M * ldc);
    const c2 = heap.alloc(M * ldc);
    const H = heap.f32;
    H.set(aData, a >> 2);
    packB(heap, b, K, N, (k, n) => bData[k * N + n]);
    H.set(seed, c1 >> 2);
    H.set(seed, c2 >> 2);
    wasm!(c1, a, b, M, K, N, lda, ldc);
    js(c2, a, b, M, K, N, lda, ldc);
    assert.deepEqual(H.subarray(c1 >> 2, (c1 >> 2) + M * ldc), H.subarray(c2 >> 2, (c2 >> 2) + M * ldc));
    for (let i = 0; i < M; i++) {
      for (let n = 0; n < ldc; n++) {
        let want = seed[i * ldc + n];
        if (n < N) for (let k = 0; k < K; k++) want += aData[i * lda + k] * bData[k * N + n];
        const got = H[(c1 >> 2) + i * ldc + n];
        assert.ok(Math.abs(got - want) <= 1e-4 * Math.sqrt(K), `M=${M} K=${K} (${i}, ${n}): ${got} vs ${want}`);
      }
    }
  }
});
