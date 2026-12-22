/**
 * The signal kernels (src/wasm/signal.ts): each against a plain loop, and the
 * WebAssembly path bit for bit against the JavaScript one.
 */

import { describe, test, after } from 'node:test';
import assert from 'node:assert/strict';
import { setAcceleration } from '../src/index.ts';
import { mulberry32 } from '../src/synth.ts';
import { signalModuleBytes, kernelModuleBytes } from '../src/wasm/kernels.ts';
import { withArena } from '../src/wasm/signal.ts';

let wasm = true;
try {
  setAcceleration('wasm');
} catch {
  wasm = false;
}
after(() => setAcceleration('auto'));

const noise = (n: number, seed: number) => {
  const rnd = mulberry32(seed);
  return Float64Array.from({ length: n }, () => 2 * rnd() - 1);
};

/** The result on both paths; asserts they are identical and returns it. */
function both(f: () => number[]): number[] {
  setAcceleration('js');
  const js = f();
  if (wasm) {
    setAcceleration('wasm');
    assert.deepEqual(f(), js);
  }
  return js;
}

const close = (a: number, b: number, tol: number, what: string) => assert.ok(Math.abs(a - b) <= tol, `${what}: ${a} vs ${b}`);

describe('signal kernels', () => {
  test('the modules stay below the 4 KB browsers always compile synchronously', () => {
    assert.ok(kernelModuleBytes().length < 4096 && signalModuleBytes().length < 4096);
  });

  test('dot32 / dot64 match a plain loop for every length and offset', () => {
    const x = noise(100, 1);
    const y = noise(100, 2);
    for (const n of [0, 1, 3, 4, 7, 8, 33, 90]) {
      for (const [i, j] of [[0, 0], [1, 3], [5, 2]]) {
        const [a, b] = both(() => withArena((m) => [m.dot32(m.f32(x), i, m.f32(y), j, n), m.dot64(m.f64(x), i, m.f64(y), j, n)]));
        let p32 = 0;
        let p64 = 0;
        for (let k = 0; k < n; k++) {
          p32 += Math.fround(x[i + k]) * Math.fround(y[j + k]);
          p64 += x[i + k] * y[j + k];
        }
        close(a, p32, 1e-13, `dot32 n=${n}`);
        close(b, p64, 1e-13, `dot64 n=${n}`);
      }
    }
  });

  test('sinc matches a plain loop, at and beyond the edges, fixed and following cutoff', () => {
    const x = Float32Array.from(noise(60, 3));
    const HW = 4;
    const RES = 16;
    const table = Float32Array.from({ length: HW * RES + 2 }, (_, i) => Math.cos(i / 9) * Math.max(0, 1 - i / (HW * RES)));
    const tau = Float64Array.from({ length: 81 }, (_, i) => -8 + i * (i < 40 ? 0.93 : 1.31) - (i < 40 ? 0 : 15.2));
    for (const fixed of [0, 0.8, 0.21]) {
      const got = both(() =>
        withArena((m) => {
          const out = m.f32(80);
          m.sinc(out, m.f32(x), m.f32(table), m.f64(tau), 80, HW, fixed, 0.94, RES);
          return Array.from(out.data);
        }),
      );
      for (let i = 0; i < 80; i++) {
        const fc = fixed || Math.min(1, 1 / (tau[i + 1] - tau[i])) * 0.94;
        let s = 0;
        for (let k = 0; k < 60; k++) {
          const v = Math.abs(tau[i] - k) * fc * RES;
          if (v >= HW * RES) continue;
          const f = Math.floor(v);
          s += x[k] * (table[f] + (v - f) * (table[f + 1] - table[f]));
        }
        close(got[i], s * fc, 1e-6, `sinc fc=${fixed} i=${i}`);
      }
    }
  });

  test('bank matches Σ (a + s·da)·cos(kφ + ψ + s·dψ)', () => {
    const [W, K, n] = [12, 12, 50];
    const r = noise(4 * W, 5);
    const phi = Float64Array.from({ length: n }, (_, s) => 0.3 + 0.05 * s);
    const got = both(() =>
      withArena((m) => {
        const out = m.f64(n);
        const state = m.f64([
          ...r.subarray(0, W),
          ...r.subarray(W, 2 * W),
          ...r.subarray(2 * W, 3 * W).map(Math.cos),
          ...r.subarray(2 * W, 3 * W).map(Math.sin),
          ...r.subarray(3 * W).map(Math.cos),
          ...r.subarray(3 * W).map(Math.sin),
        ]);
        m.bank(out, m.f64(phi.map(Math.cos)), m.f64(phi.map(Math.sin)), n, state, W, K);
        return Array.from(out.data);
      }),
    );
    for (let s = 0; s < n; s++) {
      let v = 0;
      for (let k = 0; k < K; k++) v += (r[k] + s * r[W + k]) * Math.cos((k + 1) * phi[s] + r[2 * W + k] + s * r[3 * W + k]);
      close(got[s], v, 1e-10, `bank s=${s}`);
    }
  });

  test('blocks survive memory growth and are released in order', () => {
    both(() =>
      withArena((m) => {
        const a = m.f64([1, 2, 3, 4, 5]);
        withArena((q) => q.f64(3_000_000));
        const big = m.f32(4_000_000);
        const again = m.f64([1, 1, 1, 1, 1]);
        assert.equal(big.data[3_999_999], 0);
        assert.deepEqual(Array.from(a.data), [1, 2, 3, 4, 5]);
        return [m.dot64(a, 0, again, 0, 5)];
      }),
    );
  });
});
