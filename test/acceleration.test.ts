/**
 * WebAssembly SIMD kernels vs the JavaScript path.
 *
 * The kernels (src/wasm/kernels.ts) do the same arithmetic as the JavaScript
 * loops, in the same order and without fused multiply-add, so every method
 * must give bit-identical output on both paths — not just close. The new
 * radix-4 FFT is also checked against a direct DFT and against the radix-2
 * transform it replaced.
 *
 * The WebAssembly half is skipped where WebAssembly SIMD is unavailable.
 */

import { describe, test, after } from 'node:test';
import assert from 'node:assert/strict';
import {
  FFT,
  pitchShift,
  trackF0,
  setAcceleration,
  getAcceleration,
  synthVoice,
  PITCH_SHIFT_METHODS,
  F0_METHODS,
} from '../src/index.ts';
import { SR } from './support.ts';

let wasm = true;
try {
  setAcceleration('wasm');
} catch {
  wasm = false;
}
setAcceleration('auto');
after(() => setAcceleration('auto'));

function random(n: number, seed: number): Float64Array {
  const out = new Float64Array(n);
  let s = seed >>> 0;
  for (let i = 0; i < n; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    out[i] = s / 2 ** 32 - 0.5;
  }
  return out;
}

/** The radix-2 transform this FFT replaced (forward only), for reference. */
function radix2(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    for (let s = 0; s < n; s += len) {
      for (let k = 0; k < len / 2; k++) {
        const a = (-2 * Math.PI * k) / len;
        const wr = Math.cos(a);
        const wi = Math.sin(a);
        const p = s + k;
        const q = p + len / 2;
        const xr = re[q] * wr - im[q] * wi;
        const xi = re[q] * wi + im[q] * wr;
        re[q] = re[p] - xr;
        im[q] = im[p] - xi;
        re[p] += xr;
        im[p] += xi;
      }
    }
  }
}

function run<T>(mode: 'js' | 'wasm', f: () => T): T {
  setAcceleration(mode);
  try {
    return f();
  } finally {
    setAcceleration('auto');
  }
}

function assertIdentical(a: ArrayLike<number>, b: ArrayLike<number>, what: string): void {
  assert.equal(a.length, b.length, `${what}: length`);
  for (let i = 0; i < a.length; i++) {
    if (!Object.is(a[i], b[i])) assert.fail(`${what}: sample ${i} differs (${a[i]} vs ${b[i]})`);
  }
}

describe('FFT', () => {
  test('matches a direct DFT and the old radix-2 transform', () => {
    for (const n of [1, 2, 4, 8, 32, 128, 512]) {
      const re = random(n, n);
      const im = random(n, n + 1);
      const fr = re.slice();
      const fi = im.slice();
      run('js', () => new FFT(n).forward(fr, fi));
      const rr = re.slice();
      const ri = im.slice();
      radix2(rr, ri);
      for (let k = 0; k < n; k++) {
        let sr = 0;
        let si = 0;
        for (let j = 0; j < n; j++) {
          const a = (-2 * Math.PI * ((k * j) % n)) / n;
          sr += re[j] * Math.cos(a) - im[j] * Math.sin(a);
          si += re[j] * Math.sin(a) + im[j] * Math.cos(a);
        }
        assert.ok(Math.abs(fr[k] - sr) < 1e-12 * n && Math.abs(fi[k] - si) < 1e-12 * n, `n=${n} bin ${k} vs DFT`);
        assert.ok(Math.abs(fr[k] - rr[k]) < 1e-13 * n && Math.abs(fi[k] - ri[k]) < 1e-13 * n, `n=${n} bin ${k} vs radix-2`);
      }
    }
  });

  test('inverse(forward(x)) returns x', () => {
    for (const n of [64, 1024, 8192]) {
      const re = random(n, 7);
      const im = random(n, 8);
      const a = re.slice();
      const b = im.slice();
      const f = new FFT(n);
      f.forward(a, b);
      f.inverse(a, b);
      for (let i = 0; i < n; i++) assert.ok(Math.abs(a[i] - re[i]) < 1e-14 && Math.abs(b[i] - im[i]) < 1e-14);
    }
  });

  test('WebAssembly and JavaScript transforms are identical', { skip: !wasm && 'no WebAssembly SIMD' }, () => {
    for (const n of [64, 128, 256, 2048, 4096, 32768]) {
      const f = new FFT(n);
      const out = (['js', 'wasm'] as const).map((mode) =>
        run(mode, () => {
          const re = random(n, n);
          const im = random(n, 3 * n);
          f.forward(re, im);
          const r2 = re.slice();
          const i2 = im.slice();
          f.inverse(r2, i2);
          return [re, im, r2, i2];
        }),
      );
      for (let q = 0; q < 4; q++) assertIdentical(out[0][q], out[1][q], `n=${n} part ${q}`);
    }
  });
});

describe('WebAssembly vs JavaScript, end to end', { skip: !wasm && 'no WebAssembly SIMD' }, () => {
  const x = synthVoice({ sampleRate: SR, f0: 180, duration: 1, vibratoDepth: 0.02, vibratoRate: 5 }).signal;

  test('the active backend is WebAssembly here', () => {
    assert.equal(getAcceleration(), 'wasm');
  });

  for (const method of PITCH_SHIFT_METHODS) {
    test(`pitchShift ${method}: identical output, same length`, () => {
      const [a, b] = (['js', 'wasm'] as const).map((mode) => run(mode, () => pitchShift(x, SR, 5, { method })));
      assert.equal(a.length, x.length);
      assertIdentical(a, b, method);
    });
  }

  for (const method of F0_METHODS) {
    test(`trackF0 ${method}: identical track`, () => {
      const [a, b] = (['js', 'wasm'] as const).map((mode) => run(mode, () => trackF0(x, SR, method)));
      assertIdentical(a.f0, b.f0, `${method} f0`);
      assertIdentical(a.voiced, b.voiced, `${method} voiced`);
    });
  }
});
