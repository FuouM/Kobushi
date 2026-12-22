/**
 * The faster WORLD code vs a frozen copy of the code it replaced
 * (test/reference/world, from commit 00f1b15), on both acceleration paths.
 *
 * CheapTrick, whose arithmetic is unchanged, must match bit for bit. The
 * other stages do the same computation in another order, so they are allowed
 * rounding-level differences:
 *   - Harvest computes its refinement window from a cosine table and takes the
 *     few harmonic bins it needs as direct sums instead of two full FFTs
 *     (f0 relative difference ≤ 1e-12; voicing must be identical).
 *   - D4C picks the lower half of the power spectrum with a selection instead
 *     of a sort, so that half is summed in a different order (≤ 1e-14).
 *   - Synthesis takes its minimum phase through real FFTs of half the size
 *     (≤ 1e-13).
 * The whole shift must keep the input length and differ by less than 1e-6.
 *
 * Also checks the FFT entry point WORLD now uses (FFT.transformInto) against
 * forward/inverse, and the SwiftF0 option for WORLD's f0.
 */

import { describe, test, after } from 'node:test';
import assert from 'node:assert/strict';
import { FFT, synthVoice, setAcceleration, worldShift, f0TrackToWorld, swiftF0, yin } from '../src/index.ts';
import { harvestRaw } from '../src/world/harvest.ts';
import { cheapTrick, getFFTSizeForCheapTrick } from '../src/world/cheaptrick.ts';
import { d4c } from '../src/world/d4c.ts';
import { worldSynthesis } from '../src/world/synthesis.ts';
import * as refHarvest from './reference/world/harvest.ts';
import * as refCheapTrick from './reference/world/cheaptrick.ts';
import * as refD4C from './reference/world/d4c.ts';
import * as refSynthesis from './reference/world/synthesis.ts';
import type { F0Track } from '../src/index.ts';

const SR = 44100;
const FRAME_MS = 5;

let wasm = true;
try {
  setAcceleration('wasm');
} catch {
  wasm = false;
}
setAcceleration('auto');
after(() => setAcceleration('auto'));

/** 1 s of the synthetic /a/ with vibrato (voiced, with an unvoiced noise stretch). */
const SIGNAL = synthVoice({ sampleRate: SR, f0: 220, vibratoDepth: 0.03, vibratoRate: 5.5, duration: 1 }).signal;

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  assert.equal(a.length, b.length);
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

function maxAbsDiff2(a: Float64Array[], b: Float64Array[]): number {
  assert.equal(a.length, b.length);
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, maxAbsDiff(a[i], b[i]));
  return m;
}

function random(n: number, seed: number): Float64Array {
  const out = new Float64Array(n);
  let s = seed >>> 0;
  for (let i = 0; i < n; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    out[i] = s / 2 ** 32 - 0.5;
  }
  return out;
}

const modes: ('js' | 'wasm')[] = wasm ? ['js', 'wasm'] : ['js'];

for (const mode of modes) {
  describe(`WORLD vs the pre-speed-up code (${mode})`, () => {
    const run = <T>(f: () => T): T => {
      setAcceleration(mode);
      try {
        return f();
      } finally {
        setAcceleration('auto');
      }
    };
    const x = SIGNAL;
    const f0New = run(() => harvestRaw(x, SR, { framePeriod: FRAME_MS }).f0);
    const f0Ref = run(() => refHarvest.harvestRaw(x, SR, { framePeriod: FRAME_MS }).f0);
    const n = f0Ref.length;
    const positions = new Float64Array(n);
    for (let i = 0; i < n; i++) positions[i] = (i * FRAME_MS) / 1000;
    const fftSize = getFFTSizeForCheapTrick(SR);

    test('Harvest: same voicing, f0 within 1e-12 relative', () => {
      assert.equal(f0New.length, n);
      let rel = 0;
      for (let i = 0; i < n; i++) {
        assert.equal(f0New[i] === 0, f0Ref[i] === 0, `voicing differs at frame ${i}`);
        if (f0Ref[i] !== 0) rel = Math.max(rel, Math.abs(f0New[i] - f0Ref[i]) / f0Ref[i]);
      }
      assert.ok(rel <= 1e-12, `max relative f0 difference ${rel}`);
    });

    // The later stages get the reference f0, so each is compared on its own.
    const spNew = run(() => cheapTrick(x, SR, positions, f0Ref, { fftSize }));
    const spRef = run(() => refCheapTrick.cheapTrick(x, SR, positions, f0Ref, { fftSize }));
    const apNew = run(() => d4c(x, SR, positions, f0Ref, fftSize));
    const apRef = run(() => refD4C.d4c(x, SR, positions, f0Ref, fftSize));

    test('CheapTrick: bit-identical', () => {
      assert.equal(maxAbsDiff2(spNew, spRef), 0);
    });

    test('D4C: within 1e-14', () => {
      const d = maxAbsDiff2(apNew, apRef);
      assert.ok(d <= 1e-14, `max difference ${d}`);
    });

    test('synthesis: within 1e-13', () => {
      const shifted = f0Ref.map((v) => v * 2 ** (4 / 12));
      const yNew = run(() => worldSynthesis(shifted, spRef, apRef, fftSize, FRAME_MS, SR, x.length));
      const yRef = run(() => refSynthesis.worldSynthesis(shifted, spRef, apRef, fftSize, FRAME_MS, SR, x.length));
      assert.equal(yNew.length, x.length);
      const d = maxAbsDiff(yNew, yRef);
      assert.ok(d <= 1e-13, `max difference ${d}`);
    });

    test('whole shift: same length, within 1e-6', () => {
      const ratio = 2 ** (-5 / 12);
      const yNew = run(() => worldShift(x, SR, ratio));
      const yRef = run(() => {
        const sp = refCheapTrick.cheapTrick(x, SR, positions, f0Ref, { fftSize });
        const ap = refD4C.d4c(x, SR, positions, f0Ref, fftSize);
        return Float32Array.from(refSynthesis.worldSynthesis(f0Ref.map((v) => v * ratio), sp, ap, fftSize, FRAME_MS, SR, x.length));
      });
      assert.equal(yNew.length, x.length);
      const d = maxAbsDiff(yNew, yRef);
      assert.ok(d < 1e-6, `max difference ${d}`);
    });
  });
}

describe('FFT.transformInto', () => {
  for (const mode of modes) {
    for (const size of [16, 64, 128, 2048]) {
      test(`matches forward/inverse bit for bit (${mode}, N = ${size})`, () => {
        setAcceleration(mode);
        try {
          const fft = new FFT(size);
          const re0 = random(size, size);
          const im0 = random(size, size + 1);
          for (const sign of [1, -1] as const) {
            const re = re0.slice();
            const im = im0.slice();
            if (sign === 1) {
              fft.forward(re, im);
            } else {
              fft.inverse(re, im);
              for (let i = 0; i < size; i++) {
                re[i] *= size;
                im[i] *= size;
              }
            }
            const inter = new Float64Array(2 * size);
            for (let i = 0; i < size; i++) {
              inter[2 * i] = re0[i];
              inter[2 * i + 1] = im0[i];
            }
            const split = new Float64Array(2 * size);
            split.set(re0);
            split.set(im0, size);
            for (const [src, interleaved] of [
              [inter, true],
              [split, false],
            ] as const) {
              const outRe = new Float64Array(size);
              const outIm = new Float64Array(size);
              fft.transformInto(src, interleaved, sign, outRe, outIm);
              if (sign === 1) {
                assert.deepEqual(outRe, re);
                assert.deepEqual(outIm, im);
              } else {
                // inverse() scales by 1/N; undoing that is exact only up to rounding.
                assert.ok(maxAbsDiff(outRe, re) <= 1e-12 && maxAbsDiff(outIm, im) <= 1e-12);
              }
            }
          }
        } finally {
          setAcceleration('auto');
        }
      });
    }
  }
});

describe('WORLD with SwiftF0 as the f0 source', () => {
  test('f0TrackToWorld interpolates inside voiced stretches and zeroes unvoiced frames', () => {
    // Track frames every 10 ms; WORLD frames every 5 ms.
    const tr: F0Track = {
      f0: Float32Array.from([100, 200, 300, 400, 0]),
      voiced: Uint8Array.from([1, 1, 1, 0, 0]),
      aperiodicity: new Float32Array(5),
      hop: 160,
      sampleRate: 16000,
    };
    const f0 = f0TrackToWorld(tr, 16000 * 0.05, 16000, 5);
    assert.deepEqual(Array.from(f0), [100, 150, 200, 250, 300, 0, 0, 0, 0, 0, 0]);
  });

  test("f0Method 'swiftf0' keeps the length and shifts the pitch", () => {
    const x = SIGNAL;
    const ratio = 2 ** (4 / 12);
    const y = worldShift(x, SR, ratio, { f0Method: 'swiftf0' });
    assert.equal(y.length, x.length);
    const median = (s: Float32Array) => {
      const tr = yin(s, SR, { fmin: 80, fmax: 900 });
      const v = Array.from(tr.f0).filter((_, i) => tr.voiced[i]).sort((a, b) => a - b);
      return v[v.length >> 1];
    };
    const got = median(y) / median(x);
    assert.ok(Math.abs(Math.log2(got / ratio)) * 1200 < 30, `pitch ratio ${got}, wanted ${ratio}`);
    // SwiftF0 itself must still see voice in the input.
    assert.ok(swiftF0(x, SR).voiced.some((v) => v === 1));
  });
});
