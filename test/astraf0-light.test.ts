/**
 * astraf0-light.ts against the Python package, and around the edges: length,
 * sample rates, silence, bad input.
 */

import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { astraF0Light, resampleRate } from '../src/index.ts';
import { runTracker, summarise, syntheticF0Clips } from '../bench/f0.ts';
import { loadRetuneFixture } from '../bench/retune.ts';

const fx = loadRetuneFixture(fileURLToPath(new URL('./fixtures/teto-apple/', import.meta.url)));
const sung = resampleRate(fx.sung, fx.sampleRate, 16000);

describe('astraF0Light', () => {
  test('matches the package on a sung take', () => {
    // The package's library, as predict_raw calls it, on the same 16 kHz samples; ASTRAF0_BACKEND=sse2.
    const expected: [frame: number, hz: number, confidence: number][] = [
      [40, 277.464996, 0.948414],
      [104, 355.095703, 0.922543],
      [168, 444.498474, 0.893886],
      [232, 251.711792, 0.918845],
      [296, 314.184479, 0.712241],
      [360, 221.071945, 0.114791],
      [424, 298.269623, 0.899771],
      [488, 371.032257, 0.945408],
      [552, 278.22226, 0.818157],
      [616, 277.293457, 0.963306],
      [680, 248.745712, 0.913],
      [744, 261.111542, 0.051816],
    ];
    const track = astraF0Light(sung, 16000);
    assert.equal(track.f0.length, 753);
    assert.equal(track.voiced.reduce((a, b) => a + b, 0), 672);
    for (const [i, hz, confidence] of expected) {
      assert.ok(Math.abs(1200 * Math.log2(track.f0[i] / hz)) < 0.001, `frame ${i}: ${track.f0[i]} Hz, expected ${hz}`);
      assert.ok(Math.abs(track.confidence[i] - confidence) < 1e-5, `frame ${i}: confidence ${track.confidence[i]}, expected ${confidence}`);
    }
  });

  for (const sampleRate of [16000, 44100, 48000]) {
    test(`pitch and voicing of synthetic voices at ${sampleRate} Hz`, () => {
      const s = summarise(runTracker(syntheticF0Clips(sampleRate), 'astraf0-light', {}));
      assert.ok(s.rpa > 99.5 && s.cents < 2 && s.vuv < 2, JSON.stringify(s));
    });
  }

  test('pitch goes on across the windows of a long signal', () => {
    // 50 s in windows of 20 s: the same clip everywhere gives the same pitch.
    const clip = syntheticF0Clips(16000)[2].signal;
    const long = Float32Array.from({ length: 50 * 16000 }, (_, i) => clip[i % clip.length]);
    const { f0, voiced } = astraF0Light(long, 16000);
    assert.equal(f0.length, 5001);
    const period = clip.length / 160;
    for (let i = 20; i < 70; i++) {
      for (let k = 1; k < 25; k++) {
        const j = i + k * period;
        assert.ok(voiced[j] && Math.abs(1200 * Math.log2(f0[j] / f0[i])) < 20, `frame ${j}: ${f0[j]} Hz, expected ${f0[i]}`);
      }
    }
  });

  test('short and silent signals give one frame per 10 ms, unvoiced when silent', () => {
    for (const n of [0, 1, 159, 160, 1000, 16000]) {
      for (const x of [new Float32Array(n), sung.slice(20000, 20000 + n)]) {
        const track = astraF0Light(x, 16000);
        assert.equal(track.hop, 160);
        for (const values of [track.f0, track.voiced, track.confidence, track.aperiodicity]) {
          assert.equal(values.length, Math.floor(n / 160) + 1);
          assert.ok(values.every(Number.isFinite));
        }
        if (x.every((v) => v === 0)) assert.ok(track.voiced.every((v) => v === 0));
      }
    }
  });

  test('range, threshold and bad input', () => {
    const { f0, confidence } = astraF0Light(sung, 16000);
    const narrow = astraF0Light(sung, 16000, { fmin: 250, fmax: 350, threshold: 0.6 });
    narrow.voiced.forEach((v, i) => assert.equal(v === 1, confidence[i] > 0.6 && f0[i] >= 250 && f0[i] <= 350));
    assert.throws(() => astraF0Light(sung, 16000, { fmin: 400, fmax: 300 }), RangeError);
    assert.throws(() => astraF0Light(Float32Array.from(sung, (v, i) => (i === 50000 ? NaN : v)), 16000), /NaN/);
    // A failed call leaves the module usable.
    assert.deepEqual(astraF0Light(sung, 16000).f0, f0);
  });
});
