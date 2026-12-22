/**
 * Checks of the experimental cycle-plane shifter: pitch, formant and level,
 * unity ratio, pitch curves and inputs without a voice.
 */

import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import { cyclePlaneShift } from '../src/experimental/cycle-plane.ts';
import { semitonesToRatio, trackF0, yin } from '../src/index.ts';
import { mulberry32 } from '../src/synth.ts';
import { SR, SIGNALS, estimateF1, F1_TRUE, maxAbsDiff, measureF0, saveAudio } from './support.ts';

function noise(length: number, level: number): Float32Array {
  const rand = mulberry32(5);
  return Float32Array.from({ length }, () => level * (2 * rand() - 1));
}

const rms = (x: Float32Array) => Math.sqrt(x.reduce((sum, v) => sum + v * v, 0) / x.length);

describe('cycle-plane', () => {
  for (const { name, signal } of SIGNALS) {
    const f0Track = trackF0(signal, SR);
    const inputF0 = measureF0(signal);

    for (const st of [-7, 7, 12]) {
      test(`${name} ${st} st: pitch, formant, level and length`, (t) => {
        const y = cyclePlaneShift(signal, SR, semitonesToRatio(st), { f0Track });
        saveAudio(`cycle-plane_${name}_${st}`, y);
        assert.equal(y.length, signal.length);
        assert.ok(y.every(Number.isFinite));
        const cents = 1200 * Math.log2(measureF0(y) / inputF0) - 100 * st;
        const f1 = estimateF1(y);
        const level = 20 * Math.log10(rms(y) / rms(signal));
        t.diagnostic(`${cents.toFixed(2)} cents, F1 ${f1} Hz, level ${level.toFixed(2)} dB`);
        assert.ok(Math.abs(cents) < 3, `${cents} cents off`);
        // With harmonics further apart than F1/2 the estimate finds a harmonic, not the formant.
        if (measureF0(y) < F1_TRUE / 2) assert.ok(Math.abs(f1 / F1_TRUE - 1) < 0.15, `F1 ${f1} Hz`);
        assert.ok(Math.abs(level) < 4, `level ${level} dB`);
      });
    }

    test(`${name}: ratio 1 gives the input back`, (t) => {
      const breathy = noise(signal.length, 0.02).map((v, i) => v + signal[i]);
      for (const x of [signal, breathy]) {
        for (const ratio of [1, new Float32Array(x.length).fill(1)]) {
          const diff = maxAbsDiff(x, cyclePlaneShift(x, SR, ratio));
          t.diagnostic(`max diff ${diff.toExponential(1)}`);
          assert.ok(diff < 1e-5, `max diff ${diff}`);
        }
      }
    });
  }

  test('a pitch curve is followed on both sides of a jump', () => {
    const { signal } = SIGNALS[0];
    const jump = Math.round(0.4 * SR);
    const curve = Float32Array.from(signal, (_, i) => semitonesToRatio(i < jump ? -5 : 7));
    const track = yin(cyclePlaneShift(signal, SR, curve), SR, { fmin: 50, fmax: 900 });
    for (const [seconds, st] of [[0.2, -5], [0.6, 7]]) {
      const cents = 1200 * Math.log2(track.f0[Math.round((seconds * SR) / track.hop)] / 150) - 100 * st;
      assert.ok(Math.abs(cents) < 5, `${cents} cents off at ${seconds} s`);
    }
  });

  test('inputs without a voice: silence stays silent, noise passes unchanged', () => {
    for (const st of [-12, 7]) {
      const ratio = semitonesToRatio(st);
      assert.ok(cyclePlaneShift(new Float32Array(SR), SR, ratio).every((v) => v === 0));
      const x = noise(SR, 0.3);
      const unvoiced = trackF0(x, SR);
      unvoiced.voiced.fill(0);
      assert.ok(maxAbsDiff(x, cyclePlaneShift(x, SR, ratio, { f0Track: unvoiced })) < 1e-5);
      // With the tracker's own voicing decision.
      const y = cyclePlaneShift(x, SR, ratio);
      assert.equal(y.length, x.length);
      assert.ok(y.every(Number.isFinite));
      assert.ok(rms(y) < 2 * rms(x));
    }
  });

  test('short inputs keep their length', () => {
    for (const n of [0, 1, 37, 511, 4097]) {
      for (const st of [-12, 12]) {
        const y = cyclePlaneShift(SIGNALS[0].signal.slice(0, n), SR, semitonesToRatio(st));
        assert.equal(y.length, n);
        assert.ok(y.every(Number.isFinite));
      }
    }
  });

  test('bad arguments throw', () => {
    const x = new Float32Array(100);
    assert.throws(() => cyclePlaneShift(x, SR, 0), RangeError);
    assert.throws(() => cyclePlaneShift(x, SR, new Float32Array(99).fill(1)), /length/);
    assert.throws(() => cyclePlaneShift(x, SR, 2, { cycles: 1 }), RangeError);
  });
});
