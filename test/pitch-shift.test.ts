/**
 * End-to-end tests for every pitch-shift method.
 *
 * For each signal × method × shift: output length, finite samples, output RMS
 * within ×0.5–×2 of the input's (a peak bound would reject WORLD, whose
 * minimum-phase pulses at −12 st have a crest factor near 5 at unchanged RMS),
 * YIN median f0 of the voiced parts within ±3 % of target; for
 * formant-preserving methods F1 within ±15 % of 700 Hz whenever the target f0
 * is ≤ 250 Hz. Above that the harmonics are too sparse (≥ 277 Hz apart around
 * a 700 Hz formant) for any envelope estimator to place F1 reliably, so F1 is
 * only reported, next to the same estimator applied to a signal synthesised
 * directly at the target f0 ("ideal"). For wsola / pv, F1 is expected to move
 * to 700·ratio and is reported, not asserted.
 */

import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import {
  pitchShift,
  semitonesToRatio,
  synthVoice,
  yin,
  medianVoicedF0,
  PITCH_SHIFT_METHODS,
  type PitchShiftMethod,
} from '../src/index.ts';
import { mulberry32 } from '../src/synth.ts';
import { SR, F1_TRUE, SIGNALS, measureF0, estimateF1, saveAudio } from './support.ts';

const SHIFTS = [-12, -5, 4, 7, 12];
const PRESERVES_FORMANTS: Record<PitchShiftMethod, boolean> = {
  psola: true,
  wsola: false,
  pv: false,
  'pv-formant': true,
  lpc: true,
  pghi: true,
  signalsmith: true,
  hnm: true,
  world: true,
  whisp: true,
  mix: false,
  drums: false,
};
const F0_TOL = 0.03;
const F1_TOL = 0.15;
/** Above this target f0 the F1 estimate is reported, not asserted. */
const F1_ASSERT_MAX_F0 = 250;

for (const s of SIGNALS) {
  describe(s.name, () => {
    const f1Ideal = SHIFTS.map((st) =>
      estimateF1(synthVoice({ sampleRate: SR, f0: s.nominal * semitonesToRatio(st), vibratoDepth: s.vibrato, vibratoRate: 5.5 }).signal),
    );
    for (const method of PITCH_SHIFT_METHODS) {
      for (const [k, st] of SHIFTS.entries()) {
        test(`${method} ${st > 0 ? '+' : ''}${st} st`, (t) => {
          const x = s.signal;
          const t0 = performance.now();
          const y = pitchShift(x, SR, st, { method });
          const ms = performance.now() - t0;
          saveAudio(`${s.name}_${method}_${st}`, y);

          assert.equal(y.length, x.length);
          let peak = 0;
          let ey = 0;
          let ex = 0;
          for (let i = 0; i < y.length; i++) {
            assert.ok(Number.isFinite(y[i]), `non-finite sample at ${i}`);
            peak = Math.max(peak, Math.abs(y[i]));
            ey += y[i] * y[i];
            ex += x[i] * x[i];
          }
          const rmsRatio = Math.sqrt(ey / ex);
          assert.ok(rmsRatio > 0.5 && rmsRatio < 2, `RMS ratio ${rmsRatio.toFixed(3)}`);

          const target = s.nominal * semitonesToRatio(st);
          const f0 = measureF0(y);
          const err = f0 / target - 1;
          const f1 = estimateF1(y);
          const f1Expected = PRESERVES_FORMANTS[method] ? F1_TRUE : Math.round(F1_TRUE * semitonesToRatio(st));
          t.diagnostic(
            `f0 ${f0.toFixed(1)} / ${target.toFixed(1)} Hz (${(err * 100).toFixed(2)} %), ` +
              `F1 ${f1} Hz (expected ${f1Expected}, ideal ${f1Ideal[k]}), peak ${peak.toFixed(2)}, ` +
              `${(ms / (x.length / SR)).toFixed(0)} ms per second of audio`,
          );

          assert.ok(Math.abs(err) <= F0_TOL, `f0 ${f0.toFixed(1)} vs target ${target.toFixed(1)}`);
          if (PRESERVES_FORMANTS[method] && target <= F1_ASSERT_MAX_F0) {
            assert.ok(Math.abs(f1 / F1_TRUE - 1) <= F1_TOL, `F1 ${f1} Hz not within 15 % of ${F1_TRUE}`);
          }
        });
      }
    }
  });
}

describe('pitch curve 0 → +7 st', () => {
  const x = SIGNALS[0].signal;
  const curve = new Float32Array(x.length);
  for (let i = 0; i < x.length; i++) curve[i] = (7 * i) / x.length;
  for (const method of PITCH_SHIFT_METHODS) {
    test(method, (t) => {
      const y = pitchShift(x, SR, curve, { method });
      assert.equal(y.length, x.length);
      assert.ok(y.every(Number.isFinite), 'non-finite samples');
      const tail = y.subarray(Math.round(1.5 * SR), Math.round(1.9 * SR));
      const tailF0 = medianVoicedF0(yin(tail, SR, { fmin: 50, fmax: 900 }));
      const expected = 150 * semitonesToRatio((7 * 1.7) / 2);
      t.diagnostic(`f0 around 1.7 s = ${tailF0.toFixed(1)} Hz (expected ≈ ${expected.toFixed(1)})`);
      assert.ok(Math.abs(tailF0 / expected - 1) < 0.05);
    });
  }
});

describe('inputs with no f0: finite output of the same level', () => {
  const voice = SIGNALS[0].signal;
  const n = SR;
  const noise = new Float32Array(n);
  const random = mulberry32(5);
  for (let i = 0; i < n; i++) noise[i] = (random() - 0.5) * 0.2;
  const lateVoice = new Float32Array(n);
  lateVoice.set(voice.subarray(0, n >> 1), n >> 1);
  const cases: [string, Float32Array][] = [
    ['silence then voice', lateVoice],
    ['white noise', noise],
    ['digital silence', new Float32Array(n)],
  ];
  const rms = (v: Float32Array) => Math.sqrt(v.reduce((a, s) => a + s * s, 0) / v.length);
  for (const [name, x] of cases) {
    for (const method of PITCH_SHIFT_METHODS) {
      for (const st of [-7, 7]) {
        test(`${name}, ${method} ${st} st`, () => {
          const y = pitchShift(x, SR, st, { method });
          assert.equal(y.length, x.length);
          assert.ok(y.every(Number.isFinite), 'non-finite samples');
          const ratio = rms(y) / (rms(x) || 1);
          // WORLD's spectral floor leaves noise near −160 dBFS.
          if (rms(x) === 0) assert.ok(rms(y) < 1e-6, `RMS ${rms(y)}`);
          else assert.ok(ratio > 0.4 && ratio < 2.5, `RMS ratio ${ratio.toFixed(3)}`);
        });
      }
    }
  }
});

describe('a constant curve matches the constant shift', () => {
  const x = SIGNALS[0].signal;
  const curve = new Float32Array(x.length).fill(7);
  for (const method of PITCH_SHIFT_METHODS) {
    test(method, () => {
      const fromCurve = measureF0(pitchShift(x, SR, curve, { method }));
      const fromConstant = measureF0(pitchShift(x, SR, 7, { method }));
      assert.ok(Math.abs(fromCurve / fromConstant - 1) < 0.005, `${fromCurve} vs ${fromConstant}`);
    });
  }
});
