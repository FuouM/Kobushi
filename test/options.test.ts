/**
 * Per-method options and presets (src/variants.ts).
 *
 * - Passing every option at its documented default, or the 'default' preset,
 *   gives bit-identical output to passing no options.
 * - Every option at its extremes (and every alternative choice) keeps the
 *   output length equal to the input length and finite.
 * - Every preset keeps the length and lands on the target pitch.
 * - formantShift moves F1 in the right direction without moving the pitch.
 * - Bad values are rejected with a RangeError.
 */

import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import {
  pitchShift,
  resolveOptions,
  synthVoice,
  yin,
  medianVoicedF0,
  PITCH_SHIFT_METHODS,
  METHOD_OPTIONS,
  METHOD_PRESETS,
  OPTION_GROUP,
  FORMANT_SHIFT_METHODS,
  WINDOW_SHAPES,
  makeWindow,
  hann,
} from '../src/index.ts';
import { SR, SIGNALS, estimateF1, maxAbsDiff, F1_TRUE } from './support.ts';

/** Short steady voice (0.6 s, f0 150 Hz) so the option sweep stays quick. */
const SHORT = synthVoice({ sampleRate: SR, f0: 150, duration: 0.6, noiseSegment: null }).signal;

function f0Of(y: Float32Array): number {
  return medianVoicedF0(yin(y.subarray(Math.round(0.1 * SR), Math.round(0.5 * SR)), SR, { fmin: 50, fmax: 900 }));
}

function rms(y: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < y.length; i++) s += y[i] * y[i];
  return Math.sqrt(s / y.length);
}

describe('windows', () => {
  test('hann matches the FFT module window exactly', () => {
    for (const n of [64, 1024]) {
      assert.equal(maxAbsDiff(makeWindow('hann', n), hann(n)), 0);
      assert.equal(maxAbsDiff(makeWindow('hann', n, false), hann(n, false)), 0);
    }
  });
  test('every shape is symmetric, peaks at the centre and is non-negative', () => {
    for (const shape of WINDOW_SHAPES) {
      const w = makeWindow(shape, 257, false);
      assert.ok(Math.abs(w[128] - 1) < 1e-9, shape);
      for (let i = 0; i < 257; i++) {
        assert.ok(w[i] >= -1e-12, `${shape}[${i}]`);
        assert.ok(Math.abs(w[i] - w[256 - i]) < 1e-12, `${shape} symmetric`);
      }
    }
  });
});

describe('defaults are unchanged', () => {
  const x = SIGNALS[0].signal.subarray(0, Math.round(0.8 * SR));
  for (const method of PITCH_SHIFT_METHODS) {
    test(method, () => {
      const base = pitchShift(x, SR, 5, { method });
      const group = OPTION_GROUP[method];
      const explicit: Record<string, unknown> = {};
      for (const spec of METHOD_OPTIONS[method]) if (spec.default !== undefined) explicit[spec.key] = spec.default;
      assert.equal(maxAbsDiff(pitchShift(x, SR, 5, { method, [group]: explicit }), base), 0, 'explicit defaults');
      assert.equal(maxAbsDiff(pitchShift(x, SR, 5, { method, preset: 'default' }), base), 0, "preset 'default'");
      assert.equal(maxAbsDiff(pitchShift(x, SR, 5, { method, formantShift: 1 }), base), 0, 'formantShift 1');
    });
  }
});

describe('every option keeps the length', () => {
  for (const method of PITCH_SHIFT_METHODS) {
    test(method, () => {
      const group = OPTION_GROUP[method];
      for (const spec of METHOD_OPTIONS[method]) {
        const values: unknown[] =
          spec.kind === 'number'
            ? spec.powerOfTwo && spec.max > 512
              ? [512, 8192]
              : [spec.min, spec.max]
            : spec.kind === 'choice'
              ? spec.choices.filter((c) => c !== spec.default)
              : [!spec.default];
        for (const v of values) {
          const name = `${method} ${spec.key}=${String(v)}`;
          let y: Float32Array;
          try {
            y = pitchShift(SHORT, SR, -5, { method, [group]: { [spec.key]: v } });
          } catch (e) {
            // The only rejection allowed at an option's own extreme is a
            // cross-option one (signalsmith interval must stay below block).
            assert.ok(e instanceof RangeError && method === 'signalsmith', `${name}: ${(e as Error).message}`);
            continue;
          }
          assert.equal(y.length, SHORT.length, name);
          assert.ok(y.every(Number.isFinite), `${name} finite`);
          // A gain of 0 mutes its part by design: muting the harmonics of a fully
          // voiced vowel leaves only the small residual.
          if (!(spec.key.endsWith('Gain') && v === 0)) assert.ok(rms(y) > 0.05 * rms(SHORT), `${name} not silent`);
        }
      }
    });
  }
});

describe('presets keep the length and the pitch', () => {
  for (const method of PITCH_SHIFT_METHODS) {
    test(method, () => {
      const xr = rms(SHORT);
      for (const preset of METHOD_PRESETS[method]) {
        for (const st of [5, -7]) {
          const name = `${method} ${preset.name} ${st}`;
          const y = pitchShift(SHORT, SR, st, { method, preset: preset.name });
          assert.equal(y.length, SHORT.length, name);
          assert.ok(y.every(Number.isFinite), `${name} finite`);
          const target = 150 * 2 ** (st / 12);
          const f = f0Of(y);
          assert.ok(Math.abs(f / target - 1) < 0.03, `${name}: f0 ${f.toFixed(1)} vs ${target.toFixed(1)}`);
          const r = rms(y) / xr;
          assert.ok(r > 0.3 && r < 3, `${name}: level ${r.toFixed(2)}`);
        }
      }
    });
  }
});

describe('formantShift', () => {
  const x = SIGNALS[0].signal;
  for (const method of FORMANT_SHIFT_METHODS) {
    test(method, () => {
      const up = pitchShift(x, SR, 0, { method, formantShift: 1.25 });
      const down = pitchShift(x, SR, 0, { method, formantShift: 0.8 });
      for (const [y, name] of [
        [up, 'up'],
        [down, 'down'],
      ] as const) {
        assert.equal(y.length, x.length, name);
        const f = f0Of(y);
        assert.ok(Math.abs(f / 150 - 1) < 0.03, `${method} ${name}: f0 ${f.toFixed(1)}`);
      }
      const f1Up = estimateF1(up);
      const f1Down = estimateF1(down);
      assert.ok(f1Up > F1_TRUE * 1.08, `${method} up: F1 ${f1Up.toFixed(0)}`);
      assert.ok(f1Down < F1_TRUE * 0.93, `${method} down: F1 ${f1Down.toFixed(0)}`);
    });
  }
});

describe('validation', () => {
  test('out-of-range, non-integer and non-power-of-two values throw', () => {
    assert.throws(() => pitchShift(SHORT, SR, 3, { method: 'pv', pv: { fftSize: 1000 } }), RangeError);
    assert.throws(() => pitchShift(SHORT, SR, 3, { method: 'pv', pv: { overlap: 1 } }), RangeError);
    assert.throws(() => pitchShift(SHORT, SR, 3, { method: 'psola', psola: { maxGrainPeriods: 99 } }), RangeError);
    assert.throws(() => pitchShift(SHORT, SR, 3, { method: 'lpc', lpc: { order: 12.5 } }), RangeError);
    assert.throws(
      () => pitchShift(SHORT, SR, 3, { method: 'wsola', wsola: { similarity: 'nope' as never } }),
      RangeError,
    );
    assert.throws(() => pitchShift(SHORT, SR, 3, { method: 'psola', preset: 'no-such-preset' }), RangeError);
  });
  test('formantShift is rejected by methods that cannot move formants', () => {
    for (const method of ['wsola', 'pv'] as const) {
      assert.throws(() => pitchShift(SHORT, SR, 3, { method, formantShift: 1.2 }), RangeError, method);
    }
  });
  test('presets merge under explicit options', () => {
    const o = resolveOptions('pv', { preset: 'hi-res', pv: { overlap: 4 } });
    assert.equal(o.pv?.fftSize, 4096);
    assert.equal(o.pv?.overlap, 4);
  });
});
