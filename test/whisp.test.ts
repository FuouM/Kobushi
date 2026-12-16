/**
 * WHiSP-specific checks: exact reconstruction at ratio 1, output length for
 * awkward inputs, and that every option keeps length and pitch.
 * The shared per-method checks (f0, F1, RMS, pitch curves) are in
 * pitch-shift.test.ts.
 */

import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import { pitchShift, whispShift, trackF0, synthVoice, type WhispOptions } from '../src/index.ts';
import { SR, SIGNALS, measureF0 } from './support.ts';

function maxAbsDiff(a: Float32Array, b: Float32Array): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

function breathyVoice(): Float32Array {
  const x = synthVoice({ sampleRate: SR, f0: 180, vibratoDepth: 0.03, vibratoRate: 5.5 }).signal;
  let s = 7;
  const rand = () => {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296 - 0.5;
  };
  const y = new Float32Array(x.length + Math.round(0.3 * SR)); // voice, then 0.3 s of noise only
  for (let i = 0; i < y.length; i++) y[i] = (x[i] ?? 0) + 0.04 * rand();
  return y;
}

describe('whisp', () => {
  test('ratio 1 reconstructs the input (clean, breathy, with an unvoiced tail)', () => {
    for (const x of [SIGNALS[0].signal, breathyVoice()]) {
      const y = pitchShift(x, SR, 0, { method: 'whisp' });
      assert.equal(y.length, x.length);
      assert.ok(maxAbsDiff(x, y) < 1e-5, `max diff ${maxAbsDiff(x, y)}`);
    }
  });

  test('output length equals input length for short, odd and silent inputs', () => {
    const voice = SIGNALS[0].signal;
    for (const n of [0, 1, 37, 511, 4097, 22051]) {
      for (const st of [-12, 7]) {
        const x = voice.subarray(0, n);
        const y = pitchShift(x, SR, st, { method: 'whisp' });
        assert.equal(y.length, n);
        assert.ok(y.every(Number.isFinite));
      }
    }
    const silent = new Float32Array(SR);
    const y = pitchShift(silent, SR, 5, { method: 'whisp' });
    assert.equal(y.length, silent.length);
    assert.ok(y.every((v) => v === 0));
  });

  const variants: WhispOptions[] = [
    { phase: 'nearest' },
    { phase: 'source-filter' },
    { warp: false },
    { residual: 'pitch-sync' },
    { refineF0: false },
    { periods: 4 },
    { loudnessCompensation: false },
  ];
  for (const v of variants) {
    test(`option ${JSON.stringify(v)} keeps length and hits the target pitch`, () => {
      const x = breathyVoice();
      const track = trackF0(x, SR, 'yin');
      for (const st of [-7, 7]) {
        const y = whispShift(x, SR, Math.pow(2, st / 12), { ...v, f0Track: track });
        assert.equal(y.length, x.length);
        assert.ok(y.every(Number.isFinite));
        const f = measureF0(y.subarray(0, Math.round(1.5 * SR)));
        const want = 180 * Math.pow(2, st / 12);
        assert.ok(Math.abs(f / want - 1) < 0.03, `${f.toFixed(1)} Hz, want ${want.toFixed(1)}`);
      }
    });
  }
});
