/**
 * WHiSP-specific checks: exact reconstruction at ratio 1, output length for
 * awkward inputs, and that every option keeps length and pitch.
 * The shared per-method checks (f0, F1, RMS, pitch curves) are in
 * pitch-shift.test.ts.
 */

import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import { pitchShift, whispShift, whispDecompose, trackF0, synthVoice, type WhispOptions } from '../src/index.ts';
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

  test('whispDecompose: parts sum to the input, a clean voice is harmonic, a noise burst is residual', () => {
    for (const s of SIGNALS) {
      const x = s.signal;
      const d = whispDecompose(x, SR, { f0Track: trackF0(x, SR) });
      assert.equal(d.harmonic.length, x.length);
      assert.equal(d.residual.length, x.length);
      assert.equal(d.voiced.length, x.length);
      let sumError = 0;
      for (let i = 0; i < x.length; i++) sumError = Math.max(sumError, Math.abs(d.harmonic[i] + d.residual[i] - x[i]));
      assert.ok(sumError < 1e-6, `${s.name}: harmonic + residual differs from the input by ${sumError}`);

      // Steady voiced stretch: nearly everything is in the harmonic part.
      let er = 0;
      let ex = 0;
      for (let i = Math.round(0.2 * SR); i < Math.round(0.6 * SR); i++) {
        er += d.residual[i] ** 2;
        ex += x[i] ** 2;
        assert.equal(d.voiced[i], 1, `${s.name}: sample ${i} not marked voiced`);
      }
      const residualDb = 10 * Math.log10(er / ex);
      assert.ok(residualDb < -30, `${s.name}: residual ${residualDb.toFixed(1)} dB re input in a clean voiced stretch`);

      // Inside the unvoiced noise burst (0.8–1.1 s): no harmonic part at all.
      for (let i = Math.round(0.85 * SR); i < Math.round(1.05 * SR); i++) {
        assert.equal(d.harmonic[i], 0, `${s.name}: harmonic part in the noise burst at ${i}`);
        assert.equal(d.residual[i], x[i]);
        assert.equal(d.voiced[i], 0);
      }
    }
    const empty = whispDecompose(new Float32Array(0), SR, { f0Track: trackF0(new Float32Array(SR), SR) });
    assert.equal(empty.harmonic.length + empty.residual.length + empty.voiced.length, 0);
  });

  test('detailPeriods: values other than 2, 4 or 8 throw', () => {
    const x = SIGNALS[0].signal.subarray(0, Math.round(0.2 * SR));
    for (const detailPeriods of [NaN, Infinity, -4, 0, 1, 3, 6, 16]) {
      assert.throws(() => pitchShift(x, SR, 3, { method: 'whisp', whisp: { detailPeriods } }), RangeError, String(detailPeriods));
    }
  });

  test('detailPeriods: absent equals 8, and is capped at periods', () => {
    const x = breathyVoice();
    const f0Track = trackF0(x, SR, 'yin');
    for (const periods of [4, 8]) {
      const y = whispShift(x, SR, 1.5, { periods, f0Track });
      assert.equal(maxAbsDiff(whispShift(x, SR, 1.5, { periods, detailPeriods: 8, f0Track }), y), 0, `periods ${periods}`);
    }
  });

  test('detailPeriods: a steady harmonic tone keeps the target f0 and the default level', () => {
    const f0 = 220;
    const x = new Float32Array(SR);
    for (let i = 0; i < x.length; i++) {
      for (let k = 1; k <= 12; k++) x[i] += (0.2 / k) * Math.sin((2 * Math.PI * k * f0 * i) / SR);
    }
    const f0Track = trackF0(x, SR, 'yin');
    // Away from the ends, where the windows run past the signal.
    const from = Math.round(0.2 * SR);
    const to = Math.round(0.8 * SR);
    const rms = (y: Float32Array) => Math.sqrt(y.reduce((s, v) => s + v * v, 0) / y.length);
    for (const st of [-7, 7]) {
      const ratio = 2 ** (st / 12);
      const base = rms(whispShift(x, SR, ratio, { f0Track }).subarray(from, to));
      for (const detailPeriods of [2, 4]) {
        const y = whispShift(x, SR, ratio, { detailPeriods, f0Track }).subarray(from, to);
        const name = `detailPeriods ${detailPeriods}, ${st} st`;
        // 0.5 % is under 9 cents: a steady tone leaves no pitch ambiguity.
        const f = measureF0(y);
        assert.ok(Math.abs(f / (f0 * ratio) - 1) < 0.005, `${name}: ${f.toFixed(1)} Hz`);
        // Stationary harmonics read the same amplitude through any window that
        // resolves them, so the level must match the 8-period one.
        const db = 20 * Math.log10(rms(y) / base);
        assert.ok(Math.abs(db) < 0.2, `${name}: ${db.toFixed(2)} dB`);
      }
    }
  });

  const variants: WhispOptions[] = [
    { phase: 'nearest' },
    { phase: 'source-filter' },
    { warp: false },
    { residual: 'pitch-sync' },
    { residual: 'remodulate' },
    { refineF0: false },
    { periods: 4 },
    { detailPeriods: 4 },
    { loudnessCompensation: false },
    { sourceTilt: false },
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
