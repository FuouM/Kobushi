import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import { pitchShift, type PitchShiftOptions } from '../src/index.ts';
import { fundamentalTilt } from '../src/voice-source.ts';
import { synthVoice } from '../src/synth.ts';

const SR = 44100;

/** Level of one frequency, dB, over the steady middle of the signal (Hann window). */
function levelAt(y: Float32Array, hz: number): number {
  const a = Math.round(0.2 * SR);
  const n = Math.round(0.4 * SR);
  let re = 0;
  let im = 0;
  for (let i = 0; i < n; i++) {
    const w = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / n);
    re += w * y[a + i] * Math.cos((2 * Math.PI * hz * i) / SR);
    im += w * y[a + i] * Math.sin((2 * Math.PI * hz * i) / SR);
  }
  return 10 * Math.log10(re * re + im * im + 1e-30);
}

describe('fundamental level on upward shifts', () => {
  test('nothing at or below ratio 1, continuous above, constant past an octave', () => {
    for (const r of [0.5, 0.9, 1]) assert.equal(fundamentalTilt(-2, -1, r), 0);
    assert.ok(Math.abs(fundamentalTilt(-2, -2, 1.0001)) < 1e-3);
    assert.equal(fundamentalTilt(-2, -1, 2), fundamentalTilt(-2, -1, 3));
    // flat envelope: 0.6 dB per semitone
    const db = (fundamentalTilt(-2, -2, Math.pow(2, 5 / 12)) * 20) / Math.LN10;
    assert.ok(Math.abs(db + 3) < 1e-9);
  });

  for (const method of ['whisp', 'hnm'] as const) {
    test(`${method}: only the fundamental moves, only going up`, () => {
      const f0 = 150;
      const x = synthVoice({ sampleRate: SR, f0, vibratoDepth: 0, seed: 1 }).signal;
      const opts = (sourceTilt: boolean): PitchShiftOptions => ({ method, [method]: { sourceTilt } });
      const down = [true, false].map((s) => pitchShift(x, SR, -5, opts(s)));
      assert.deepEqual(down[0], down[1]);
      const [on, off] = [true, false].map((s) => pitchShift(x, SR, 7, opts(s)));
      const f1 = f0 * Math.pow(2, 7 / 12);
      const d = [1, 2, 3, 4].map((k) => levelAt(on, k * f1) - levelAt(off, k * f1));
      assert.ok(d[0] < -3, `fundamental ${d[0].toFixed(1)} dB`);
      for (const v of d.slice(1)) assert.ok(Math.abs(v) < 0.1, `harmonics ${d.map((q) => q.toFixed(2)).join(' ')}`);
    });
  }
});
