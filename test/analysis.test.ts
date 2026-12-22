import { test } from 'node:test';
import assert from 'node:assert/strict';
import { encodeWav, decodeWav, lpcShift, synthVoice, yin } from '../src/index.ts';
import { f0Scores } from '../bench/metrics.ts';
import { SR, F1_TRUE, SIGNALS, measureF0, estimateF1, maxAbsDiff, saveAudio } from './support.ts';

for (const s of SIGNALS) {
  test(`input ${s.name}: measured f0 and F1 match the synthesis`, (t) => {
    const f0 = measureF0(s.signal);
    const f1 = estimateF1(s.signal);
    t.diagnostic(`YIN median f0 ${f0.toFixed(1)} Hz (nominal ${s.nominal}), F1 ${f1} Hz (true ${F1_TRUE})`);
    assert.ok(Math.abs(f0 / s.nominal - 1) < 0.01, `f0 ${f0}`);
    assert.ok(Math.abs(f1 / F1_TRUE - 1) < 0.1, `F1 ${f1}`);
    saveAudio(`${s.name}_input`, s.signal);
  });
}

test('WAV float32 round trip is exact', () => {
  const x = SIGNALS[0].signal;
  const back = decodeWav(encodeWav(x, SR, 'float32'));
  assert.equal(back.sampleRate, SR);
  assert.equal(maxAbsDiff(back.channels[0], x), 0);
});

test('WAV pcm16 round trip is within one LSB', () => {
  const x = SIGNALS[0].signal;
  const back = decodeWav(encodeWav(x, SR, 'pcm16'));
  assert.ok(maxAbsDiff(back.channels[0], x) < 1 / 16384);
});

test('LPC analysis/synthesis is the identity at ratio 1', () => {
  const x = SIGNALS[0].signal;
  const err = maxAbsDiff(lpcShift(x, SR, 1, { residualShifter: 'pv' }), x);
  assert.ok(err < 1e-4, `max err ${err}`);
});

test('LPC keeps a high voice periodic when shifted down', () => {
  // With sampleRate/1000 + 4 poles the filter takes the 600 Hz harmonics themselves and the shift is lost.
  const x = synthVoice({ sampleRate: SR, f0: 600, vibratoDepth: 0.02, vibratoRate: 5.5 }).signal;
  const range = { fmin: 100, fmax: 900 };
  const y = lpcShift(x, SR, 2 ** (-7 / 12));
  const { grossPitchErrorPct } = f0Scores(yin(x, SR, range), yin(y, SR, range), 2 ** (-7 / 12));
  assert.ok(grossPitchErrorPct < 5, `gross pitch error ${grossPitchErrorPct} %`);
});
