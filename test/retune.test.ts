/**
 * Real-voice retune: every method pitches the flat C4 take of the fixture onto
 * the melody (one call, per-sample curve) and must land on the notes.
 */

import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { PITCH_SHIFT_METHODS } from '../src/index.ts';
import { loadRetuneFixture, targetF0, retuneNative, scoreRetune } from '../bench/retune.ts';
import { saveAudio } from './support.ts';

const fx = loadRetuneFixture(fileURLToPath(new URL('./fixtures/teto-apple/', import.meta.url)));
const midi = targetF0(fx, 'midi');

describe('retune the flat take to the melody', () => {
  for (const method of PITCH_SHIFT_METHODS) {
    test(method, (t) => {
      const y = retuneNative(fx, midi, { method });
      saveAudio(`retune_midi_${method}`, y);
      assert.equal(y.length, fx.flat.length);
      assert.ok(y.every(Number.isFinite), 'non-finite samples');
      const s = scoreRetune(fx, midi, y);
      t.diagnostic(
        `${s.targetCents.toFixed(1)} cents, GPE ${s.targetGpePct.toFixed(1)} %, V/UV vs sung ${s.vuvVsSungPct.toFixed(1)} %, ` +
          `env LSD ${s.envelopeLsdDb.toFixed(2)} dB`,
      );
      assert.ok(s.targetCents < 10, `median |cents| ${s.targetCents}`);
      assert.ok(s.targetGpePct < 20, `gross pitch error ${s.targetGpePct} %`);
    });
  }

  test('lpc keeps the excitation periodic on large shifts', () => {
    // Jittery pitch marks (period-to-period flips between peaks) left ~20–30 %
    // of frames unvoiced; with the marks regularised lpc stays near psola.
    const s = scoreRetune(fx, midi, retuneNative(fx, midi, { method: 'lpc' }));
    assert.ok(s.vuvVsSungPct < 25, `V/UV mismatch ${s.vuvVsSungPct} %`);
  });
});
