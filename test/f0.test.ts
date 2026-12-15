/**
 * f0 trackers on synthetic voices with an exact f0 (bench/f0.ts scoring), and
 * the pluggable `f0` option of pitchShift.
 */

import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import { F0_METHODS, pitchShift, semitonesToRatio } from '../src/index.ts';
import { runTracker, summarise, syntheticF0Clips } from '../bench/f0.ts';
import { SIGNALS, SR, measureF0 } from './support.ts';

// 150 Hz +2 % vibrato, 220 Hz +3 %, 330 Hz +4 %; each with a 0.3 s noise segment.
const CLIPS = syntheticF0Clips().slice(1, 4);

describe('f0 trackers on synthetic voices', () => {
  for (const method of F0_METHODS) {
    test(method, (t) => {
      const s = summarise(runTracker(CLIPS, method, {}));
      t.diagnostic(`RPA ${s.rpa.toFixed(1)} %, median ${s.cents.toFixed(1)} c, V/UV ${s.vuv.toFixed(1)} %, ${s.msPerSec.toFixed(0)} ms/s`);
      assert.ok(s.rpa >= 99, `RPA ${s.rpa}`);
      assert.ok(s.cents < 10, `median ${s.cents} cents`);
      assert.ok(s.vuv < 10, `V/UV ${s.vuv} %`);
    });
  }
});

describe('pitchShift f0 option', () => {
  const x = SIGNALS[0].signal;
  for (const f0 of ['swiftf0', 'harvest'] as const) {
    test(`psola +4 st with ${f0}`, () => {
      const y = pitchShift(x, SR, 4, { method: 'psola', f0 });
      const target = SIGNALS[0].nominal * semitonesToRatio(4);
      const err = measureF0(y) / target - 1;
      assert.ok(Math.abs(err) < 0.03, `f0 error ${(err * 100).toFixed(2)} %`);
    });
  }
});
