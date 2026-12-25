/** repair.ts: the round trip that makes its training pairs, and the order its models run in. */

import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import { medianVoicedF0, NSF_HIFIGAN_MEL, repairShift, roundTrip, shiftTrack, shsPitch, synthVoice, trackF0, type ModelRunner } from '../src/index.ts';

const SR = 44100;
const { hop, bands } = NSF_HIFIGAN_MEL;
const { signal } = synthVoice({ sampleRate: SR, duration: 1, f0: 200 });

test('a round trip keeps the length and the pitch, and changes the sound', () => {
  for (const method of ['world', 'psola', 'whisp', 'hnm'] as const) {
    for (const st of [-9, 7]) {
      const out = roundTrip(signal, SR, st, { method });
      assert.equal(out.length, signal.length);
      const cents = 1200 * Math.log2(medianVoicedF0(shsPitch(out, SR)) / 200);
      assert.ok(Math.abs(cents) < 10, `${method} ${st} st: ${cents.toFixed(1)} cents off`);
      assert.ok(out.some((v, i) => Math.abs(v - signal[i]) > 1e-3));
    }
  }
});

test('shiftTrack follows a curve in time', () => {
  const track = trackF0(signal, SR);
  const curve = Float32Array.from(signal, (_, i) => (i < SR / 2 ? 0 : 12));
  const moved = shiftTrack(track, curve);
  track.f0.forEach((v, i) => assert.ok(Math.abs(moved.f0[i] - v * (i * track.hop < SR / 2 ? 1 : 2)) < 1e-3));
});

describe('repairShift', () => {
  const vocoder =
    (seen: { mel: Float32Array; f0: Float32Array }[]): ModelRunner =>
    async ({ mel, f0 }) => {
      seen.push({ mel: mel.data, f0: f0.data });
      return { waveform: { data: new Float32Array(f0.data.length * hop), dims: [1, f0.data.length * hop] } };
    };
  const repair: ModelRunner = async ({ mel }) => ({ repaired: { data: mel.data.map((v) => v - 100), dims: mel.dims } });

  test('the vocoder gets the repaired spectrogram and the shifted f0', async () => {
    const seen: { mel: Float32Array; f0: Float32Array }[] = [];
    const out = await repairShift(signal, SR, 12, { repair, vocoder: vocoder(seen) });
    assert.equal(out.length, signal.length);
    assert.equal(seen.length, 1);
    assert.equal(seen[0].mel.length, seen[0].f0.length * bands);
    assert.ok(seen[0].mel.every((v) => v < -80));
    assert.ok(Math.abs(seen[0].f0[seen[0].f0.length >> 1] - 400) < 8);
  });

  test('empty input, a method that moves formants, a model without the output', async () => {
    assert.equal((await repairShift(new Float32Array(0), SR, 1, { repair, vocoder: vocoder([]) })).length, 0);
    await assert.rejects(repairShift(signal, SR, 1, { repair, vocoder: vocoder([]) }, { shift: { method: 'pv' } }), RangeError);
    await assert.rejects(repairShift(signal, SR, 1, { repair: async ({ mel }) => ({ mel }), vocoder: vocoder([]) }), /no output "repaired"/);
  });
});
