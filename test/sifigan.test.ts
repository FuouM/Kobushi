/**
 * sifigan.ts around a stand-in model that returns its source signal: the
 * output is then the sine the network is driven with.
 */

import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import { medianVoicedF0, shsPitch, sifiGanShift, synthVoice, type ModelRunner } from '../src/index.ts';
import { envelopeToMelCepstrum } from '../src/sifigan.ts';

const passSource =
  (calls: number[] = []): ModelRunner =>
  async ({ features, f0, sine }) => {
    const n = f0.dims[1];
    calls.push(n);
    assert.deepEqual([features.dims, f0.dims, sine.dims], [[1, n, 43], [1, n], [1, n * 120]]);
    assert.deepEqual([features.data.length, f0.data.length, sine.data.length], [n * 43, n, n * 120]);
    assert.ok(features.data.every(Number.isFinite));
    return { waveform: { data: sine.data, dims: sine.dims } };
  };

test('mel-cepstrum matches SPTK', () => {
  // Two resonances over a floor; expected values from pysptk.sp2mc(order=39, alpha=0.466).
  const resonance = (f: number, centre: number, width: number) => 1 / (1 + ((f - centre) / width) ** 2);
  const power = Float64Array.from({ length: 513 }, (_, k) => {
    const f = (k * 24000) / 1024;
    return 1e-6 + resonance(f, 700, 120) + 0.3 * resonance(f, 2600, 200);
  });
  const c = envelopeToMelCepstrum(power, 39, 0.466);
  assert.equal(c.length, 40);
  for (const [i, v] of [
    [0, -2.042940878],
    [1, 1.432306283],
    [2, -0.496521733],
    [10, -0.082270425],
    [39, -0.000157885],
  ]) {
    assert.ok(Math.abs(c[i] - v) < 1e-8, `c${i} = ${c[i]}, expected ${v}`);
  }
});

describe('sifiGanShift', () => {
  for (const sampleRate of [24000, 44100, 48000]) {
    test(`pitch and length at ${sampleRate} Hz`, async () => {
      const { signal } = synthVoice({ sampleRate, duration: 1.013, f0: 200 });
      for (const st of [-7, 5]) {
        const ratio = 2 ** (st / 12);
        const out = await sifiGanShift(signal, sampleRate, ratio, passSource());
        assert.equal(out.length, signal.length);
        const cents = 1200 * Math.log2(medianVoicedF0(shsPitch(out, sampleRate)) / (200 * ratio));
        assert.ok(Math.abs(cents) < 10, `${st} st: ${cents.toFixed(1)} cents off`);
      }
    });
  }

  test('follows a pitch curve and a given f0 track', async () => {
    const sampleRate = 44100;
    const { signal } = synthVoice({ sampleRate, duration: 2, f0: 200 });
    const curve = Float32Array.from(signal, (_, i) => (i < sampleRate ? 1 : 1.5));
    for (const opts of [{}, { f0Track: shsPitch(signal, sampleRate) }]) {
      const shifted = shsPitch(await sifiGanShift(signal, sampleRate, curve, passSource(), opts), sampleRate);
      assert.ok(Math.abs(medianVoicedF0(shifted, 0.1 * sampleRate, 0.95 * sampleRate) - 200) < 2);
      assert.ok(Math.abs(medianVoicedF0(shifted, 1.05 * sampleRate, 1.9 * sampleRate) - 300) < 3);
    }
  });

  test('pieces join without a trace: the source runs on across cuts', async () => {
    const { signal } = synthVoice({ sampleRate: 24000, duration: 5, f0: 200 });
    const calls: number[] = [];
    const whole = await sifiGanShift(signal, 24000, 1.2, passSource());
    const pieces = await sifiGanShift(signal, 24000, 1.2, passSource(calls), { maxFrames: 400 });
    assert.ok(calls.length >= 3);
    whole.forEach((v, i) => assert.ok(Math.abs(v - pieces[i]) < 1e-6, `sample ${i}`));
  });

  test('formant shift reaches the features and not the pitch', async () => {
    const { signal } = synthVoice({ sampleRate: 24000, duration: 1, f0: 200 });
    const seen: Record<string, Float32Array>[] = [];
    const record: ModelRunner = async (inputs) => {
      seen.push({ features: inputs.features.data, f0: inputs.f0.data });
      return passSource()(inputs);
    };
    await sifiGanShift(signal, 24000, 1, record);
    await sifiGanShift(signal, 24000, 1, record, { formantShift: 1.25 });
    assert.deepEqual(seen[0].f0, seen[1].f0);
    assert.ok(seen[0].features.some((v, i) => Math.abs(v - seen[1].features[i]) > 0.1));
  });

  test('silence, short input, bad options', async () => {
    for (const n of [0, 1, 300, 5000]) {
      const out = await sifiGanShift(new Float32Array(n), 44100, 1.5, passSource());
      assert.equal(out.length, n);
      assert.ok(out.every((v) => Math.abs(v) < 0.01));
    }
    const x = new Float32Array(1000);
    await assert.rejects(sifiGanShift(x, 24000, 1, passSource(), { formantShift: 3 }), RangeError);
    await assert.rejects(sifiGanShift(x, 24000, 1, passSource(), { maxFrames: 100 }), RangeError);
    await assert.rejects(sifiGanShift(x, 24000, new Float32Array(3), passSource()), /match input length/);
  });
});
