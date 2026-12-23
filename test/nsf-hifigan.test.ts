/**
 * nsf-hifigan.ts around a stand-in vocoder with the real one's interface: a
 * sine at the f0 it is given, as loud as the spectrogram it is given.
 */

import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import { NSF_HIFIGAN_MEL, medianVoicedF0, nsfHifiganShift, shsPitch, synthVoice, type F0Track, type ModelRunner } from '../src/index.ts';
import { continuousF0 } from '../src/vocode.ts';

const { hop, sampleRate: FS, bands } = NSF_HIFIGAN_MEL;

function sineVocoder(calls: number[] = []): ModelRunner {
  return async ({ mel, f0 }) => {
    const n = f0.dims[1];
    calls.push(n);
    assert.deepEqual(mel.dims, [1, n, bands]);
    assert.equal(mel.data.length, n * bands);
    assert.equal(f0.data.length, n);
    const data = new Float32Array(n * hop);
    let phase = 0;
    for (let i = 0; i < n; i++) {
      const gain = Math.max(...mel.data.subarray(i * bands, (i + 1) * bands)) > -4 ? 0.3 : 0;
      for (let s = 0; s < hop; s++) {
        const next = f0.data[Math.min(n - 1, i + 1)];
        phase += (f0.data[i] + ((next - f0.data[i]) * s) / hop) / FS;
        data[i * hop + s] = gain * Math.sin(2 * Math.PI * phase);
      }
    }
    return { waveform: { data, dims: [1, n * hop] } };
  };
}

const track = (f0: number[], voiced: number[], hopSamples = 100): F0Track => ({
  f0: Float32Array.from(f0),
  voiced: Uint8Array.from(voiced),
  aperiodicity: new Float32Array(f0.length),
  hop: hopSamples,
  sampleRate: 1000,
});

describe('nsfHifiganShift', () => {
  for (const sampleRate of [44100, 48000, 16000]) {
    test(`pitch and length at ${sampleRate} Hz`, async () => {
      const { signal } = synthVoice({ sampleRate, duration: 1.013, f0: 200 });
      for (const st of [-7, 0, 5]) {
        const ratio = 2 ** (st / 12);
        const out = await nsfHifiganShift(signal, sampleRate, ratio, sineVocoder());
        assert.equal(out.length, signal.length);
        assert.ok(out.every(Number.isFinite));
        const cents = 1200 * Math.log2(medianVoicedF0(shsPitch(out, sampleRate)) / (200 * ratio));
        assert.ok(Math.abs(cents) < 10, `${st} st: ${cents.toFixed(1)} cents off`);
      }
    });
  }

  test('a pitch curve is followed in time', async () => {
    const sampleRate = 48000;
    const { signal } = synthVoice({ sampleRate, duration: 2, f0: 200 });
    const curve = Float32Array.from(signal, (_, i) => (i < sampleRate ? 1 : 1.5));
    const shifted = shsPitch(await nsfHifiganShift(signal, sampleRate, curve, sineVocoder()), sampleRate);
    assert.ok(Math.abs(medianVoicedF0(shifted, 0.1 * sampleRate, 0.95 * sampleRate) - 200) < 2);
    assert.ok(Math.abs(medianVoicedF0(shifted, 1.05 * sampleRate, 1.9 * sampleRate) - 300) < 3);
    await assert.rejects(nsfHifiganShift(signal, sampleRate, curve.subarray(1), sineVocoder()), /match input length/);
  });

  test('long signals are cut into pieces whose weights sum to one', async () => {
    const calls: number[] = [];
    const ones: ModelRunner = async ({ f0 }) => {
      const n = f0.dims[1];
      calls.push(n);
      return { waveform: { data: new Float32Array(n * hop).fill(1), dims: [1, n * hop] } };
    };
    for (const frames of [128, 129, 130, 145, 400, 1000]) {
      calls.length = 0;
      const signal = Float32Array.from({ length: frames * hop - 1 }, (_, i) => Math.sin(i / 30) * Math.sin(i / 9000));
      const out = await nsfHifiganShift(signal, FS, 1, ones, { maxFrames: 128 });
      assert.ok(calls.length >= Math.ceil(frames / 128) && calls.every((n) => n <= 128 + 32), `${frames}: ${calls}`);
      out.forEach((v, i) => assert.ok(Math.abs(v - 1) < 1e-6, `${frames} frames, sample ${i}: ${v}`));
    }
  });

  test('cuts fall in the unvoiced gap', async () => {
    // Two 1 s voices around 0.3 s of silence; 1.5 s of frames at most.
    const { signal: voice } = synthVoice({ sampleRate: FS, duration: 1, f0: 200, noiseSegment: null });
    const gap = Math.round(0.3 * FS);
    const signal = new Float32Array(2 * voice.length + gap);
    signal.set(voice);
    signal.set(voice, voice.length + gap);
    const calls: number[] = [];
    await nsfHifiganShift(signal, FS, 1, sineVocoder(calls), { maxFrames: 130 });
    const cut = ((calls[0] - 16) * hop) / FS;
    assert.ok(cut > 1 && cut < 1.3, `cut at ${cut.toFixed(2)} s`);
  });

  test('silence, short input, bad options', async () => {
    for (const n of [0, 1, 300, 5000]) {
      const out = await nsfHifiganShift(new Float32Array(n), 44100, 1.5, sineVocoder());
      assert.equal(out.length, n);
      assert.ok(out.every((v) => v === 0));
    }
    const x = new Float32Array(1000);
    await assert.rejects(nsfHifiganShift(x, 44100, 1, sineVocoder(), { formantShift: 0 }), RangeError);
    await assert.rejects(nsfHifiganShift(x, 44100, 1, sineVocoder(), { maxFrames: 10 }), RangeError);
    await assert.rejects(nsfHifiganShift(x, 44100, 1, async () => ({ audio: { data: x, dims: [1, 1000] } })), /no output "waveform"/);
  });
});

test('continuousF0 bridges unvoiced frames in log frequency and holds the ends', () => {
  const f0 = continuousF0(track([50, 100, 999, 400, 10], [0, 1, 0, 1, 0]), 6, 0.1);
  [100, 100, 200, 400, 400, 400].forEach((v, i) => assert.ok(Math.abs(f0[i] - v) < 1e-3, `${i}: ${f0[i]}`));
  assert.ok(continuousF0(track([100, 100], [0, 0]), 3, 0.1).every((v) => v === 0));
});
