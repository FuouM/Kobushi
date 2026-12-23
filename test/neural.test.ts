/**
 * The parts of the neural methods that need no model file: the mel
 * spectrogram, the runner, and FCPE's decoding, driven by stand-in models.
 */

import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import { FCPE_MEL, fcpe, logMel, melFilterbank, ortRunner, type ModelRunner } from '../src/index.ts';

const BINS = 360;
const cents = (hz: number) => 1200 * Math.log2(hz / 10);

/** FCPE's output for a pitch: a Gaussian bump over the bins, σ = 25 cents as in its training targets. */
function latentFor(hz: number, height: number): Float32Array {
  const lo = cents(32.7);
  const step = (cents(1975.5) - lo) / (BINS - 1);
  return Float32Array.from({ length: BINS }, (_, b) => height * Math.exp(-((lo + b * step - cents(hz)) ** 2) / 1250));
}

/** A model that reports `pitch(i)` in frame i, whatever it hears. */
const fakeFcpe =
  (pitch: (i: number) => [hz: number, height: number]): ModelRunner =>
  async ({ mel }) => {
    const [batch, frames, bands] = mel.dims;
    assert.deepEqual([batch, bands], [1, 128]);
    assert.equal(mel.data.length, frames * bands);
    const data = new Float32Array(frames * BINS);
    for (let i = 0; i < frames; i++) data.set(latentFor(...pitch(i)), i * BINS);
    return { latent: { data, dims: [1, frames, BINS] } };
  };

describe('mel spectrogram', () => {
  test('filters match librosa.filters.mel', () => {
    // [filter, bin, weight, first bin, last bin] from librosa 0.11.
    const filters = melFilterbank({ sampleRate: 44100, fftSize: 2048, bands: 128, fmin: 40, fmax: 16000 });
    for (const [m, k, weight, first, last] of [
      [3, 7, 0.03235745057463646, 6, 8],
      [60, 102, 0.01428184099495411, 100, 105],
      [127, 722, 0.002172743435949087, 701, 743],
    ]) {
      const { start, weights } = filters[m];
      assert.ok(Math.abs(weights[k - start] - weight) < 1e-8, `filter ${m}, bin ${k}: ${weights[k - start]}`);
      const used = [...weights].flatMap((w, i) => (w > 0 ? [start + i] : []));
      assert.deepEqual([used[0], used.at(-1)], [first, last]);
    }
  });

  test('a sine peaks in its own band, and in the band φ higher with a formant shift', () => {
    const x = Float32Array.from({ length: 16000 }, (_, i) => 0.5 * Math.sin((2 * Math.PI * 1000 * i) / 16000));
    const peak = (formantShift: number) => {
      const mel = logMel(x, FCPE_MEL, formantShift);
      assert.equal(mel.frames, 100);
      const row = mel.data.subarray(50 * mel.bands, 51 * mel.bands);
      return row.indexOf(Math.max(...row));
    };
    const bandOf = (hz: number) => {
      const bin = Math.round((hz * 1024) / 16000);
      const at = melFilterbank(FCPE_MEL).map(({ start, weights }) => weights[bin - start] ?? 0);
      return at.indexOf(Math.max(...at));
    };
    assert.equal(peak(1), bandOf(1000));
    assert.ok(Math.abs(peak(1.5) - bandOf(1500)) <= 1);
  });

  test('silence and signals shorter than a window', () => {
    for (const n of [0, 100, 160, 900]) {
      const mel = logMel(new Float32Array(n), { ...FCPE_MEL, powerFloor: 0 });
      assert.equal(mel.frames, Math.floor(n / 160));
      assert.ok(mel.data.every((v) => Math.abs(v - Math.log(1e-5)) < 1e-5));
    }
  });
});

describe('fcpe', () => {
  test('decodes pitch, voicing and frame spacing', async () => {
    const pitches: [number, number][] = [
      [110, 0.9],
      [233.1, 0.5],
      [1500, 0.02],
      [300, 0.001],
    ];
    const track = await fcpe(new Float32Array(44100), 44100, fakeFcpe((i) => pitches[i % 4]));
    assert.equal(track.hop, 441);
    assert.equal(track.f0.length, 101);
    pitches.forEach(([hz, height], i) => {
      assert.ok(Math.abs(1200 * Math.log2(track.f0[i] / hz)) < 0.5, `${track.f0[i]} Hz, expected ${hz}`);
      assert.equal(track.voiced[i], height > 0.006 ? 1 : 0);
    });
  });

  test('keeps to the search range', async () => {
    const both: ModelRunner = async (inputs) => {
      const { latent } = await fakeFcpe(() => [100, 0.9])(inputs);
      const octave = latentFor(200, 0.5);
      latent.data.forEach((v, i) => (latent.data[i] = Math.max(v, octave[i % BINS])));
      return { latent };
    };
    const x = new Float32Array(16000);
    assert.ok(Math.abs((await fcpe(x, 16000, both)).f0[5] - 100) < 1);
    assert.ok(Math.abs((await fcpe(x, 16000, both, { fmin: 150 })).f0[5] - 200) < 1);
    await assert.rejects(fcpe(x, 16000, both, { fmin: 500, fmax: 400 }), RangeError);
  });

  test('empty and very short signals', async () => {
    for (const n of [0, 50, 700]) {
      const track = await fcpe(new Float32Array(n), 44100, fakeFcpe(() => [200, 0]));
      assert.ok(track.f0.length >= 1 && track.voiced.every((v) => v === 0));
    }
  });

  test('says what is wrong with an unfit model', async () => {
    const x = new Float32Array(1600);
    await assert.rejects(fcpe(x, 16000, async () => ({ f0: { data: new Float32Array(1), dims: [1] } })), /no output "latent".*f0/);
    await assert.rejects(fcpe(x, 16000, async () => ({ latent: { data: new Float32Array(4), dims: [1, 4] } })), /expected \[1, 11, 360\]/);
  });
});

test('ortRunner maps tensors by name and rejects other types', async () => {
  class Tensor {
    readonly type: string;
    readonly data: unknown;
    readonly dims: readonly number[];
    constructor(type: string, data: unknown, dims: readonly number[]) {
      this.type = type;
      this.data = data;
      this.dims = dims;
    }
  }
  const echo = ortRunner({ Tensor }, { run: async (feeds: Record<string, Tensor>) => ({ out: feeds.a }) });
  const a = { data: Float32Array.of(1, 2), dims: [1, 2] };
  assert.deepEqual(await echo({ a }), { out: a });
  const ints = ortRunner({ Tensor }, { run: async () => ({ out: new Tensor('int32', Int32Array.of(1), [1]) }) });
  await assert.rejects(ints({ a }), /out is not float32/);
});
