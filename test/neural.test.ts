/**
 * The parts of the neural methods that need no model file: the mel
 * spectrogram, the runner, FCPE's and AstraF0's decoding, and HSPE's windows,
 * driven by stand-in models.
 */

import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import { ASTRAF0_MEL, FCPE_MEL, astraF0, fcpe, hspe, logMel, melFilterbank, ortRunner, type ModelRunner } from '../src/index.ts';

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

  test('centred frames sit on multiples of the hop', () => {
    // A click on sample 8000 = 50·hop: loudest in frame 50, equal on both sides.
    const x = new Float32Array(16000);
    x[8000] = 1;
    const mel = logMel(x, ASTRAF0_MEL);
    assert.equal(mel.frames, 101);
    const level = (i: number) => mel.data[i * mel.bands + 100];
    assert.ok(level(50) > level(49) + 0.01);
    assert.ok(Math.abs(level(49) - level(51)) < 1e-5);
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

describe('astraf0', () => {
  /** AstraF0 with the same stand-in, under its own output name. */
  const fakeAstra =
    (pitch: (i: number) => [hz: number, height: number]): ModelRunner =>
    async (inputs) => ({ bins: (await fakeFcpe(pitch)(inputs)).latent });

  test('decodes pitch, voicing and frame spacing', async () => {
    const pitches: [number, number][] = [
      [110, 0.9],
      [1500, 0.07],
      [300, 0.05],
    ];
    const track = await astraF0(new Float32Array(44100), 44100, fakeAstra((i) => pitches[i % 3]));
    assert.equal(track.hop, 441);
    assert.equal(track.f0.length, 101);
    pitches.forEach(([hz, height], i) => {
      assert.ok(Math.abs(1200 * Math.log2(track.f0[i] / hz)) < 0.5, `${track.f0[i]} Hz, expected ${hz}`);
      assert.equal(track.voiced[i], height > 0.06 ? 1 : 0);
    });
  });

  test('short signals give one frame per 10 ms', async () => {
    for (const [n, frames] of [[0, 1], [159, 1], [160, 2], [512, 4], [513, 4], [640, 5]]) {
      const track = await astraF0(new Float32Array(n), 16000, fakeAstra(() => [200, 0]));
      assert.equal(track.f0.length, frames, `${n} samples`);
      assert.ok(track.voiced.every((v) => v === 0));
    }
  });
});

describe('hspe', () => {
  /** A model that reports `frame(audio of the frame, call)`, and the calls made to it. */
  const fakeHspe = (frame: (hop: Float32Array, call: number) => [hz: number, confidence: number]) => {
    const calls: { samples: number; fmin: number; fmax: number }[] = [];
    const run: ModelRunner = async ({ audio, fmin, fmax }) => {
      assert.deepEqual(audio.dims, [1, audio.data.length]);
      assert.deepEqual([fmin.dims, fmax.dims], [[], []]);
      const call = calls.push({ samples: audio.data.length, fmin: fmin.data[0], fmax: fmax.data[0] }) - 1;
      const out = Array.from({ length: Math.floor(audio.data.length / 160) }, (_, i) => frame(audio.data.subarray(i * 160, (i + 1) * 160), call));
      const dims = [1, out.length];
      return {
        pitch: { data: Float32Array.from(out, ([hz]) => hz), dims },
        confidence: { data: Float32Array.from(out, ([, c]) => c), dims },
      };
    };
    return { run, calls };
  };
  const noise = (n: number) => new Float32Array(n).fill(0.1);

  test('pitch, voicing, frame spacing and search range', async () => {
    const { run, calls } = fakeHspe(() => [220, 0.6]);
    const track = await hspe(noise(44100), 44100, run, { fmin: 60, fmax: 5000 });
    assert.equal(track.hop, 441);
    assert.equal(track.f0.length, 100);
    assert.ok(track.f0.every((f) => f === 220) && track.voiced.every((v) => v === 1));
    assert.deepEqual(calls, [{ samples: 16000, fmin: 60, fmax: 2134 }]);
    const strict = await hspe(noise(16000), 16000, run, { threshold: 0.7 });
    assert.ok(strict.f0.every((f) => f === 220) && strict.voiced.every((v) => v === 0));
    await assert.rejects(hspe(noise(16000), 16000, run, { fmin: 500, fmax: 400 }), RangeError);
  });

  test('long signals: every frame comes from its own audio', async () => {
    // Each frame's audio says which pitch and confidence the model should report for it.
    const frames = 1003;
    const x = noise(frames * 160 + 70);
    const want = Array.from({ length: frames }, (_, i) => [200 + (i % 97), 0.1 + (0.8 * (i % 89)) / 89]);
    want.forEach(([hz, c], i) => x.set([hz / 1000, c], i * 160));
    for (const [model, samples] of [
      ['offline', [310, 370, 370, 370, 163.4375]],
      ['fast', [204, 355, 355, 355, 355, 279.4375]],
    ] as const) {
      const { run, calls } = fakeHspe((hop) => [hop[0] * 1000, hop[1]]);
      const track = await hspe(x, 16000, run, { model });
      assert.deepEqual(calls.map((c) => c.samples / 160), samples);
      assert.equal(track.f0.length, frames);
      want.forEach(([hz, c], i) => {
        assert.ok(Math.abs(track.f0[i] - hz) < 1e-3, `${model}, frame ${i}: ${track.f0[i]} Hz, expected ${hz}`);
        assert.ok(Math.abs(track.confidence[i] - c) < 1e-6, `${model}, frame ${i}: confidence ${track.confidence[i]}, expected ${c}`);
      });
    }
  });

  test('windows cross-fade, and switch over where they disagree', async () => {
    // The first window ends at frame 250, the second starts at 225.
    const join = (second: number) => hspe(noise(400 * 160), 16000, fakeHspe((_, call) => [call ? second : 100, call]).run);
    const near = await join(103);
    const far = await join(200);
    for (let i = 0; i < 400; i++) {
      const w = Math.max(0, Math.min(1, (i - 225 + 0.5) / 25));
      assert.ok(Math.abs(near.confidence[i] - w) < 1e-6, `frame ${i}: confidence ${near.confidence[i]}, expected ${w}`);
      assert.ok(Math.abs(near.f0[i] - 100 * 1.03 ** w) < 1e-3, `frame ${i}: ${near.f0[i]} Hz`);
      assert.equal(far.f0[i], i < 237 ? 100 : 200);
    }
  });

  test('silence is unvoiced, and short signals give a frame', async () => {
    const { run, calls } = fakeHspe(() => [200, 1]);
    const x = noise(1600);
    x.fill(9e-6, 480, 800);
    assert.deepEqual([...(await hspe(x, 16000, run)).voiced], [1, 1, 1, 0, 0, 1, 1, 1, 1, 1]);
    for (const [n, frames] of [[0, 1], [159, 1], [319, 1], [320, 2], [480, 3]]) {
      const track = await hspe(noise(n), 16000, run);
      assert.equal(track.f0.length, frames, `${n} samples`);
      assert.equal(track.voiced[0], n ? 1 : 0);
      assert.equal(calls.at(-1)?.samples, Math.max(320, n));
    }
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
