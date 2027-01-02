/**
 * `timePitch` with 'mix' and 'drums' (src/mix.ts, drums.ts): length, pitch of
 * tones and chords, place and sharpness of attacks, the relation between
 * channels, and the edges: silence, a few samples, nothing to do.
 */

import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import { timePitch, resampleByStep, findOnsets, semitonesToRatio, synthVoice, MATERIALS, MATERIAL_METHODS, METHOD_PRESETS, type TimePitchOptions } from '../src/index.ts';
import { mulberry32 } from '../src/synth.ts';
import { estimateF1, maxAbsDiff, F1_TRUE, SR as VOICE_RATE } from './support.ts';

const SR = 48000;
/** C3 E3 G3 C4 E4 G5: the closest two are 31 Hz apart. */
const CHORD = [130.81, 164.81, 196, 261.63, 329.63, 783.99];
const CHANGES = [
  { timeRatio: 1.5, semitones: 0 },
  { timeRatio: 0.7, semitones: 0 },
  { timeRatio: 1, semitones: 5 },
  { timeRatio: 1, semitones: -5 },
  { timeRatio: 1.25, semitones: 3 },
] as const;
const named = (o: TimePitchOptions) => JSON.stringify(o);

function tones(freqs: readonly number[], seconds: number, { sr = SR, amp = 0.1, phase = 0 } = {}): Float32Array {
  return Float32Array.from({ length: Math.round(seconds * sr) }, (_, i) => {
    let v = 0;
    for (const [k, f] of freqs.entries()) v += amp * Math.sin((2 * Math.PI * f * i) / sr + k + phase);
    return v;
  });
}

/** Kick, snare and hi-hat in turn, one hit every `gap` seconds. */
function drumLoop(seconds: number, gap: number): { x: Float32Array; hits: number[] } {
  const random = mulberry32(3);
  const x = new Float32Array(Math.round(seconds * SR));
  const hits: number[] = [];
  for (let h = 0, t = gap; t + gap <= seconds; t += gap, h++) {
    const at = Math.round(t * SR);
    hits.push(at);
    for (let i = 0; i < 0.9 * gap * SR; i++) {
      const s = i / SR;
      const noise = 2 * random() - 1;
      if (h % 3 === 0) x[at + i] += 0.8 * Math.exp(-18 * s) * Math.cos(2 * Math.PI * (55 * s + 4 * (1 - Math.exp(-40 * s))));
      else if (h % 3 === 1) x[at + i] += 0.5 * Math.exp(-25 * s) * noise + 0.3 * Math.exp(-20 * s) * Math.sin(2 * Math.PI * 190 * s);
      else x[at + i] += 0.3 * Math.exp(-60 * s) * noise;
    }
  }
  return { x, hits };
}

/** The DFT of the middle `seconds` of y at f, under a Blackman window. */
function bin(y: Float32Array, f: number, sr = SR, seconds = 0.8): [number, number] {
  const n = Math.round(seconds * sr);
  const from = (y.length - n) >> 1;
  let re = 0;
  let im = 0;
  for (let i = 0; i < n; i++) {
    const t = (2 * Math.PI * i) / n;
    const v = y[from + i] * (0.42 - 0.5 * Math.cos(t) + 0.08 * Math.cos(2 * t));
    const a = (2 * Math.PI * f * i) / sr;
    re += v * Math.cos(a);
    im -= v * Math.sin(a);
  }
  return [re / n, im / n];
}

/** Error in cents of the spectral peak within ±40 cents of f. */
function centsOff(y: Float32Array, f: number, sr = SR): number {
  let lo = -40;
  let hi = 40;
  const level = (c: number) => Math.hypot(...bin(y, f * 2 ** (c / 1200), sr));
  for (let i = 0; i < 16; i++) {
    const a = lo + (hi - lo) / 3;
    const b = hi - (hi - lo) / 3;
    if (level(a) < level(b)) lo = a;
    else hi = b;
  }
  return (lo + hi) / 2;
}

const energy = (y: Float32Array, a: number, b: number): number => {
  let e = 0;
  for (let i = Math.max(0, Math.round(a)); i < Math.min(y.length, Math.round(b)); i++) e += y[i] * y[i];
  return e;
};

/** Best normalised correlation of y around `at` with `shape`, over ±3 ms, and where it is. */
function locate(y: Float32Array, at: number, shape: Float32Array): { match: number; offset: number } {
  const e = energy(shape, 0, shape.length);
  let match = 0;
  let offset = NaN;
  for (let d = -144; d <= 144; d++) {
    const from = Math.round(at) + d;
    let c = 0;
    for (let i = 0; i < shape.length; i++) c += shape[i] * (y[from + i] ?? 0);
    const r = c / Math.sqrt(e * energy(y, from, from + shape.length) + 1e-30);
    if (r > match) {
      match = r;
      offset = d;
    }
  }
  return { match, offset };
}

describe('length', () => {
  const { x } = drumLoop(0.6, 0.15);
  for (const method of MATERIAL_METHODS) {
    test(`${method}: round(length · timeRatio) at every rate, ratio and shift`, () => {
      for (const sr of [8000, 44100, 192000]) {
        for (const timeRatio of [0.31, 1, 2.7]) {
          for (const semitones of [-12, 0, 7]) {
            const [y] = timePitch([x], sr, { method, timeRatio, semitones });
            const name = `${sr} Hz ×${timeRatio} ${semitones} st`;
            assert.equal(y.length, Math.round(x.length * timeRatio), name);
            assert.ok(y.every(Number.isFinite), name);
            assert.ok(energy(y, 0, y.length) > 0, name);
          }
        }
      }
    });
    test(`${method}: a few samples`, () => {
      for (const n of [0, 1, 2, 3, 17, 400]) {
        for (const timeRatio of [0.1, 1, 3]) {
          const input = new Float32Array(n).fill(0.5);
          const [y] = timePitch([input], SR, { method, timeRatio, semitones: 3 });
          assert.equal(y.length, Math.round(n * timeRatio));
          assert.ok(y.every((v) => Number.isFinite(v) && Math.abs(v) < 2), `${n} samples ×${timeRatio}`);
        }
      }
    });
    test(`${method}: silence stays silent`, () => {
      const out = timePitch([new Float32Array(9000), new Float32Array(9000)], SR, { method, timeRatio: 1.4, semitones: -4 });
      for (const y of out) assert.ok(y.every((v) => v === 0));
    });
    test(`${method}: nothing to change returns equal copies`, () => {
      for (const semitones of [0, new Float32Array(x.length)]) {
        const [y] = timePitch([x], SR, { method, semitones });
        assert.notEqual(y, x);
        assert.equal(maxAbsDiff(y, x), 0);
      }
    });
  }
});

describe('pitch', () => {
  const chord = tones(CHORD, 2.4);
  for (const preset of ['default', 'plucked', 'sustained']) {
    for (const change of CHANGES) {
      test(`chord, mix ${preset} ${named(change)}: each note within 1 cent and 1.5 dB`, () => {
        const [y] = timePitch([chord], SR, { preset, ...change });
        for (const f of CHORD) {
          const g = f * semitonesToRatio(change.semitones);
          assert.ok(Math.abs(centsOff(y, g)) < 1, `${f} Hz: ${centsOff(y, g).toFixed(2)} cents`);
          const db = 20 * Math.log10(Math.hypot(...bin(y, g)) / Math.hypot(...bin(chord, f)));
          assert.ok(Math.abs(db) < 1.5, `${f} Hz: ${db.toFixed(2)} dB`);
        }
      });
    }
  }
  test("the 'plucked' preset resolves a low B, which the default frame does not", () => {
    const low = [30.87, 61.74, 92.6, 123.47, 154.34];
    const x = tones(low, 3);
    const off = (preset: string) => {
      const [y] = timePitch([x], SR, { preset, timeRatio: 1.5 });
      return Math.max(...low.map((f) => Math.abs(20 * Math.log10(Math.hypot(...bin(y, f)) / Math.hypot(...bin(x, f))))));
    };
    assert.ok(off('plucked') < 0.5, `plucked ${off('plucked').toFixed(2)} dB`);
    assert.ok(off('default') > 2 * off('plucked'), `default ${off('default').toFixed(2)} dB`);
  });
  test("drums: a ringing 100 Hz drum keeps its pitch under stretch", () => {
    const x = tones([100], 2);
    assert.ok(Math.abs(centsOff(timePitch([x], SR, { method: 'drums', timeRatio: 1.5 })[0], 100)) < 5);
  });
  test('8 and 192 kHz', () => {
    for (const sr of [8000, 192000]) {
      const [y] = timePitch([tones([220, 330], 1.5, { sr })], sr, { timeRatio: 1.3, semitones: 4 });
      for (const f of [220, 330]) assert.ok(Math.abs(centsOff(y, f * semitonesToRatio(4), sr)) < 1, `${sr} Hz`);
    }
  });
  test('a voice through lead keeps its first formant, through mix it moves', () => {
    const { signal } = synthVoice({ sampleRate: VOICE_RATE, f0: 150 });
    const f1 = (preset: string) => estimateF1(timePitch([signal], VOICE_RATE, { preset, semitones: 5 })[0]);
    assert.ok(Math.abs(f1('lead') / F1_TRUE - 1) < 0.1, `lead: F1 ${f1('lead')} Hz`);
    assert.ok(f1('default') > 1.2 * F1_TRUE, `default: F1 ${f1('default')} Hz`);
  });
});

describe('attacks', () => {
  const { x, hits } = drumLoop(3, 0.25);
  test('every hit is found, to the sample', () => {
    assert.deepEqual(findOnsets([x], SR), hits);
  });
  test('steady sounds have no attacks inside', () => {
    const random = mulberry32(9);
    const noise = Float32Array.from({ length: 2 * SR }, () => random() - 0.5);
    for (const y of [noise, tones(CHORD, 2)]) assert.deepEqual(findOnsets([y], SR).filter((t) => t > 2000 && t < y.length - 2000), []);
  });
  for (const method of MATERIAL_METHODS) {
    for (const change of [...CHANGES, { timeRatio: 2, semitones: 0 }, { timeRatio: 0.5, semitones: 0 }]) {
      test(`${method} ${named(change)}: hits in place, with their own attack and no pre-echo`, () => {
        const [y] = timePitch([x], SR, { method, ...change });
        const r = semitonesToRatio(change.semitones);
        for (const h of hits) {
          // The first 10 ms, as plain resampling would give them.
          const shape = resampleByStep(x.subarray(h, h + 4000), r, 480);
          const at = h * change.timeRatio;
          const { match, offset } = locate(y, at, shape);
          // Resampling leaves the hit up to half a sample off, which shows in white noise.
          assert.ok(match > 0.8, `hit at ${h}: match ${match.toFixed(3)}`);
          assert.ok(Math.abs(offset) <= 2, `hit at ${h}: ${offset} samples off`);
          const pre = 10 * Math.log10((energy(y, at - 0.02 * SR, at - 0.001 * SR) + 1e-12) / energy(y, at, at + 0.02 * SR));
          assert.ok(pre < -18, `hit at ${h}: pre-echo ${pre.toFixed(1)} dB`);
        }
      });
    }
  }
  test('mix keeps quick hi-hats apart over a chord', () => {
    const random = mulberry32(7);
    const y = tones(CHORD, 2);
    const at: number[] = [];
    for (let t = 0.3; t < 1.7; t += 0.1) {
      at.push(Math.round(t * SR));
      for (let i = 0; i < 2400; i++) y[at[at.length - 1] + i] += 0.05 * Math.exp(-i / 530) * (2 * random() - 1);
    }
    // The fourth difference leaves the hi-hats alone.
    const bright = (v: Float32Array) => {
      for (let p = 0; p < 4; p++) v = v.map((s, i) => (i > 0 ? (s - v[i - 1]) / 2 : 0));
      return v;
    };
    const z = bright(timePitch([y], SR, { timeRatio: 1.5 })[0]);
    for (const h of at) {
      const gap = energy(z, 1.5 * h - 0.02 * SR, 1.5 * h - 0.002 * SR) / energy(z, 1.5 * h, 1.5 * h + 0.018 * SR);
      assert.ok(10 * Math.log10(gap) < -15, `hit at ${h}: ${(10 * Math.log10(gap)).toFixed(1)} dB between hits`);
    }
  });
  test('drums: noise between attacks keeps an even level', () => {
    const random = mulberry32(11);
    const noise = Float32Array.from({ length: 2 * SR }, () => random() - 0.5);
    const [y] = timePitch([noise], SR, { method: 'drums', timeRatio: 1.7 });
    const level = (v: Float32Array, i: number) => energy(v, i, i + 480) / 480;
    const spread = (v: Float32Array) => {
      let sum = 0;
      let squares = 0;
      let n = 0;
      for (let i = 4800; i + 4800 < v.length; i += 480, n++) {
        sum += level(v, i);
        squares += level(v, i) ** 2;
      }
      return { mean: sum / n, deviation: Math.sqrt(squares / n - (sum / n) ** 2) / (sum / n) };
    };
    const a = spread(noise);
    const b = spread(y);
    assert.ok(Math.abs(10 * Math.log10(b.mean / a.mean)) < 0.3, `level ${(10 * Math.log10(b.mean / a.mean)).toFixed(2)} dB`);
    assert.ok(b.deviation < 1.5 * a.deviation, `10 ms level varies by ${b.deviation.toFixed(3)}, input ${a.deviation.toFixed(3)}`);
  });
});

describe('stereo', () => {
  for (const change of CHANGES) {
    test(`mix ${named(change)}: each note keeps its level and phase difference`, () => {
      const left = tones(CHORD, 2);
      const right = tones(CHORD, 2, { amp: 0.06, phase: 0.9 });
      const [a, b] = timePitch([left, right], SR, change);
      for (const f of CHORD) {
        const g = f * semitonesToRatio(change.semitones);
        const [lr, li] = bin(a, g);
        const [rr, ri] = bin(b, g);
        const phase = Math.atan2(ri * lr - rr * li, rr * lr + ri * li);
        const db = 20 * Math.log10(Math.hypot(rr, ri) / Math.hypot(lr, li) / 0.6);
        assert.ok(Math.abs(phase - 0.9) < 0.03, `${f} Hz: ${phase.toFixed(3)} rad apart, 0.9 before`);
        assert.ok(Math.abs(db) < 0.2, `${f} Hz: ${db.toFixed(3)} dB`);
      }
    });
  }
  for (const method of MATERIAL_METHODS) {
    test(`${method}: a source panned with opposite sign stays exactly panned, in any number of channels`, () => {
      const { x } = drumLoop(1, 0.2);
      const mix = x.map((v, i) => v + 0.1 * Math.sin(i / 20));
      const out = timePitch([mix, mix.map((v) => -0.5 * v), mix], SR, { method, timeRatio: 1.3, semitones: -2 });
      assert.equal(out.length, 3);
      assert.ok(maxAbsDiff(out[1], out[0].map((v) => -0.5 * v)) < 1e-5);
      assert.ok(maxAbsDiff(out[2], out[0]) < 1e-5);
    });
    test(`${method}: the input is not written to`, () => {
      const { x } = drumLoop(0.6, 0.2);
      const saved = x.slice();
      timePitch([x, x], SR, { method, timeRatio: 1.2, semitones: 1 });
      assert.equal(maxAbsDiff(x, saved), 0);
    });
  }
  test('drums: a delay between channels stays the same', () => {
    const { x, hits } = drumLoop(1, 0.2);
    const late = new Float32Array(x.length);
    late.set(x.subarray(0, x.length - 12), 12);
    const [a, b] = timePitch([x, late], SR, { method: 'drums', timeRatio: 1.5 });
    for (const h of hits) {
      const { match, offset } = locate(b, 1.5 * h, a.subarray(Math.round(1.5 * h), Math.round(1.5 * h) + 480));
      assert.equal(offset, 12);
      assert.ok(match > 0.99);
    }
  });
});

describe('interface', () => {
  const x = new Float32Array(2000);
  test('bad values are rejected', () => {
    assert.throws(() => timePitch([x], SR, { timeRatio: 0 }), RangeError);
    assert.throws(() => timePitch([x], SR, { timeRatio: NaN }), RangeError);
    assert.throws(() => timePitch([x, x.subarray(1)], SR), RangeError);
    assert.throws(() => timePitch([x], 4000), RangeError);
    assert.throws(() => timePitch([x], SR, { method: 'drums', formantShift: 1.2 }), RangeError);
    assert.throws(() => timePitch([x], SR, { mix: { frameSeconds: 9 } }), RangeError);
  });
  test('every suggested material has its preset', () => {
    for (const m of MATERIALS) assert.ok(METHOD_PRESETS[m.method].some((p) => p.name === m.preset), m.id);
  });
});
