import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import { psolaShift, trackF0, type F0Track } from '../src/index.ts';
import { breathBand, measurePulsing, remodulateBreath } from '../src/breath.ts';
import { harmonicContrast } from '../src/contrast.ts';
import { mulberry32 } from '../src/synth.ts';

const SR = 44100;

/** Harmonics 1..20 at 1/k, exact f0 (Hz per sample). */
function tone(f0: (s: number) => number, n: number): Float32Array {
  const x = new Float32Array(n);
  let p = 0;
  for (let s = 0; s < n; s++) {
    p += (2 * Math.PI * f0(s)) / SR;
    for (let k = 1; k <= 20; k++) x[s] += (0.2 / k) * Math.cos(k * p);
  }
  return x;
}

describe('warped harmonic contrast', () => {
  test('near 1 at the true pitch of a glide, near 0 an octave up, scaled down an octave below', () => {
    const glide = 1.5; // relative, per second
    const n = SR / 2;
    const c = n / 2;
    const x = tone((s) => 200 * (1 + (glide * (s - c)) / SR), n);
    const at = (f: number, g = glide) => harmonicContrast(x, SR, c, f, g);
    assert.ok(at(200) > 0.95, `${at(200)}`);
    assert.ok(at(400) < 0.3, `${at(400)}`);
    assert.ok(at(100) < 0.5, `${at(100)}`);
    assert.ok(at(200) > at(200, 0), 'following the glide helps');
  });

  test('low on noise and zero on silence', () => {
    const rnd = mulberry32(3);
    const x = Float32Array.from({ length: SR / 2 }, () => 2 * rnd() - 1);
    let sum = 0;
    for (let i = 0; i < 20; i++) sum += harmonicContrast(x, SR, 5000 + 500 * i, 200);
    assert.ok(sum / 20 < 0.3, `${sum / 20}`);
    assert.equal(harmonicContrast(new Float32Array(SR), SR, 9000, 200), 0);
  });

  test('empty, short and silent inputs give unvoiced tracks', () => {
    for (const n of [0, 1, 100, SR]) assert.ok(trackF0(new Float32Array(n), SR, 'contrast').voiced.every((v) => v === 0));
  });
});

describe('breath remodulation', () => {
  const n = SR;
  const rnd = mulberry32(5);
  const phase = (f: number) => Float64Array.from({ length: n }, (_, s) => (2 * Math.PI * f * s) / SR);
  const [a, b] = [phase(150), phase(225)];
  const active = new Uint8Array(n).fill(1);
  const noise = Float64Array.from(a, (p) => (2 * rnd() - 1) * (1 + 0.5 * Math.cos(p)));
  /** Mean |c₁| of the breath band against a phase. */
  const pulsing = (r: Float64Array, phi: Float64Array) => {
    const { c } = measurePulsing(breathBand(r, SR), phi, active, SR);
    let sum = 0;
    for (let j = 10; j < c[0].length - 10; j++) sum += Math.hypot(c[0][j], c[1][j]);
    return sum / (c[0].length - 20);
  };

  test('the pulsing moves to the new phase', () => {
    const y = remodulateBreath(noise, a, b, active, SR);
    const before = pulsing(noise, a);
    assert.ok(before > 0.35);
    assert.ok(pulsing(y, b) > 0.7 * before, `${pulsing(y, b)} of ${before}`);
    assert.ok(pulsing(y, a) < 0.35 * before, `${pulsing(y, a)} of ${before}`);
  });

  test('unchanged at ratio 1 and where inactive', () => {
    assert.deepEqual(remodulateBreath(noise, a, a, active, SR), noise);
    assert.deepEqual(remodulateBreath(noise, a, b, new Uint8Array(n), SR), noise);
  });
});

test('PSOLA: sub-sample grains keep a high note clean', () => {
  const f0 = 441.7;
  const x = tone(() => f0, SR);
  const hop = 220;
  const frames = Math.floor(SR / hop) + 1;
  const f0Track: F0Track = { f0: new Float32Array(frames).fill(f0), voiced: new Uint8Array(frames).fill(1), aperiodicity: new Float32Array(frames), hop, sampleRate: SR };
  const ratio = Math.pow(2, 4 / 12);
  /** Energy left after subtracting the best fit of the harmonics, dB re. the signal. */
  const noiseDb = (y: Float32Array) => {
    const s0 = 8000;
    const len = 2048; // short enough to ignore a detune of 0.1 cent
    const r = Float64Array.from(y.subarray(s0, s0 + len));
    const total = r.reduce((q, v) => q + v * v, 0);
    for (let pass = 0; pass < 3; pass++) {
      for (let k = 1; k <= 20; k++) {
        const w = (2 * Math.PI * k * f0 * ratio) / SR;
        let c = 0;
        let d = 0;
        for (let i = 0; i < len; i++) {
          c += r[i] * Math.cos(w * i);
          d += r[i] * Math.sin(w * i);
        }
        for (let i = 0; i < len; i++) r[i] -= (2 / len) * (c * Math.cos(w * i) + d * Math.sin(w * i));
      }
    }
    return 10 * Math.log10(r.reduce((q, v) => q + v * v, 0) / total);
  };
  const on = noiseDb(psolaShift(x, SR, ratio, { f0Track }));
  const off = noiseDb(psolaShift(x, SR, ratio, { f0Track, subSample: false }));
  assert.ok(on < off - 10, `${on.toFixed(1)} dB, whole samples ${off.toFixed(1)} dB`);
});
