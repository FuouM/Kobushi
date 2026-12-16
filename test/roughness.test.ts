/**
 * Roughness ("crackling") of the overlap-add shifters on voice whose periods
 * have two peaks of similar height and some noise. Before the marks were
 * regularised, PSOLA's peak picks flipped between the two peaks from period to
 * period and LPC's residual alignment followed single noise peaks, so grains
 * were overlap-added up to a third of a period off and the output lost 4–10 dB
 * of harmonics-to-noise ratio. Shifted voice should stay within a few dB of
 * the input's HNR.
 */

import { describe, test } from 'node:test';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';
import { pitchShift, synthVoice, yin, smoothF0, f0PerSample, findPitchMarks } from '../src/index.ts';
import { mulberry32 } from '../src/synth.ts';
import { loadRetuneFixture, retuneNative, targetF0 } from '../bench/retune.ts';
import { SR, harmonicsToNoise, saveAudio } from './support.ts';

const fx = loadRetuneFixture(fileURLToPath(new URL('./fixtures/teto-apple/', import.meta.url)));

function noisyVoice(f0: number, noise: number): Float32Array {
  const x = synthVoice({ sampleRate: SR, f0, vibratoDepth: 0.02, noiseSegment: null }).signal;
  const rnd = mulberry32(3);
  for (let i = 0; i < x.length; i++) x[i] += noise * (2 * rnd() - 1);
  return x;
}

describe('pitch marks', () => {
  test('consecutive voiced periods of the real take differ by < 10 % (95th percentile)', () => {
    const x = fx.flat;
    const f0s = f0PerSample(smoothF0(yin(x, fx.sampleRate)), x.length);
    const m = findPitchMarks(x, fx.sampleRate, f0s, Math.round(0.005 * fx.sampleRate));
    const P = m.positions;
    const rel: number[] = [];
    for (let i = 1; i + 1 < P.length; i++) {
      if (!(m.voiced[i - 1] && m.voiced[i] && m.voiced[i + 1])) continue;
      rel.push(Math.abs(P[i + 1] - 2 * P[i] + P[i - 1]) / m.period[i]);
    }
    rel.sort((a, b) => a - b);
    const p95 = rel[Math.floor(rel.length * 0.95)];
    assert.ok(p95 < 0.1, `95th percentile period change ${(100 * p95).toFixed(1)} % of a period`);
  });
});

describe('harmonics-to-noise ratio after shifting', () => {
  const cases: { name: string; x: Float32Array }[] = [
    { name: 'real take', x: fx.flat },
    { name: 'synthetic 220 Hz + noise', x: noisyVoice(220, 0.05) },
    { name: 'synthetic 260 Hz + noise', x: noisyVoice(260, 0.02) },
  ];
  for (const { name, x } of cases) {
    const hIn = harmonicsToNoise(x, SR);
    for (const method of ['psola', 'lpc'] as const) {
      test(`${method}, ${name}, +5 st`, (t) => {
        const y = pitchShift(x, SR, 5, { method });
        saveAudio(`roughness_${method}_${name.replace(/\W+/g, '_')}`, y);
        const hOut = harmonicsToNoise(y, SR);
        t.diagnostic(`HNR in ${hIn.toFixed(1)} dB, out ${hOut.toFixed(1)} dB`);
        assert.ok(hOut > hIn - 3.5, `HNR dropped from ${hIn.toFixed(1)} to ${hOut.toFixed(1)} dB`);
      });
    }
  }
  // Retuning the take onto its melody (a per-sample curve with note steps).
  // With marks that sat at a slightly different point of each period the
  // output's period jitter doubled and HNR fell 1–2.5 dB below the input's;
  // aligned marks keep it at or above the input's.
  const hIn = harmonicsToNoise(fx.flat, fx.sampleRate);
  for (const method of ['psola', 'lpc'] as const) {
    test(`${method}, real take retuned onto its melody`, (t) => {
      const y = retuneNative(fx, targetF0(fx, 'midi'), { method });
      saveAudio(`roughness_${method}_retune`, y);
      const hOut = harmonicsToNoise(y, fx.sampleRate);
      t.diagnostic(`HNR in ${hIn.toFixed(1)} dB, out ${hOut.toFixed(1)} dB`);
      assert.ok(hOut > hIn - 0.5, `HNR dropped from ${hIn.toFixed(1)} to ${hOut.toFixed(1)} dB`);
    });
  }
});
