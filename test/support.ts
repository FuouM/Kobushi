/**
 * support.ts — shared signals and measurements for the tests.
 *
 * Signals: synthetic /a/ (F1..F3 = 700, 1220, 2600 Hz) at f0 = 150 Hz and a
 * vibrato variant at 220 Hz ± 3 %, 2 s at 44.1 kHz, unvoiced noise in 0.8–1.1 s.
 */

import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { synthVoice, yin, resampleRate, hann, autocorrelation, levinson, encodeWav } from '../src/index.ts';

export const SR = 44100;
export const F1_TRUE = 700;

/** Voiced analysis regions (seconds), away from the noise segment and edges. */
const REGIONS: [number, number][] = [
  [0.1, 0.7],
  [1.2, 1.9],
];

export const SIGNALS = [
  { name: 'steady150', nominal: 150, vibrato: 0, signal: synthVoice({ sampleRate: SR, f0: 150 }).signal },
  {
    name: 'vibrato220',
    nominal: 220,
    vibrato: 0.03,
    signal: synthVoice({ sampleRate: SR, f0: 220, vibratoDepth: 0.03, vibratoRate: 5.5 }).signal,
  },
];

/** Median YIN f0 (wide search range) over all voiced frames of both regions. */
export function measureF0(x: Float32Array): number {
  const track = yin(x, SR, { fmin: 50, fmax: 900, threshold: 0.15 });
  const pooled: number[] = [];
  for (let i = 0; i < track.f0.length; i++) {
    const t = (i * track.hop) / SR;
    if (track.voiced[i] && REGIONS.some(([a, b]) => t >= a && t < b)) pooled.push(track.f0[i]);
  }
  if (pooled.length === 0) return NaN;
  pooled.sort((p, q) => p - q);
  return pooled[pooled.length >> 1];
}

/**
 * First formant estimate: average autocorrelation over 46 ms frames of the
 * voiced regions (downsampled to 11.025 kHz, pre-emphasis 0.9), LPC order 12,
 * lowest local maximum of |1/A| above 200 Hz.
 */
export function estimateF1(x: Float32Array): number {
  const sr2 = 11025;
  const y = resampleRate(x, SR, sr2);
  const N = 512;
  const p = 12;
  const w = hann(N, false);
  const rSum = new Float64Array(p + 1);
  const frame = new Float64Array(N);
  const r = new Float64Array(p + 1);
  for (const [a, b] of REGIONS) {
    for (let s = Math.round(a * sr2); s + N <= Math.round(b * sr2); s += N / 2) {
      for (let i = 0; i < N; i++) {
        const v = y[s + i] - 0.9 * (s + i > 0 ? y[s + i - 1] : 0);
        frame[i] = v * w[i];
      }
      autocorrelation(frame, p, r);
      for (let i = 0; i <= p; i++) rSum[i] += r[i];
    }
  }
  rSum[0] *= 1 + 1e-6;
  const { a } = levinson(rSum, p);
  const resp = (f: number): number => {
    const om = (2 * Math.PI * f) / sr2;
    let re = 0;
    let im = 0;
    for (let k = 0; k <= p; k++) {
      re += a[k] * Math.cos(om * k);
      im -= a[k] * Math.sin(om * k);
    }
    return 1 / (re * re + im * im);
  };
  let prev2 = resp(195);
  let prev1 = resp(200);
  for (let f = 205; f < 5000; f += 5) {
    const cur = resp(f);
    if (prev1 > prev2 && prev1 >= cur) return f - 5;
    prev2 = prev1;
    prev1 = cur;
  }
  return NaN;
}

export function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
}

/** Set KOBUSHI_AUDIO_DIR to write every test signal and output as WAV for listening. */
const AUDIO_DIR = process.env.KOBUSHI_AUDIO_DIR;
if (AUDIO_DIR) mkdirSync(AUDIO_DIR, { recursive: true });

export function saveAudio(name: string, x: Float32Array): void {
  if (AUDIO_DIR) writeFileSync(join(AUDIO_DIR, `${name}.wav`), encodeWav(x, SR));
}

/**
 * Median harmonics-to-noise ratio (dB) over 40 ms frames, from the peak of the
 * normalised autocorrelation in the 70–800 Hz lag range (Boersma 1993's HNR
 * without the window correction). Frames that are silent or not periodic
 * (peak < 0.5) are skipped. Jittery overlap-add (grains placed off their
 * period) lowers it; a clean shifter stays near the input's value.
 */
export function harmonicsToNoise(x: Float32Array, sr = SR): number {
  const N = Math.round(0.04 * sr);
  const lo = Math.round(sr / 800);
  const hi = Math.round(sr / 70);
  const step = Math.round(0.01 * sr);
  const vals: number[] = [];
  for (let s = 0; s + N + hi < x.length; s += step) {
    let e0 = 0;
    for (let i = 0; i < N; i++) e0 += x[s + i] * x[s + i];
    if (e0 / N < 1e-4) continue;
    let e1 = 0;
    for (let i = 0; i < N; i++) e1 += x[s + lo + i] * x[s + lo + i];
    let best = 0;
    for (let l = lo; l <= hi; l++) {
      let c = 0;
      for (let i = 0; i < N; i++) c += x[s + i] * x[s + i + l];
      const r = c / Math.sqrt(e0 * e1 + 1e-30);
      if (r > best) best = r;
      // slide the energy of the lagged frame by one sample
      e1 += x[s + l + N] * x[s + l + N] - x[s + l] * x[s + l];
    }
    if (best > 0.5) vals.push(10 * Math.log10(best / Math.max(1e-9, 1 - best)));
  }
  vals.sort((a, b) => a - b);
  return vals.length ? vals[vals.length >> 1] : NaN;
}
