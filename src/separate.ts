/**
 * separate.ts — splits a sound into a tonal and a percussive part.
 *
 * Partials are lines along time in a spectrogram, hits are lines along
 * frequency: a running median along time keeps the first, one along frequency
 * the second, and a soft mask compares the two.
 *   D. FitzGerald, "Harmonic/percussive separation using median filtering,"
 *   Proc. DAFx 2010.
 * All channels share one mask, made from their summed power, so each part
 * keeps the stereo image. The tonal part is the input minus the percussive
 * one, so the two always add up to the input.
 */

import { getFFT, hann } from './fft.ts';

/** Length of the median along time, seconds, and along frequency, Hz. */
const TIME_SPAN = 0.18;
const FREQUENCY_SPAN = 800;
/** The percussive part only gets what exceeds the tonal estimate by about this factor (in power): close partials look like a hit to the median along frequency. */
const MARGIN = 4;

/** Replaces `old` by `value` in the sorted run s[o .. o+n). */
function exchange(s: Float32Array, o: number, n: number, old: number, value: number): void {
  let i = o;
  while (s[i] !== old) i++;
  const end = o + n - 1;
  for (; i < end && s[i + 1] < value; i++) s[i] = s[i + 1];
  for (; i > o && s[i - 1] > value; i--) s[i] = s[i - 1];
  s[i] = value;
}

const odd = (n: number): number => 2 * Math.max(1, Math.round((n - 1) / 2)) + 1;

/** The percussive part of each channel. */
export function percussivePart(channels: readonly Float32Array[], sampleRate: number): Float32Array[] {
  const L = channels[0].length;
  const N = 2 ** Math.round(Math.log2(0.043 * sampleRate));
  const hop = N / 4;
  const half = N / 2;
  const bins = half + 1;
  const T = odd((TIME_SPAN * sampleRate) / hop);
  const F = odd((FREQUENCY_SPAN * N) / sampleRate);
  const lag = (T - 1) / 2;
  const reach = (F - 1) / 2;
  const w = hann(N);
  // Hann analysis and synthesis windows at a quarter-frame hop sum to 3/2.
  const gain = 1 / 1.5;
  const fft = getFFT(N);
  const pairs = Math.ceil(channels.length / 2);
  const out = channels.map(() => new Float32Array(L));
  // The last T frames: two channels per transform (real and imaginary part), and their summed power.
  const specRe = Array.from({ length: pairs * T }, () => new Float64Array(N));
  const specIm = Array.from({ length: pairs * T }, () => new Float64Array(N));
  const power = new Float32Array(T * bins);
  const sorted = new Float32Array(T * bins);
  const run = new Float32Array(F);
  const leaving = new Float32Array(bins);
  const mask = new Float64Array(bins);
  const frames = Math.floor((L + half) / hop) + 1;
  for (let k = 0; k < frames + lag; k++) {
    const slot = k % T;
    const now = slot * bins;
    leaving.set(power.subarray(now, now + bins));
    power.fill(0, now, now + bins);
    for (let p = 0; p < pairs; p++) {
      const re = specRe[p * T + slot];
      const im = specIm[p * T + slot];
      const a = channels[2 * p];
      const b = channels[2 * p + 1];
      const start = k * hop - half;
      for (let i = 0; i < N; i++) {
        const s = start + i;
        const inside = s >= 0 && s < L;
        re[i] = inside ? a[s] * w[i] : 0;
        im[i] = inside && b ? b[s] * w[i] : 0;
      }
      fft.forward(re, im);
      for (let i = 0; i < bins; i++) {
        const j = (N - i) % N;
        power[now + i] += re[i] * re[i] + im[i] * im[i] + re[j] * re[j] + im[j] * im[j];
      }
    }
    for (let i = 0; i < bins; i++) exchange(sorted, i * T, T, leaving[i], power[now + i]);
    const c = k - lag; // the frame in the middle of the median
    if (c < 0) continue;
    const mid = (c % T) * bins;
    run.fill(0);
    for (let i = 0; i <= half + reach; i++) {
      exchange(run, 0, F, i >= F ? power[mid + i - F] : 0, i < bins ? power[mid + i] : 0);
      const b = i - reach;
      if (b < 0) continue;
      const hit = run[reach];
      const tone = MARGIN * sorted[b * T + lag];
      mask[b] = hit > 0 ? (hit * hit) / (hit * hit + tone * tone) : 0;
    }
    const start = c * hop - half;
    for (let p = 0; p < pairs; p++) {
      const re = specRe[p * T + (c % T)];
      const im = specIm[p * T + (c % T)];
      // The frame has served its purpose in `power`; its slot is free to change.
      for (let i = 0; i < bins; i++) {
        re[i] *= mask[i];
        im[i] *= mask[i];
        if (i > 0 && i < half) {
          re[N - i] *= mask[i];
          im[N - i] *= mask[i];
        }
      }
      fft.inverse(re, im);
      const a = out[2 * p];
      const b = out[2 * p + 1];
      for (let i = Math.max(0, -start); i < N && start + i < L; i++) {
        a[start + i] += re[i] * w[i] * gain;
        if (b) b[start + i] += im[i] * w[i] * gain;
      }
    }
  }
  return out;
}
