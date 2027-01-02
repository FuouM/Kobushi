/**
 * onsets.ts — attacks (drum hits, plucked and struck notes) in one or more
 * channels, to the sample, for the shifters that keep attacks unstretched.
 *
 * Detection is a spectral flux: the mean rise, in dB, of third-octave bands
 * against the frame half a window earlier, taken over the band and its two
 * neighbours so that vibrato does not count as a rise.
 *   S. Dixon, "Onset detection revisited," Proc. DAFx 2006, pp. 133–137;
 *   S. Böck and G. Widmer, "Maximum filter vibrato suppression for onset
 *   detection," Proc. DAFx 2013.
 * Each peak is then placed to the sample by the energy before and after
 * (`place`).
 */

import { getFFT, hann } from './fft.ts';

/** Mean rise over the bands, dB, that counts as an attack. */
export const ONSET_THRESHOLD = 3;
/** Rises further than this below the loudest band of the whole signal are ignored. */
const FLOOR = 1e-6;
/** No two attacks closer than this, seconds. */
const MIN_SPACING = 0.03;

/** Time compared before and after an attack, seconds: for the waveform, its first and its second difference. */
const SPANS = [0.01, 0.005, 0.003];

/** First bins of the third-octave bands from 40 Hz up (at least one bin each), and the end of the last. */
function bandEdges(sampleRate: number, N: number): number[] {
  const edges: number[] = [];
  const top = Math.min(N / 2, Math.round((16000 * N) / sampleRate));
  for (let f = 40; ; f *= 2 ** (1 / 3)) {
    const b = Math.max(Math.round((f * N) / sampleRate), edges.length ? edges[edges.length - 1] + 1 : 1);
    if (b >= top) break;
    edges.push(b);
  }
  edges.push(top);
  return edges;
}

/** Attack positions in samples, increasing. The channels are one sound: they have the same length and share the result. */
export function findOnsets(channels: readonly Float32Array[], sampleRate: number, threshold = ONSET_THRESHOLD): number[] {
  const L = channels[0].length;
  const N = 2 ** Math.round(Math.log2(0.021 * sampleRate));
  const hop = N / 4;
  const frames = Math.floor(L / hop) + 1;
  const edges = bandEdges(sampleRate, N);
  const bands = edges.length - 1;
  const level = new Float32Array(frames * bands);
  const w = hann(N);
  const fft = getFFT(N);
  const re = new Float64Array(N);
  const im = new Float64Array(N);
  for (let c = 0; c < channels.length; c += 2) {
    const a = channels[c];
    const b = channels[c + 1];
    for (let k = 0; k < frames; k++) {
      const start = k * hop - N / 2;
      for (let i = 0; i < N; i++) {
        const s = start + i;
        const inside = s >= 0 && s < L;
        re[i] = inside ? a[s] * w[i] : 0;
        im[i] = inside && b ? b[s] * w[i] : 0;
      }
      fft.forward(re, im);
      for (let q = 0; q < bands; q++) {
        let e = 0;
        for (let i = edges[q]; i < edges[q + 1]; i++) e += re[i] * re[i] + im[i] * im[i] + re[N - i] * re[N - i] + im[N - i] * im[N - i];
        level[k * bands + q] += e;
      }
    }
  }
  let max = 0;
  for (let i = 0; i < level.length; i++) max = Math.max(max, level[i]);
  if (max === 0) return [];
  for (let i = 0; i < level.length; i++) level[i] = 10 * Math.log10(level[i] / max + FLOOR);

  const flux = new Float32Array(frames);
  for (let k = 0; k < frames; k++) {
    let sum = 0;
    for (let q = 0; q < bands; q++) {
      let before = 10 * Math.log10(FLOOR);
      if (k >= 2) for (let j = Math.max(0, q - 1); j <= Math.min(bands - 1, q + 1); j++) before = Math.max(before, level[(k - 2) * bands + j]);
      sum += Math.max(0, level[k * bands + q] - before);
    }
    flux[k] = sum / bands;
  }

  const reach = Math.max(1, Math.round((MIN_SPACING * sampleRate) / hop / 2));
  const spacing = Math.round(MIN_SPACING * sampleRate);
  const onsets: number[] = [];
  for (let k = 0; k < frames; k++) {
    if (flux[k] < threshold) continue;
    let peak = true;
    for (let j = Math.max(0, k - reach); peak && j <= Math.min(frames - 1, k + reach); j++) peak = flux[j] < flux[k] || (flux[j] === flux[k] && j >= k);
    if (!peak) continue;
    const at = place(channels, k * hop - N / 2, k * hop + N / 2, sampleRate);
    if (onsets.length === 0 || at - onsets[onsets.length - 1] >= spacing) onsets.push(at);
  }
  return onsets;
}

/**
 * The sample in [lo, hi) with the largest rise of energy from the samples just
 * before it to those from it on. Measured in the waveform and in its first and
 * second difference; the one whose largest rise stands out most from its other
 * rises decides: a low drum shows in the first, a quiet hi-hat under loud
 * chords only in the last.
 */
function place(channels: readonly Float32Array[], lo: number, hi: number, sampleRate: number): number {
  const L = channels[0].length;
  const pad = Math.ceil(SPANS[0] * sampleRate);
  const from = lo - pad;
  const n = hi - lo + 2 * pad;
  let clearest = 0;
  let at = Math.max(0, lo);
  const sum = new Float64Array(n + 1); // running sum of the energy
  const rise = new Float64Array(n);
  for (let order = 0; order < SPANS.length; order++) {
    for (let i = 0; i < n; i++) {
      const s = from + i;
      let e = 0;
      if (s >= 0 && s < L) {
        for (const x of channels) {
          const one = s > 0 ? x[s - 1] : 0;
          const two = s > 1 ? x[s - 2] : 0;
          const v = order === 0 ? x[s] : order === 1 ? x[s] - one : x[s] - 2 * one + two;
          e += v * v;
        }
      }
      sum[i + 1] = sum[i] + e;
    }
    const w = Math.max(2, Math.round(SPANS[order] * sampleRate));
    const floor = sum[n] * 1e-6 + 1e-30;
    const first = Math.max(pad, -from);
    const end = Math.min(n - pad, L - from);
    let peak = first;
    for (let i = first; i < end; i++) {
      rise[i] = (sum[i + w] - sum[i] + floor) / (sum[i] - sum[i - w] + floor);
      // The last of equals: until the attack itself every window holds all of it.
      if (rise[i] >= rise[peak] * (1 - 1e-9)) peak = i;
    }
    let other = 1;
    for (let i = first; i < end; i++) if (Math.abs(i - peak) > w) other = Math.max(other, rise[i]);
    if (rise[peak] / other > clearest) {
      clearest = rise[peak] / other;
      at = from + peak;
    }
  }
  return at;
}
