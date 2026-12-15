/**
 * ac-pitch.ts — autocorrelation pitch tracker with window correction and a
 * Viterbi path, after
 *   P. Boersma, "Accurate short-term analysis of the fundamental frequency
 *   and the harmonics-to-noise ratio of a sampled sound," IFA Proceedings 17
 *   (1993) 97–110
 * (the method behind Praat's "To Pitch (ac)"). Independent implementation
 * from the paper; parameter names and defaults follow it.
 *
 * Per frame (Hann window of 3 periods of fmin):
 *   1. subtract the local mean, window, autocorrelate via FFT (zero-padded so
 *      the correlation is linear), normalise by r(0);
 *   2. divide by the window's own normalised autocorrelation (removes the
 *      taper's bias towards short lags);
 *   3. every local maximum in [1/fmax, 1/fmin] above voicingThreshold/2 is a
 *      voiced candidate: lag and height refined by a parabola, strength
 *      R − octaveCost·log2(fmin·τ);
 *   4. the unvoiced candidate scores
 *      V + max(0, 2 − (localPeak/globalPeak) / (S/(1+V))).
 * A Viterbi path over the candidates (f0-path.ts) gives the track.
 */

import { getFFT, hann, nextPowerOfTwo } from './fft.ts';
import { viterbiPath, type PathCosts, type PitchCandidate } from './f0-path.ts';
import type { F0Track } from './yin.ts';

export interface AcPitchOptions extends PathCosts {
  /** Hz. Default 75 (sets the window: 3 periods). */
  fmin?: number;
  /** Hz. Default 600 (Praat's pitch ceiling; above it, formant-resonant noise yields strong short-lag peaks). */
  fmax?: number;
  /** Frame hop, seconds. Default 0.005. */
  hopSeconds?: number;
  /** Default 0.03. */
  silenceThreshold?: number;
  /** Default 0.45. */
  voicingThreshold?: number;
  /** Default 0.01. */
  octaveCost?: number;
  /** Voiced candidates kept per frame. Default 14. */
  maxCandidates?: number;
}

export function acPitch(x: Float32Array, sampleRate: number, opts: AcPitchOptions = {}): F0Track {
  const fmin = opts.fmin ?? 75;
  const fmax = Math.min(opts.fmax ?? 600, sampleRate / 2);
  const S = opts.silenceThreshold ?? 0.03;
  const V = opts.voicingThreshold ?? 0.45;
  const octaveCost = opts.octaveCost ?? 0.01;
  const maxCand = opts.maxCandidates ?? 14;
  const hop = Math.max(1, Math.round((opts.hopSeconds ?? 0.005) * sampleRate));
  let N = Math.round((3 / fmin) * sampleRate);
  if (N % 2) N++;
  const minLag = Math.max(2, Math.floor(sampleRate / fmax));
  const maxLag = Math.min(Math.ceil(sampleRate / fmin), N - 2);
  const nfft = nextPowerOfTwo(N + maxLag + 2);
  const fft = getFFT(nfft);
  const win = hann(N, false);
  const re = new Float64Array(nfft);
  const im = new Float64Array(nfft);

  // Normalised autocorrelation of the window itself.
  const autocorr = (frame: ArrayLike<number>): Float64Array => {
    re.fill(0);
    im.fill(0);
    for (let i = 0; i < N; i++) re[i] = frame[i];
    fft.forward(re, im);
    for (let k = 0; k < nfft; k++) {
      re[k] = re[k] * re[k] + im[k] * im[k];
      im[k] = 0;
    }
    fft.inverse(re, im);
    const r = new Float64Array(maxLag + 2);
    const r0 = re[0] || 1;
    for (let l = 0; l < r.length; l++) r[l] = re[l] / r0;
    return r;
  };
  const rw = autocorr(win);

  let mean = 0;
  for (let i = 0; i < x.length; i++) mean += x[i];
  mean /= Math.max(1, x.length);
  let globalPeak = 0;
  for (let i = 0; i < x.length; i++) globalPeak = Math.max(globalPeak, Math.abs(x[i] - mean));
  if (globalPeak === 0) globalPeak = 1;

  const nFrames = Math.floor(x.length / hop) + 1;
  const frames: PitchCandidate[][] = [];
  const buf = new Float64Array(N);
  for (let f = 0; f < nFrames; f++) {
    const start = f * hop - N / 2;
    let m = 0;
    for (let i = 0; i < N; i++) {
      const j = start + i;
      buf[i] = j >= 0 && j < x.length ? x[j] : 0;
      m += buf[i];
    }
    m /= N;
    let localPeak = 0;
    for (let i = 0; i < N; i++) {
      buf[i] -= m;
      localPeak = Math.max(localPeak, Math.abs(buf[i]));
      buf[i] *= win[i];
    }
    const cands: PitchCandidate[] = [
      { f: 0, strength: V + Math.max(0, 2 - localPeak / globalPeak / (S / (1 + V))) },
    ];
    if (localPeak > 0) {
      const ra = autocorr(buf);
      const r = (l: number) => ra[l] / rw[l];
      const voiced: PitchCandidate[] = [];
      for (let l = minLag; l <= maxLag; l++) {
        const a = r(l - 1);
        const b = r(l);
        const c = r(l + 1);
        if (b > a && b >= c && b > 0.5 * V) {
          const den = a - 2 * b + c;
          const d = den < 0 ? (0.5 * (a - c)) / den : 0;
          const peak = Math.min(1, b - 0.25 * (a - c) * d);
          const tau = (l + d) / sampleRate;
          voiced.push({ f: 1 / tau, strength: peak - octaveCost * Math.log2(fmin * tau) });
        }
      }
      voiced.sort((p, q) => q.strength - p.strength);
      cands.push(...voiced.slice(0, maxCand));
    }
    frames.push(cands);
  }
  return viterbiPath(frames, hop, sampleRate, opts);
}
