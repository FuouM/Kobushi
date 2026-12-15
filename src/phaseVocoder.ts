/**
 * phaseVocoder.ts — STFT phase-vocoder pitch shift with identity phase locking,
 * plus an optional cepstral formant-preservation stage.
 *
 * Phase vocoder:
 *   J. L. Flanagan and R. M. Golden, "Phase vocoder," Bell System Technical
 *   Journal 45(9):1493–1509, 1966;
 *   M. Dolson, "The phase vocoder: a tutorial," Computer Music Journal
 *   10(4):14–27, 1986.
 * Identity phase locking (peak picking + regions of influence):
 *   J. Laroche and M. Dolson, "Improved phase vocoder time-scale modification
 *   of audio," IEEE Trans. Speech and Audio Processing 7(3):323–332, 1999.
 * Spectral envelope (formant preservation): harmonic-peak interpolation
 * (default, f0 from YIN), or iterative cepstral smoothing ("true envelope"):
 *   S. Imai and Y. Abe, "Spectral envelope extraction by improved cepstral
 *   method," Trans. IECE Japan J62-A(4):217–223, 1979 (in Japanese);
 *   A. Röbel and X. Rodet, "Efficient spectral envelope estimation and its
 *   application to pitch shifting and envelope preservation," Proc. DAFx 2005.
 *
 * Variant implemented: "stretch + resample". The signal is time-stretched by
 * α = ratio with a fixed synthesis hop (N/4), then read α× faster with the
 * windowed-sinc resampler, so output length equals input length and every
 * frequency is multiplied by `ratio`.
 *
 * Formant preservation (`preserveFormants: true`): for each frame, the
 * envelope E(f) of the analysis spectrum is estimated, and the stretched
 * frame's magnitudes are multiplied by E(r·f)/E(f) before resynthesis. After
 * resampling maps f → r·f, the output envelope is E(f_out) again, i.e. the
 * source is shifted while the original envelope is re-applied (equivalently:
 * divide by the shifted envelope, multiply by the original one). The gain is
 * clamped (default +40 dB) to limit noise boosting; downward shifts need large
 * gains because weak high harmonics must be lifted to the formant levels.
 * Magnitudes are also scaled by √ratio so the output RMS matches the input
 * (the harmonic count under a fixed envelope changes by 1/ratio).
 *
 * Time-varying ratio r(n): analysis frames follow the time map
 * tau(n) = Σ_{m<n} r(m) (resample.ts `timeMap`) — synthesis frame k at k·Hs
 * analyses input time tau⁻¹(k·Hs) — so the analysis hop varies; the phase
 * advance already uses each frame's actual analysis hop. The stretched signal
 * is read back at tau(n), and the formant correction uses r at each frame.
 *
 * Latency: one analysis frame (N = 2048 at 44.1 kHz ≈ 46 ms) plus one hop;
 * streamable frame by frame, but this implementation is offline.
 */

import { getFFT, hann, nextPowerOfTwo, princArg } from './fft.ts';
import { resampleByStep, resampleAt, timeMap, invertTimeMap, type SincOptions } from './resample.ts';
import { yin, smoothF0, type YinOptions } from './yin.ts';

export interface PhaseVocoderOptions {
  /** FFT size (power of two). Default nextPow2(0.046 · sampleRate) → 2048 at 44.1 kHz. */
  fftSize?: number;
  /** Overlap factor: synthesis hop = fftSize / overlap. Default 4. */
  overlap?: number;
  /** Re-apply the original spectral envelope after shifting. Default false. */
  preserveFormants?: boolean;
  /**
   * Envelope estimator for formant preservation:
   *  'harmonic' (default) — log-amplitudes of the harmonic peaks (located
   *     from a YIN f0 track) joined by linear interpolation; unvoiced frames
   *     use plain cepstral smoothing of order sampleRate/1000.
   *  'true-envelope' — iterative cepstral smoothing (Röbel & Rodet 2005) of
   *     order ≈ 0.5·sampleRate/f0.
   */
  envelope?: 'harmonic' | 'true-envelope';
  /** Fixed cepstral order for 'true-envelope' (default adaptive from f0). */
  envelopeOrder?: number;
  /** True-envelope iterations. Default 8. */
  envelopeIterations?: number;
  /** Upper clamp on the envelope correction gain, dB. Default 40. */
  maxEnvelopeGainDb?: number;
  /** YIN options for the f0 track used by the envelope estimators. */
  yin?: YinOptions;
  /** Disable phase locking (plain per-bin phase vocoder). Default false. */
  noPhaseLocking?: boolean;
  /** Options for the resampler. */
  resample?: SincOptions;
}

interface EnvelopeWork {
  re: Float64Array;
  im: Float64Array;
  target: Float64Array;
}

/**
 * Cepstrally smoothed log-magnitude envelope (natural log) of a half spectrum
 * `logMag` (N/2+1 bins). With iterations > 0 this is the iterative
 * "true envelope" that rides on spectral peaks rather than their mean.
 */
export function cepstralEnvelope(
  logMag: Float64Array,
  N: number,
  order: number,
  iterations: number,
  out: Float64Array,
  work?: EnvelopeWork,
): void {
  const half = N >> 1;
  const fft = getFFT(N);
  const w: EnvelopeWork = work ?? {
    re: new Float64Array(N),
    im: new Float64Array(N),
    target: new Float64Array(half + 1),
  };
  const target = w.target;
  for (let k = 0; k <= half; k++) target[k] = logMag[k];
  const q = Math.max(1, Math.min(order, half - 1));
  for (let it = 0; it <= iterations; it++) {
    const re = w.re;
    const im = w.im;
    for (let k = 0; k <= half; k++) re[k] = target[k];
    for (let k = 1; k < half; k++) re[N - k] = target[k];
    im.fill(0);
    fft.inverse(re, im); // real cepstrum
    // Lifter: keep quefrencies |n| <= q.
    for (let n = q + 1; n < N - q; n++) re[n] = 0;
    im.fill(0);
    fft.forward(re, im);
    for (let k = 0; k <= half; k++) out[k] = re[k];
    if (it < iterations) {
      for (let k = 0; k <= half; k++) if (out[k] > target[k]) target[k] = out[k];
    }
  }
}

/**
 * Envelope from harmonic peaks: starting at f0, find the strongest bin within
 * ±0.3·f0 of each predicted harmonic (prediction = previous peak + f0, so small
 * f0 errors do not accumulate), then join the peaks' log-magnitudes by linear
 * interpolation (held flat below the first and above the last harmonic).
 * Equivalent in spirit to the peak-based "discrete cepstrum" envelope of
 * T. Galas and X. Rodet, Proc. ICMC 1990, without the cepstral fit.
 */
export function harmonicEnvelope(
  logMag: Float64Array,
  N: number,
  sampleRate: number,
  f0: number,
  out: Float64Array,
): void {
  const half = N >> 1;
  const f0Bins = (f0 * N) / sampleRate;
  const w = Math.max(1, Math.round(0.3 * f0Bins));
  const bins: number[] = [];
  const vals: number[] = [];
  let centre = f0Bins;
  while (centre < half - 1) {
    const lo = Math.max(1, Math.round(centre - w));
    const hi = Math.min(half, Math.round(centre + w));
    let best = lo;
    for (let b = lo + 1; b <= hi; b++) if (logMag[b] > logMag[best]) best = b;
    if (bins.length === 0 || best > bins[bins.length - 1]) {
      bins.push(best);
      vals.push(logMag[best]);
    }
    centre = best + f0Bins;
  }
  if (bins.length === 0) {
    for (let b = 0; b <= half; b++) out[b] = logMag[b];
    return;
  }
  let j = 0;
  for (let b = 0; b <= half; b++) {
    if (b <= bins[0]) out[b] = vals[0];
    else if (b >= bins[bins.length - 1]) out[b] = vals[vals.length - 1];
    else {
      while (bins[j + 1] < b) j++;
      const t = (b - bins[j]) / (bins[j + 1] - bins[j]);
      out[b] = vals[j] + t * (vals[j + 1] - vals[j]);
    }
  }
}

function frameSizes(sampleRate: number, opts: PhaseVocoderOptions): { N: number; Hs: number } {
  const N = opts.fftSize ?? nextPowerOfTwo(Math.round(0.046 * sampleRate));
  return { N, Hs: Math.max(1, Math.round(N / (opts.overlap ?? 4))) };
}

/**
 * Phase-vocoder time stretch (output length round(L·alpha)). `formantRatio`
 * ≠ 1 with `preserveFormants` applies the envelope correction for a later
 * resampling by that ratio.
 */
export function pvStretch(
  x: Float32Array,
  sampleRate: number,
  alpha: number,
  opts: PhaseVocoderOptions = {},
  formantRatio = 1,
): Float32Array {
  const { Hs } = frameSizes(sampleRate, opts);
  return pvStretchMapped(x, sampleRate, Math.round(x.length * alpha), (k) => Math.round((k * Hs) / alpha), () => formantRatio, opts);
}

/**
 * Phase vocoder with an arbitrary time map: frame k, centred at output time
 * k·Hs, analyses the frame centred at input time `posAt(k)`. `ratioAt(t)` is
 * the formant ratio at input time t.
 */
function pvStretchMapped(
  x: Float32Array,
  sampleRate: number,
  Lo: number,
  posAt: (k: number) => number,
  ratioAt: (t: number) => number,
  opts: PhaseVocoderOptions,
): Float32Array {
  const { N, Hs } = frameSizes(sampleRate, opts);
  const half = N >> 1;
  const L = x.length;
  const pad = half;
  const fft = getFFT(N);
  const win = hann(N, true);
  const locking = !opts.noPhaseLocking;
  const formant = opts.preserveFormants === true;
  const envMethod = opts.envelope ?? 'harmonic';
  const envIters = opts.envelopeIterations ?? 8;
  const track = formant ? smoothF0(yin(x, sampleRate, opts.yin)) : null;
  /** f0 (Hz) of the input around sample `centre`, 0 if unvoiced. */
  const f0At = (centre: number): number => {
    if (!track) return 0;
    const i = Math.max(0, Math.min(track.f0.length - 1, Math.round(centre / track.hop)));
    return track.voiced[i] ? track.f0[i] : 0;
  };
  const orderUnvoiced = Math.round(sampleRate / 1000);
  const estimateEnvelope = (lm: Float64Array, centre: number, out: Float64Array, work: EnvelopeWork): void => {
    const f0 = f0At(centre);
    if (f0 <= 0) {
      cepstralEnvelope(lm, N, orderUnvoiced, 0, out, work);
    } else if (envMethod === 'harmonic') {
      harmonicEnvelope(lm, N, sampleRate, f0, out);
    } else {
      const order =
        opts.envelopeOrder ??
        Math.max(orderUnvoiced, Math.min(Math.round(sampleRate / 250), Math.round((0.5 * sampleRate) / f0)));
      cepstralEnvelope(lm, N, order, envIters, out, work);
    }
  };

  const readX = (i: number): number => {
    const j = i - pad;
    return j >= 0 && j < L ? x[j] : 0;
  };

  const K = Math.ceil((Lo + 2 * pad) / Hs) + 1;
  const ypad = new Float64Array(K * Hs + N);
  const wsum = new Float64Array(K * Hs + N);

  const re = new Float64Array(N);
  const im = new Float64Array(N);
  const mag = new Float64Array(half + 1);
  const phA = new Float64Array(half + 1);
  const phAPrev = new Float64Array(half + 1);
  const phS = new Float64Array(half + 1);
  const phSPrev = new Float64Array(half + 1);
  const isPeak = new Uint8Array(half + 1);
  const peaks = new Int32Array(half + 1);
  const logMag = new Float64Array(half + 1);
  const env = new Float64Array(half + 1);
  const envWork: EnvelopeWork = {
    re: new Float64Array(N),
    im: new Float64Array(N),
    target: new Float64Array(half + 1),
  };
  const maxLogGain = ((opts.maxEnvelopeGainDb ?? 40) / 20) * Math.LN10;

  let prevPos = 0;
  for (let k = 0; k < K; k++) {
    const pos = posAt(k);
    for (let n = 0; n < N; n++) {
      re[n] = readX(pos + n) * win[n];
      im[n] = 0;
    }
    fft.forward(re, im);
    let maxMag = 0;
    for (let b = 0; b <= half; b++) {
      const m = Math.hypot(re[b], im[b]);
      mag[b] = m;
      phA[b] = Math.atan2(im[b], re[b]);
      if (m > maxMag) maxMag = m;
    }

    if (k === 0) {
      for (let b = 0; b <= half; b++) phS[b] = phA[b];
    } else {
      const Ha = Math.max(1, pos - prevPos);
      let nPeaks = 0;
      if (locking) {
        isPeak.fill(0);
        const floor = maxMag * 1e-5;
        for (let b = 2; b <= half - 2; b++) {
          const m = mag[b];
          if (m > floor && m > mag[b - 1] && m >= mag[b + 1] && m > mag[b - 2] && m >= mag[b + 2]) {
            isPeak[b] = 1;
            peaks[nPeaks++] = b;
          }
        }
      }
      if (nPeaks === 0) {
        // Plain per-bin phase propagation.
        for (let b = 0; b <= half; b++) {
          const omega = (2 * Math.PI * b) / N;
          const dphi = princArg(phA[b] - phAPrev[b] - omega * Ha);
          phS[b] = phSPrev[b] + (omega + dphi / Ha) * Hs;
        }
      } else {
        // Propagate peak phases with their instantaneous frequency…
        for (let i = 0; i < nPeaks; i++) {
          const p = peaks[i];
          const omega = (2 * Math.PI * p) / N;
          const dphi = princArg(phA[p] - phAPrev[p] - omega * Ha);
          phS[p] = phSPrev[p] + (omega + dphi / Ha) * Hs;
        }
        // …and lock every other bin to the peak whose region it is in.
        // Region boundary = lowest-magnitude bin between adjacent peaks.
        let regionStart = 0;
        for (let i = 0; i < nPeaks; i++) {
          const p = peaks[i];
          let regionEnd = half;
          if (i + 1 < nPeaks) {
            const q = peaks[i + 1];
            let minB = p + 1;
            for (let b = p + 1; b < q; b++) if (mag[b] < mag[minB]) minB = b;
            regionEnd = minB;
          }
          const rot = phS[p] - phA[p];
          for (let b = regionStart; b <= regionEnd; b++) {
            if (b !== p) phS[b] = phA[b] + rot;
          }
          regionStart = regionEnd + 1;
        }
      }
    }

    // Optional formant correction: multiply by E(r·f)/E(f).
    const formantRatio = formant ? ratioAt(pos) : 1;
    if (formantRatio !== 1) {
      // Keeping the envelope fixed while the harmonic spacing changes by r
      // changes the number of harmonics under it by 1/r, i.e. the power by
      // 1/r; √r restores the input loudness (RMS).
      const loudnessComp = Math.sqrt(formantRatio);
      for (let b = 0; b <= half; b++) logMag[b] = Math.log(mag[b] + 1e-9);
      estimateEnvelope(logMag, pos, env, envWork);
      for (let b = 0; b <= half; b++) {
        const src = b * formantRatio;
        if (src >= half) {
          mag[b] = 0;
          continue;
        }
        const i0 = Math.floor(src);
        const fr = src - i0;
        const e = env[i0] + fr * (env[Math.min(half, i0 + 1)] - env[i0]);
        let g = e - env[b];
        if (g > maxLogGain) g = maxLogGain;
        mag[b] *= Math.exp(g) * loudnessComp;
      }
    }

    // Resynthesise.
    for (let b = 0; b <= half; b++) {
      re[b] = mag[b] * Math.cos(phS[b]);
      im[b] = mag[b] * Math.sin(phS[b]);
    }
    im[0] = 0;
    im[half] = 0;
    for (let b = 1; b < half; b++) {
      re[N - b] = re[b];
      im[N - b] = -im[b];
    }
    fft.inverse(re, im);
    const outStart = k * Hs;
    for (let n = 0; n < N; n++) {
      ypad[outStart + n] += re[n] * win[n];
      wsum[outStart + n] += win[n] * win[n];
    }

    phAPrev.set(phA);
    phSPrev.set(phS);
    prevPos = pos;
  }

  const y = new Float32Array(Lo);
  for (let i = 0; i < Lo; i++) {
    const j = i + pad;
    y[i] = ypad[j] / Math.max(wsum[j], 0.1);
  }
  return y;
}

/**
 * Phase-vocoder pitch shift by `ratio` (2 = +12 st), either constant or one
 * value per input sample. Output length = input length. With
 * `preserveFormants`, the spectral envelope is kept.
 */
export function pvShift(
  x: Float32Array,
  sampleRate: number,
  ratio: number | Float32Array,
  opts: PhaseVocoderOptions = {},
): Float32Array {
  if (typeof ratio === 'number') {
    if (ratio === 1) return new Float32Array(x);
    const stretched = pvStretch(x, sampleRate, ratio, opts, ratio);
    return resampleByStep(stretched, ratio, x.length, opts.resample);
  }
  const L = x.length;
  const tau = timeMap(ratio);
  const { Hs } = frameSizes(sampleRate, opts);
  const stretched = pvStretchMapped(
    x,
    sampleRate,
    Math.ceil(tau[L]),
    (k) => Math.round(invertTimeMap(tau, k * Hs)),
    (t) => ratio[Math.max(0, Math.min(L - 1, Math.round(t)))],
    opts,
  );
  return resampleAt(stretched, tau, L, opts.resample);
}
