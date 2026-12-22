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
 * (default, f0 from the default tracker), or iterative cepstral smoothing ("true envelope"):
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
 * Phase Gradient Heap Integration (`phase: 'pghi'`):
 *   Z. Průša, P. Balazs and P. L. Søndergaard, "A noniterative method for
 *   reconstruction of phase from STFT magnitude," IEEE/ACM Trans. ASLP
 *   25(5):1154–1164, 2017;
 *   Z. Průša and N. Holighaus, "Phase vocoder done right," Proc. EUSIPCO
 *   2017, pp. 976–980.
 * Implemented from the second paper (arXiv:2202.07382), eqs. (13)–(18) and
 * Algorithm 1 (pghi.ts). Both phase derivatives come from the analysis
 * phases by centred differences (one frame of look-ahead): Δt is the
 * heterodyned frame-to-frame difference over each actual analysis hop, Δf the
 * bin-to-bin difference of the window-centred phase, scaled by Hs/Ha (the
 * paper's b_s/b_a). Each synthesis frame is integrated outward from its
 * largest coefficients over the synthesis magnitudes (after any formant
 * correction); the first frame keeps its analysis phase.
 *
 * Latency: one analysis frame (N = 2048 at 44.1 kHz ≈ 46 ms) plus one hop
 * (plus one more hop with PGHI); streamable frame by frame, but this
 * implementation is offline.
 */

import { getFFT, nextPowerOfTwo, princArg } from './fft.ts';
import { resampleByStep, resampleAt, timeMap, invertTimeMap, type SincOptions } from './resample.ts';
import type { F0Track } from './yin.ts';
import { trackF0 } from './f0.ts';
import { PghiIntegrator } from './pghi.ts';
import { makeWindow, type WindowShape } from './windows.ts';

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
   *     from the f0 track) joined by linear interpolation; unvoiced frames
   *     use plain cepstral smoothing of order sampleRate/1000.
   *  'true-envelope' — iterative cepstral smoothing (Röbel & Rodet 2005) of
   *     order ≈ 0.5·sampleRate/f0.
   */
  envelope?: 'harmonic' | 'true-envelope' | 'cepstral';
  /**
   * Fixed cepstral order for 'true-envelope' and 'cepstral' (default
   * adaptive from f0: ≈ 0.5·sampleRate/f0, between sampleRate/1000 and
   * sampleRate/250). 'cepstral' is the same smoothing without the
   * true-envelope iterations (the envelope follows the spectrum's mean, not
   * its peaks).
   */
  envelopeOrder?: number;
  /** True-envelope iterations. Default 8. */
  envelopeIterations?: number;
  /** Upper clamp on the envelope correction gain, dB. Default 40. */
  maxEnvelopeGainDb?: number;
  /** Precomputed f0 track for the envelope estimators. If omitted, the default tracker (`trackF0`) runs on the input. */
  f0Track?: F0Track;
  /** Disable phase locking (plain per-bin phase vocoder). Default false. Same as `phaseLocking: 'none'`. */
  noPhaseLocking?: boolean;
  /**
   * Phase locking of the vocoder phases (Laroche & Dolson 1999).
   * 'identity' (default): bins around a peak keep their analysis phase
   *   offset from the peak.
   * 'scaled': the offset is multiplied by `lockingScale` (default: the
   *   frame's stretch factor Hs/Ha), the paper's scaled phase locking.
   * 'none': every bin propagates its own phase (more phasiness).
   */
  phaseLocking?: 'identity' | 'scaled' | 'none';
  /** β of scaled phase locking. Default: the frame's stretch factor Hs/Ha. */
  lockingScale?: number;
  /** A peak must exceed this many bins on each side. Default 2. */
  peakNeighbours?: number;
  /** Peaks below this fraction of the frame's largest magnitude are ignored. Default 1e-5. */
  peakThreshold?: number;
  /**
   * Transient handling. 'none' (default). 'reset': at frames whose spectrum
   * jumps (see `transientThreshold`) the synthesis phases are reset to the
   * analysis phases, which keeps attacks sharp instead of smeared (phase
   * reset, cf. Duxbury, Davies & Sandler 2001; Röbel 2003).
   */
  transients?: 'none' | 'reset';
  /** Share of significant bins whose magnitude rose by ≥ 6 dB since the previous frame that marks a transient. Default 0.35. */
  transientThreshold?: number;
  /** FFT window. Default 'hann'. */
  window?: WindowShape;
  /**
   * With `preserveFormants`, move the formants by this frequency ratio
   * instead of keeping them (1.2 ≈ formants up 3 st). Default 1.
   */
  formantShift?: number;
  /** With `preserveFormants`, scale magnitudes by √ratio so the loudness matches the input. Default true. */
  loudnessCompensation?: boolean;
  /**
   * How synthesis phases are made.
   * 'vocoder' (default): propagate analysis phases (with identity locking
   *   unless `noPhaseLocking`).
   * 'pghi': Phase Gradient Heap Integration from the synthesis magnitudes
   *   alone (Průša & Holighaus 2017), see the header.
   */
  phase?: 'vocoder' | 'pghi';
  /** PGHI: bins below this fraction of the larger of the current and previous frame maxima get a random phase. Default 1e-6 (the paper's). */
  pghiTolerance?: number;
  /** Options for the resampler. */
  resample?: SincOptions;
}

/** `pghiTolerance`'s default (the paper's). */
export const PGHI_TOLERANCE = 1e-6;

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

/**
 * Transient test for phase reset: among bins above −60 dB of the frame's
 * peak, the share whose magnitude rose by at least 6 dB (×2) since the
 * previous analysis frame reaches `threshold`.
 */
function isTransient(mag: Float64Array, prev: Float64Array, maxMag: number, half: number, threshold: number): boolean {
  const floor = maxMag * 1e-3;
  let n = 0;
  let rising = 0;
  for (let b = 1; b < half; b++) {
    if (mag[b] <= floor) continue;
    n++;
    if (mag[b] >= 2 * prev[b]) rising++;
  }
  return n > 0 && rising >= threshold * n;
}

/** The vocoder's FFT size N and synthesis hop Hs for a sample rate and options. */
export function frameSizes(sampleRate: number, opts: PhaseVocoderOptions): { N: number; Hs: number } {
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
  const win = makeWindow(opts.window ?? 'hann', N, true);
  const lockMode = opts.noPhaseLocking ? 'none' : (opts.phaseLocking ?? 'identity');
  const locking = lockMode !== 'none';
  const scaled = lockMode === 'scaled';
  const peakNb = Math.max(1, Math.round(opts.peakNeighbours ?? 2));
  const peakRel = opts.peakThreshold ?? 1e-5;
  const transientReset = opts.transients === 'reset';
  const transientThreshold = opts.transientThreshold ?? 0.35;
  const formant = opts.preserveFormants === true;
  const formantShift = opts.formantShift ?? 1;
  const loudnessOn = opts.loudnessCompensation ?? true;
  const envMethod = opts.envelope ?? 'harmonic';
  const envIters = opts.envelopeIterations ?? 8;
  const track = formant ? (opts.f0Track ?? trackF0(x, sampleRate)) : null;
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
      cepstralEnvelope(lm, N, order, envMethod === 'cepstral' ? 0 : envIters, out, work);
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
  const phAPrev = new Float64Array(half + 1);
  const phS = new Float64Array(half + 1);
  const phSPrev = new Float64Array(half + 1);
  const isPeak = new Uint8Array(half + 1);
  const prevMag = new Float64Array(transientReset ? half + 1 : 0);
  const peaks = new Int32Array(half + 1);
  const logMag = new Float64Array(half + 1);
  const env = new Float64Array(half + 1);
  const envWork: EnvelopeWork = {
    re: new Float64Array(N),
    im: new Float64Array(N),
    target: new Float64Array(half + 1),
  };
  const maxLogGain = ((opts.maxEnvelopeGainDb ?? 40) / 20) * Math.LN10;

  interface Frame {
    pos: number;
    /** Analysis magnitude and phase. */
    mag: Float64Array;
    phA: Float64Array;
    maxMag: number;
    /** Synthesis magnitude (after any formant correction). */
    smag: Float64Array;
  }
  const newFrame = (): Frame => ({
    pos: 0,
    mag: new Float64Array(half + 1),
    phA: new Float64Array(half + 1),
    maxMag: 0,
    smag: new Float64Array(half + 1),
  });
  const analyseFrame = (k: number, f: Frame): void => {
    const pos = posAt(k);
    f.pos = pos;
    for (let n = 0; n < N; n++) {
      re[n] = readX(pos + n) * win[n];
      im[n] = 0;
    }
    fft.forward(re, im);
    let maxMag = 0;
    for (let b = 0; b <= half; b++) {
      const m = Math.sqrt(re[b] * re[b] + im[b] * im[b]);
      f.mag[b] = m;
      f.smag[b] = m;
      f.phA[b] = Math.atan2(im[b], re[b]);
      if (m > maxMag) maxMag = m;
    }
    f.maxMag = maxMag;

    // Optional formant correction: multiply by E(r·f/φ)/E(f) (φ = formantShift).
    const formantRatio = formant ? ratioAt(pos) : 1;
    if (formantRatio !== 1 || (formant && formantShift !== 1)) {
      // Keeping the envelope fixed while the harmonic spacing changes by r
      // changes the number of harmonics under it by 1/r, i.e. the power by
      // 1/r; √r restores the input loudness (RMS).
      const loudnessComp = loudnessOn ? Math.sqrt(formantRatio) : 1;
      const srcScale = formantShift === 1 ? formantRatio : formantRatio / formantShift;
      for (let b = 0; b <= half; b++) logMag[b] = Math.log(f.mag[b] + 1e-9);
      estimateEnvelope(logMag, pos, env, envWork);
      for (let b = 0; b <= half; b++) {
        const src = b * srcScale;
        if (src >= half) {
          f.smag[b] = 0;
          continue;
        }
        const i0 = Math.floor(src);
        const fr = src - i0;
        const e = env[i0] + fr * (env[Math.min(half, i0 + 1)] - env[i0]);
        let g = e - env[b];
        if (g > maxLogGain) g = maxLogGain;
        f.smag[b] = f.mag[b] * Math.exp(g) * loudnessComp;
      }
    }
  };

  const pghi = opts.phase === 'pghi' ? new PghiIntegrator(N, opts.pghiTolerance ?? PGHI_TOLERANCE) : null;
  const dt = new Float64Array(half + 1);
  const df = new Float64Array(half + 1);
  const phC = new Float64Array(half + 1);
  /** PGHI inputs from the analysis phases: Δt (rad/sample, centred difference) and Δf (rad/bin, window-centred, scaled by Hs/Ha). */
  const phaseDerivatives = (k: number): void => {
    const hb = k > 0 ? Math.max(1, cur.pos - prevF.pos) : 0;
    const hf = k + 1 < K ? Math.max(1, next.pos - cur.pos) : 0;
    for (let m = 0; m <= half; m++) {
      const w = (2 * Math.PI * m) / N;
      let sum = 0;
      let n = 0;
      if (hb) {
        sum += princArg(cur.phA[m] - prevF.phA[m] - w * hb) / hb + w;
        n++;
      }
      if (hf) {
        sum += princArg(next.phA[m] - cur.phA[m] - w * hf) / hf + w;
        n++;
      }
      dt[m] = n ? sum / n : w;
      phC[m] = cur.phA[m] + Math.PI * m;
    }
    const alpha = Hs / (((hb || hf) + (hf || hb)) / 2);
    for (let m = 0; m <= half; m++) {
      const back = m > 0 ? princArg(phC[m] - phC[m - 1]) : null;
      const fwd = m < half ? princArg(phC[m + 1] - phC[m]) : null;
      const d = back === null ? fwd! : fwd === null ? back : (back + fwd) / 2;
      df[m] = alpha * d;
    }
  };
  let prevF = newFrame();
  let cur = newFrame();
  let next = newFrame();
  analyseFrame(0, cur);
  let prevPos = 0;
  for (let k = 0; k < K; k++) {
    if (pghi) {
      if (k + 1 < K) analyseFrame(k + 1, next);
      else next.smag.fill(0);
    } else if (k > 0) {
      analyseFrame(k, cur);
    }
    const pos = cur.pos;
    const mag = cur.mag;
    const phA = cur.phA;
    const reset = transientReset && k > 0 && isTransient(mag, prevMag, cur.maxMag, half, transientThreshold);

    if (reset) {
      // Phase reset: restart from the analysis phases (PGHI: from this frame).
      if (pghi) {
        phaseDerivatives(k);
        for (let b = 0; b <= half; b++) phC[b] = phA[b] + Math.PI * b;
        pghi.start(phC, dt, phS);
      } else {
        for (let b = 0; b <= half; b++) phS[b] = phA[b];
      }
    } else if (pghi) {
      phaseDerivatives(k);
      if (k === 0) {
        for (let b = 0; b <= half; b++) phC[b] = phA[b] + Math.PI * b;
        pghi.start(phC, dt, phS);
      } else {
        pghi.frame(prevF.smag, cur.smag, dt, df, Hs, phS);
      }
    } else if (k === 0) {
      for (let b = 0; b <= half; b++) phS[b] = phA[b];
    } else {
      const Ha = Math.max(1, pos - prevPos);
      let nPeaks = 0;
      if (locking) {
        isPeak.fill(0);
        const floor = cur.maxMag * peakRel;
        for (let b = peakNb; b <= half - peakNb; b++) {
          const m = mag[b];
          if (m <= floor) continue;
          let peak = true;
          for (let d = 1; d <= peakNb; d++) {
            if (!(m > mag[b - d] && m >= mag[b + d])) {
              peak = false;
              break;
            }
          }
          if (peak) {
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
        // Propagate peak phases with their instantaneous frequency, then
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
          if (scaled) {
            const beta = opts.lockingScale ?? Hs / Ha;
            for (let b = regionStart; b <= regionEnd; b++) {
              if (b !== p) phS[b] = phS[p] + beta * princArg(phA[b] - phA[p]);
            }
          } else {
            const rot = phS[p] - phA[p];
            for (let b = regionStart; b <= regionEnd; b++) {
              if (b !== p) phS[b] = phA[b] + rot;
            }
          }
          regionStart = regionEnd + 1;
        }
      }
    }

    // Resynthesise (PGHI phases are measured from the window centre: shift back by N/2).
    const smag = cur.smag;
    for (let b = 0; b <= half; b++) {
      const ph = pghi ? phS[b] - Math.PI * b : phS[b];
      re[b] = smag[b] * Math.cos(ph);
      im[b] = smag[b] * Math.sin(ph);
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
    if (transientReset) prevMag.set(mag);
    prevPos = pos;
    if (pghi) [prevF, cur, next] = [cur, next, prevF];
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
    // Unity ratio is a copy, unless the formants are to move.
    if (ratio === 1 && !(opts.preserveFormants && (opts.formantShift ?? 1) !== 1)) return new Float32Array(x);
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
