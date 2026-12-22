/**
 * signalsmith.ts — pitch shifting with the Signalsmith Stretch algorithm.
 *
 * TypeScript port of the spectral processing in signalsmith-stretch.h v1.3.2
 * and the STFT in signalsmith-linear/stft.h (https://github.com/Signalsmith-Audio/
 * signalsmith-stretch, MIT licence, Copyright (c) 2022 Geraint Luff /
 * Signalsmith Audio Ltd.; https://github.com/Signalsmith-Audio/linear, MIT
 * licence, Copyright (c) 2025 Signalsmith Audio; full text in
 * THIRD_PARTY_NOTICES.md).
 *
 * Per block (120 ms Kaiser window, 30 ms interval, the library's
 * `presetDefault`; spectrum bins at half-bin offsets):
 *   1. spectral peaks (energy above a smoothed energy curve) are mapped to
 *      their shifted frequencies; bins between peaks follow a smooth-step
 *      map, so each output bin reads from a fractional input bin;
 *   2. with formant compensation, the energy of every input bin is rescaled
 *      by envelope(shifted f) / envelope(f), the envelope being a peak-hold
 *      of the energy with a decay set by the f0;
 *   3. output phases are predicted from the previous output block (phase
 *      vocoder) and then re-predicted from the neighbouring output bins
 *      (±1 and ±fftSize/interval bins) using the input's phase differences,
 *      which keeps harmonics coherent without explicit peak locking.
 *
 * Differences from the C++ library, all forced by offline use in this
 * library: the whole signal is processed with blocks centred on multiples of
 * the interval (no streaming latency, seek or silence handling); the FFT size
 * is the next power of two ≥ the block (the library picks a 2^a·3^b·5^c size);
 * the transpose factor and the formant base frequency are set per block from
 * the per-sample ratio curve and the f0 track (the library's API allows
 * changing both between blocks); a block with no f0 (no track, or 0 in the
 * track) uses the library's own rough estimate from the three highest
 * spectral peaks, as the library does when no base frequency is set. Input
 * time = output time (no stretch), so the
 * previous analysis is always exactly one interval back. Added here: optional
 * loudness compensation (`loudnessCompensation`).
 */

import { getFFT, nextPowerOfTwo } from './fft.ts';
import type { F0Track } from './yin.ts';

export interface SignalsmithOptions {
  /** Block length, seconds. Default 0.12 (presetDefault). */
  blockSeconds?: number;
  /** Interval between blocks, seconds. Default 0.03 (presetDefault). */
  intervalSeconds?: number;
  /** Frequency (Hz) above which partials are offset rather than scaled; 0 = scale everything. Default 8000 (the library's command-line default). */
  tonalityLimit?: number;
  /** Keep the spectral envelope (formants) in place. Default true. */
  formantCompensation?: boolean;
  /**
   * With formant compensation, also scale energy by the transpose factor so
   * the output RMS matches the input (a fixed envelope over 1/factor times as
   * many harmonics). Not in the library; the same correction as 'pv-formant'.
   * Default true.
   */
  loudnessCompensation?: boolean;
  /** f0 used as the formant analysis base frequency. Blocks where it is 0, and every block without a track, use the library's estimate from the spectrum. */
  f0Track?: F0Track;
  /**
   * Formant shift as a frequency ratio, the library's `setFormantFactor`
   * (1.2 ≈ formants up 3 st). Default 1. Applied with or without
   * `formantCompensation` (without it, formants move by ratio × formantShift).
   */
  formantShift?: number;
  /**
   * Fixed formant analysis base frequency in Hz, the library's
   * `setFormantBase` (sets how much the envelope is smoothed). Default 0: use
   * the f0 track, or the library's estimate.
   */
  formantBaseHz?: number;
}

const NOISE_FLOOR = 1e-15;

function bessel0(x: number): number {
  const significanceLimit = 1e-4;
  let result = 0;
  let term = 1;
  let m = 0;
  while (term > significanceLimit) {
    result += term;
    ++m;
    term *= (x * x) / (4 * m * m);
  }
  return result;
}

/** Kaiser::withBandwidth(bandwidth, heuristicOptimal = true).fill(size, warp = 0, isForSynthesis = true), then forcePerfectReconstruction. */
function stretchWindow(size: number, interval: number): Float64Array {
  let bandwidth = size / interval;
  bandwidth = bandwidth + 8 / ((bandwidth + 3) * (bandwidth + 3)) + 0.25 * Math.max(3 - bandwidth, 0);
  bandwidth = Math.max(bandwidth, 2);
  const beta = Math.sqrt(bandwidth * bandwidth * 0.25 - 1) * Math.PI;
  const invB0 = 1 / bessel0(beta);
  const w = new Float64Array(size);
  const offsetI = size & 1 ? 1 : 0;
  for (let i = 0; i < size; i++) {
    const r = (2 * i + offsetI) / size - 1;
    w[i] = bessel0(beta * Math.sqrt(1 - r * r)) * invB0;
  }
  for (let i = 0; i < interval; i++) {
    let sum2 = 0;
    for (let k = i; k < size; k += interval) sum2 += w[k] * w[k];
    const factor = 1 / Math.sqrt(sum2);
    for (let k = i; k < size; k += interval) w[k] *= factor;
  }
  return w;
}

interface Peak {
  input: number;
  output: number;
}

/** Bands of one block: float64 on the CPU, float32 from the GPU (bench/gpu/signalsmith.ts). */
type Bands = Float64Array | Float32Array;

/**
 * What the phase prediction of one block reads besides the output: per band,
 * all from the input. `pred` is the input read at the band's mapped bin
 * (fractional), `predEnergy` the energy it gets. The preliminary prediction
 * multiplies the previous output (advanced one interval) by `twist` (pred ·
 * conj(the previous input, advanced, read at the same bin)) and divides by
 * `norm` (the larger of this and the previous block's predEnergy, plus a
 * noise floor). The re-prediction adds the output of band b − 1 times
 * `down` (pred · conj(the input read one bin lower)), of band b − longStep
 * times `downLong`, and of bands b + 1 and b + longStep times the conjugates
 * of `up` and `upLong` (their pred · conj(the input read one bin, longStep
 * bins, below their mapped bins)).
 */
export interface SignalsmithBlock {
  predRe: Bands;
  predIm: Bands;
  predEnergy: Bands;
  twistRe: Bands;
  twistIm: Bands;
  norm: Bands;
  downRe: Bands;
  downIm: Bands;
  downLongRe: Bands;
  downLongIm: Bands;
  upRe: Bands;
  upIm: Bands;
  upLongRe: Bands;
  upLongIm: Bands;
}

/**
 * One block's output spectrum from the previous one (in place): advanced by
 * one interval's expected phase (`advanceCos`, `advanceSin` per band), the
 * preliminary phase-vocoder prediction, then the re-prediction from the
 * neighbouring bands, band after band upward (timeFactor = 1), each scaled
 * to its predEnergy.
 */
export function signalsmithPredict(outRe: Float64Array, outIm: Float64Array, advanceCos: Bands, advanceSin: Bands, blk: SignalsmithBlock, longStep: number): void {
  const bands = outRe.length;
  for (let b = 0; b < bands; b++) {
    const cr = advanceCos[b];
    const ci = advanceSin[b];
    const r = outRe[b];
    const i = outIm[b];
    outRe[b] = r * cr - i * ci;
    outIm[b] = r * ci + i * cr;
  }
  for (let b = 0; b < bands; b++) {
    const tr = blk.twistRe[b];
    const ti = blk.twistIm[b];
    const pr = outRe[b] * tr - outIm[b] * ti;
    const pi = outRe[b] * ti + outIm[b] * tr;
    const d = blk.norm[b];
    outRe[b] = pr / d;
    outIm[b] = pi / d;
  }
  for (let b = 0; b < bands; b++) {
    let phr = 0;
    let phi = 0;
    if (b > 0) {
      let tr = blk.downRe[b];
      let ti = blk.downIm[b];
      phr += outRe[b - 1] * tr - outIm[b - 1] * ti;
      phi += outRe[b - 1] * ti + outIm[b - 1] * tr;
      if (b >= longStep) {
        tr = blk.downLongRe[b];
        ti = blk.downLongIm[b];
        phr += outRe[b - longStep] * tr - outIm[b - longStep] * ti;
        phi += outRe[b - longStep] * ti + outIm[b - longStep] * tr;
      }
    }
    if (b < bands - 1) {
      let tr = blk.upRe[b];
      let ti = blk.upIm[b];
      // upBin.output · conj(twist)
      phr += outRe[b + 1] * tr + outIm[b + 1] * ti;
      phi += outIm[b + 1] * tr - outRe[b + 1] * ti;
      if (b < bands - longStep) {
        const u = b + longStep;
        tr = blk.upLongRe[b];
        ti = blk.upLongIm[b];
        phr += outRe[u] * tr + outIm[u] * ti;
        phi += outIm[u] * tr - outRe[u] * ti;
      }
    }
    // makeOutput
    let pn = phr * phr + phi * phi;
    if (pn <= NOISE_FLOOR) {
      phr = blk.predRe[b];
      phi = blk.predIm[b];
      pn = phr * phr + phi * phi + NOISE_FLOOR;
    }
    const g = Math.sqrt(blk.predEnergy[b] / pn);
    outRe[b] = phr * g;
    outIm[b] = phi * g;
  }
}

/**
 * Block length, interval and FFT size in samples, the block window and its
 * peak (where block time 0 sits), the re-prediction's long step and the
 * energy smoothing's slew.
 */
export function signalsmithLayout(
  sampleRate: number,
  opts: SignalsmithOptions = {},
): { block: number; interval: number; fftSize: number; window: Float64Array; peak: number; longStep: number; slew: number } {
  const block = Math.trunc(sampleRate * (opts.blockSeconds ?? 0.12));
  const interval = Math.trunc(sampleRate * (opts.intervalSeconds ?? 0.03));
  const fftSize = nextPowerOfTwo(block);
  const window = stretchWindow(block, interval);
  let peak = block >> 1;
  for (let i = 0; i < block; i++) if (window[i] > window[peak]) peak = i;
  const smoothingBins = fftSize / interval;
  return { block, interval, fftSize, window, peak, longStep: Math.round(smoothingBins), slew: 1 / (1 + smoothingBins * 0.5) };
}

export function signalsmithShift(
  x: Float32Array,
  sampleRate: number,
  ratio: number | Float32Array,
  opts: SignalsmithOptions = {},
): Float32Array {
  const L = x.length;
  if (typeof ratio !== 'number' && ratio.length !== L) throw new Error('ratio curve must match input length');
  const formantComp = opts.formantCompensation ?? true;
  const formantShift = opts.formantShift ?? 1;
  const formantBaseHz = opts.formantBaseHz ?? 0;
  const { block: B, interval: H, fftSize: N, window: win, peak: off, longStep, slew: smoothingSlew } = signalsmithLayout(sampleRate, opts);
  const tonalityHz = opts.tonalityLimit ?? 8000;
  const bands = N >> 1;
  const fft = getFFT(N);

  const binToFreq = (b: number) => (b + 0.5) / N;
  const freqToBand = (f: number) => f * N - 0.5;

  // Band state (complex values as re/im pairs).
  const inRe = new Float64Array(bands);
  const inIm = new Float64Array(bands);
  const prevRe = new Float64Array(bands);
  const prevIm = new Float64Array(bands);
  const outRe = new Float64Array(bands);
  const outIm = new Float64Array(bands);
  const inputEnergy = new Float64Array(bands);
  const band = () => new Float64Array(bands);
  const blk: SignalsmithBlock = {
    predRe: band(),
    predIm: band(),
    predEnergy: band(),
    twistRe: band(),
    twistIm: band(),
    norm: band(),
    downRe: band(),
    downIm: band(),
    downLongRe: band(),
    downLongIm: band(),
    upRe: band(),
    upIm: band(),
    upLongRe: band(),
    upLongIm: band(),
  };
  const energy = new Float64Array(bands);
  const smoothed = new Float64Array(bands);
  const mapBin = new Float64Array(bands);
  const mapGrad = new Float64Array(bands);
  const formantMetric = new Float64Array(bands + 2);
  const scale = new Float64Array(bands);
  const loudnessComp = opts.loudnessCompensation ?? true;
  const peaks: Peak[] = [];

  const re = new Float64Array(N);
  const im = new Float64Array(N);
  // Phase factor e^{-iπm/N} for signed time m relative to the window peak.
  const shiftCos = new Float64Array(B);
  const shiftSin = new Float64Array(B);
  for (let i = 0; i < B; i++) {
    const m = i - off;
    shiftCos[i] = Math.cos((Math.PI * m) / N);
    shiftSin[i] = Math.sin((Math.PI * m) / N);
  }
  const idx = (m: number) => (m < 0 ? m + N : m);

  // estimateFrequency(): base frequency in bands from the three highest local maxima of formantMetric.
  let freqEstimateWeighted = 0;
  let freqEstimateWeight = 0;
  const estimateFrequency = (): number => {
    let p0 = 0;
    let p1 = 0;
    let p2 = 0;
    for (let b = 1; b < bands - 1; ++b) {
      const e = formantMetric[b];
      if (e < formantMetric[b - 1] || e <= formantMetric[b + 1]) continue;
      if (e > formantMetric[p0]) {
        if (e > formantMetric[p1]) {
          p0 = p1;
          if (e > formantMetric[p2]) {
            p1 = p2;
            p2 = b;
          } else {
            p1 = b;
          }
        } else {
          p0 = b;
        }
      }
    }
    let peakEstimate = p2;
    if (formantMetric[p1] > formantMetric[p2] * 0.1) {
      let diff = Math.abs(peakEstimate - p1);
      if (diff > Math.trunc(peakEstimate / 8) && diff < Math.trunc((peakEstimate * 7) / 8)) peakEstimate %= diff;
      if (formantMetric[p0] > formantMetric[p2] * 0.01) {
        diff = Math.abs(peakEstimate - p0);
        if (diff > Math.trunc(peakEstimate / 8) && diff < Math.trunc((peakEstimate * 7) / 8)) peakEstimate %= diff;
      }
    }
    const weight = formantMetric[p2];
    freqEstimateWeighted += (peakEstimate * weight - freqEstimateWeighted) * 0.25;
    freqEstimateWeight += (weight - freqEstimateWeight) * 0.25;
    return freqEstimateWeighted / (freqEstimateWeight + 1e-30);
  };

  /** Modified (half-bin) spectrum of the block whose window peak sits at sample c. */
  const analyse = (c: number, dRe: Float64Array, dIm: Float64Array) => {
    re.fill(0);
    im.fill(0);
    for (let i = 0; i < B; i++) {
      const j = c - off + i;
      const v = j >= 0 && j < L ? x[j] * win[i] : 0;
      const k = idx(i - off);
      re[k] = v * shiftCos[i];
      im[k] = -v * shiftSin[i];
    }
    fft.forward(re, im);
    for (let b = 0; b < bands; b++) {
      dRe[b] = re[b];
      dIm[b] = im[b];
    }
  };

  const y = new Float64Array(L);
  const wsum = new Float64Array(L);

  // Fractional reads from band arrays (0 outside the range).
  const at = (a: Float64Array, i: number) => (i < 0 || i >= bands ? 0 : a[i]);
  let fr = 0;
  let fi = 0;
  const fracC = (aRe: Float64Array, aIm: Float64Array, pos: number) => {
    const lo = Math.floor(pos);
    const t = pos - lo;
    if (lo >= 0 && lo + 1 < bands) {
      fr = aRe[lo] + (aRe[lo + 1] - aRe[lo]) * t;
      fi = aIm[lo] + (aIm[lo + 1] - aIm[lo]) * t;
      return;
    }
    const r0 = at(aRe, lo);
    const i0 = at(aIm, lo);
    fr = r0 + (at(aRe, lo + 1) - r0) * t;
    fi = i0 + (at(aIm, lo + 1) - i0) * t;
  };

  const first = -Math.ceil(B / H);
  const last = Math.ceil((L + B) / H);
  analyse(first * H - H, prevRe, prevIm);
  // Expected phase advance of each band over one interval.
  const advance = Float64Array.from({ length: bands }, (_, b) => binToFreq(b) * 2 * Math.PI * H);
  const advanceCos = advance.map(Math.cos);
  const advanceSin = advance.map(Math.sin);
  for (let j = first; j <= last; j++) {
    const c = j * H;
    const cc = Math.max(0, Math.min(L - 1, c));
    const mult = typeof ratio === 'number' ? ratio : ratio[cc];
    const limit = tonalityHz > 0 ? tonalityHz / sampleRate / Math.sqrt(mult) : 1;
    const mapFreq = (f: number) => (f > limit ? f + (mult - 1) * limit : f * mult);
    const mapped = mult !== 1;
    analyse(c, inRe, inIm);

    // Advance the previous input by one interval's expected phase (the output: in signalsmithPredict).
    for (let b = 0; b < bands; b++) {
      const cr = advanceCos[b];
      const ci = advanceSin[b];
      const r = prevRe[b];
      const i = prevIm[b];
      prevRe[b] = r * cr - i * ci;
      prevIm[b] = r * ci + i * cr;
    }

    for (let b = 0; b < bands; b++) {
      const e = inRe[b] * inRe[b] + inIm[b] * inIm[b];
      inputEnergy[b] = e;
      energy[b] = e;
      smoothed[b] = e;
    }
    if (mapped) {
      let e = 0;
      for (let pass = 0; pass < 2; pass++) {
        for (let b = bands - 1; b >= 0; --b) {
          e += (smoothed[b] - e) * smoothingSlew;
          smoothed[b] = e;
        }
        for (let b = 0; b < bands; ++b) {
          e += (smoothed[b] - e) * smoothingSlew;
          smoothed[b] = e;
        }
      }
      // findPeaks
      peaks.length = 0;
      let start = 0;
      while (start < bands) {
        if (energy[start] > smoothed[start]) {
          let end = start;
          let bandSum = 0;
          let energySum = 0;
          while (end < bands && energy[end] > smoothed[end]) {
            bandSum += end * energy[end];
            energySum += energy[end];
            ++end;
          }
          const avgBand = bandSum / energySum;
          peaks.push({ input: avgBand, output: freqToBand(mapFreq(binToFreq(avgBand))) });
          start = end;
        }
        ++start;
      }
      // updateOutputMap
      if (peaks.length === 0) {
        for (let b = 0; b < bands; b++) {
          mapBin[b] = b;
          mapGrad[b] = 1;
        }
      } else {
        const bottom = peaks[0].input - peaks[0].output;
        for (let b = 0; b < Math.min(bands, Math.ceil(peaks[0].output)); ++b) {
          mapBin[b] = b + bottom;
          mapGrad[b] = 1;
        }
        for (let p = 1; p < peaks.length; ++p) {
          const prev = peaks[p - 1];
          const next = peaks[p];
          const rangeScale = 1 / (next.output - prev.output);
          const outOffset = prev.input - prev.output;
          const outScale = next.input - next.output - prev.input + prev.output;
          const gradScale = outScale * rangeScale;
          const startBin = Math.max(0, Math.ceil(prev.output));
          const endBin = Math.min(bands, Math.ceil(next.output));
          for (let b = startBin; b < endBin; ++b) {
            const r = (b - prev.output) * rangeScale;
            const h = r * r * (3 - 2 * r);
            mapBin[b] = b + outOffset + h * outScale;
            mapGrad[b] = 1 + 6 * r * (1 - r) * gradScale;
          }
        }
        const top = peaks[peaks.length - 1].input - peaks[peaks.length - 1].output;
        for (let b = Math.max(0, Math.trunc(peaks[peaks.length - 1].output)); b < bands; ++b) {
          mapBin[b] = b + top;
          mapGrad[b] = 1;
        }
      }
    } else {
      for (let b = 0; b < bands; b++) {
        mapBin[b] = b;
        mapGrad[b] = 1;
      }
    }

    if (formantShift !== 1 || (formantComp && mapped)) {
      for (let b = 0; b < bands; b++) formantMetric[b] = inputEnergy[b];
      formantMetric[bands] = formantMetric[bands + 1] = 0;
      let baseHz = formantBaseHz;
      if (!(baseHz > 0) && opts.f0Track) {
        const track = opts.f0Track;
        baseHz = track.f0[Math.max(0, Math.min(track.f0.length - 1, Math.round(cc / track.hop)))];
      }
      const freqEstimate = baseHz > 0 ? freqToBand(baseHz / sampleRate) : estimateFrequency();
      // std::max / std::min semantics: a NaN product (0 · ∞ on a silent block) keeps the metric.
      let decay = 1 - 1 / (freqEstimate * 0.5 + 1);
      let e = 0;
      for (let rep = 0; rep < 2; rep++) {
        for (let b = bands - 1; b >= 0; --b) {
          const d = e * decay;
          formantMetric[b] = e = formantMetric[b] < d ? d : formantMetric[b];
        }
        for (let b = 0; b < bands; ++b) {
          const d = e * decay;
          formantMetric[b] = e = formantMetric[b] < d ? d : formantMetric[b];
        }
      }
      decay = 1 / decay;
      for (let rep = 0; rep < 2; rep++) {
        for (let b = bands - 1; b >= 0; --b) {
          const d = e * decay;
          formantMetric[b] = e = d < formantMetric[b] ? d : formantMetric[b];
        }
        for (let b = 0; b < bands; ++b) {
          const d = e * decay;
          formantMetric[b] = e = d < formantMetric[b] ? d : formantMetric[b];
        }
      }
      const getFormant = (band: number) => {
        if (band < 0) return 0;
        band = Math.min(band, bands);
        const lo = Math.floor(band);
        const t = band - lo;
        return formantMetric[lo] + (formantMetric[lo + 1] - formantMetric[lo]) * t;
      };
      // invMapFormant: the identity for formant factor 1.
      const invFormant = 1 / formantShift;
      const invMapFormant = (f: number) =>
        formantShift === 1 ? f : f * invFormant > limit ? f + (1 - formantShift) * limit : f * invFormant;
      const loudness = loudnessComp && formantComp ? mult : 1;
      for (let b = 0; b < bands; b++) {
        const outputF = invMapFormant(formantComp ? mapFreq(binToFreq(b)) : binToFreq(b));
        scale[b] = (loudness * getFormant(freqToBand(outputF))) / (formantMetric[b] + 1e-30);
      }
      for (let b = 0; b < bands; b++) inputEnergy[b] *= scale[b];
    }

    // The prediction's inputs: the input read at each band's mapped bin and its twists.
    for (let b = 0; b < bands; b++) {
      const pos = mapBin[b];
      const lo = Math.floor(pos);
      const t = pos - lo;
      const prevE = blk.predEnergy[b];
      const e0 = at(inputEnergy, lo);
      const predE = (e0 + (at(inputEnergy, lo + 1) - e0) * t) * Math.max(0, mapGrad[b]);
      blk.predEnergy[b] = predE;
      blk.norm[b] = Math.max(prevE, predE) + NOISE_FLOOR;
      fracC(inRe, inIm, pos);
      const ar = fr;
      const ai = fi;
      blk.predRe[b] = ar;
      blk.predIm[b] = ai;
      // freqTwist = input · conj(prevInput)
      fracC(prevRe, prevIm, pos);
      blk.twistRe[b] = ar * fr + ai * fi;
      blk.twistIm[b] = ai * fr - ar * fi;
      fracC(inRe, inIm, pos - 1);
      blk.downRe[b] = ar * fr + ai * fi;
      blk.downIm[b] = ai * fr - ar * fi;
      fracC(inRe, inIm, pos - longStep);
      blk.downLongRe[b] = ar * fr + ai * fi;
      blk.downLongIm[b] = ai * fr - ar * fi;
    }
    for (let b = 0; b + 1 < bands; b++) {
      fracC(inRe, inIm, mapBin[b + 1] - 1);
      blk.upRe[b] = blk.predRe[b + 1] * fr + blk.predIm[b + 1] * fi;
      blk.upIm[b] = blk.predIm[b + 1] * fr - blk.predRe[b + 1] * fi;
    }
    for (let b = 0; b + longStep < bands; b++) {
      const u = b + longStep;
      fracC(inRe, inIm, mapBin[u] - longStep);
      blk.upLongRe[b] = blk.predRe[u] * fr + blk.predIm[u] * fi;
      blk.upLongIm[b] = blk.predIm[u] * fr - blk.predRe[u] * fi;
    }
    signalsmithPredict(outRe, outIm, advanceCos, advanceSin, blk, longStep);
    prevRe.set(inRe);
    prevIm.set(inIm);

    // Synthesis: full Hermitian half-bin spectrum → time, undo the half-bin shift, window, overlap-add.
    re.fill(0);
    im.fill(0);
    for (let b = 0; b < bands; b++) {
      re[b] = outRe[b];
      im[b] = outIm[b];
      re[N - 1 - b] = outRe[b];
      im[N - 1 - b] = -outIm[b];
    }
    fft.inverse(re, im);
    for (let i = 0; i < B; i++) {
      const n = c - off + i;
      if (n < 0 || n >= L) continue;
      const k = idx(i - off);
      const v = re[k] * shiftCos[i] - im[k] * shiftSin[i];
      y[n] += v * win[i];
      wsum[n] += win[i] * win[i];
    }
  }
  const out = new Float32Array(L);
  for (let n = 0; n < L; n++) out[n] = y[n] / (wsum[n] + 1e-30);
  return out;
}
