/**
 * sifigan.ts — pitch shifting with SiFi-GAN, run by the caller's ONNX runtime
 * (neural.ts).
 *
 * SiFi-GAN is a HiFi-GAN split into a source network, driven by a sine at the
 * wanted f0 and by convolutions whose reach follows its period, and a filter
 * network. It reads WORLD's envelope and aperiodicity, so the shift is that
 * of world/shift.ts with the network in place of WORLD's synthesis.
 *
 *   R. Yoneyama, Y.-C. Wu, T. Toda, "Source-Filter HiFi-GAN: Fast and pitch
 *   controllable high-fidelity neural vocoder," Proc. IEEE ICASSP 2023
 *   (arXiv:2210.15533); https://github.com/chomeyama/SiFiGAN (MIT)
 *
 * Features follow the repository's anasyn.py at 24 kHz with 5 ms frames:
 * Harvest f0, 40 mel-cepstrum coefficients of CheapTrick's envelope
 * (α = 0.466) and D4C's aperiodicity in 3 bands.
 *
 * The model is not bundled; scripts/export-sifigan.py converts a checkpoint.
 * Its interface: "features" [1, frames, 43] (not normalised: the export
 * includes the checkpoint's statistics), "f0" [1, frames] in Hz without gaps
 * and "sine" [1, frames · 120] → "waveform" [1, frames · 120].
 */

import { modelOutput, type ModelRunner } from './neural.ts';
import { resampleRate } from './resample.ts';
import { continuousF0, renderPieces } from './vocode.ts';
import { cheapTrick } from './world/cheaptrick.ts';
import { interp1, inverseRealUnnormalized, halfSpectrum, Randn } from './world/common.ts';
import { d4c } from './world/d4c.ts';
import { harvestRaw } from './world/harvest.ts';
import { f0TrackToWorld, warpEnvelope } from './world/shift.ts';
import type { F0Track } from './yin.ts';

const FS = 24000;
const HOP = 120;
const FRAME_MS = 5;
const FFT_SIZE = 1024;
const ORDER = 39;
const ALPHA = 0.466;
const BANDS = 3;
const BAND_HZ = 3000;
const WIDTH = ORDER + 1 + BANDS;
const SINE_AMP = 0.1;
const NOISE_AMP = 0.003;

export interface SifiGanOptions {
  /** f0 of the input. Default: Harvest over `harvest`. */
  f0Track?: F0Track;
  /** Harvest's search range, Hz. Default 60–1000, the released model's training range. */
  harvest?: { fmin?: number; fmax?: number };
  /** Formant shift as a frequency ratio (1.2 ≈ formants up 3 st). 0.5 to 2, default 1. */
  formantShift?: number;
  /**
   * Longest piece given to the model at once, in 5 ms frames. Longer signals
   * are cut where they are unvoiced and quiet, and the pieces cross-faded.
   * Default 2400 (12 s), at least 400.
   */
  maxFrames?: number;
}

/**
 * Mel-cepstrum c₀..c_order of a power envelope (bins 0..size/2), as SPTK's
 * `freqt` of its cepstrum (pysptk.sp2mc).
 */
export function envelopeToMelCepstrum(power: ArrayLike<number>, order: number, alpha: number): Float64Array {
  const half = power.length - 1;
  const size = 2 * half;
  const spec = halfSpectrum(size);
  for (let k = 0; k <= half; k++) {
    spec.re[k] = Math.log(power[k]);
    spec.im[k] = 0;
  }
  const c = inverseRealUnnormalized(spec, size);
  const beta = 1 - alpha * alpha;
  let g = new Float64Array(order + 1);
  let d = new Float64Array(order + 1);
  // Coefficients past the middle repeat the first half and add nothing at this α.
  for (let i = half; i >= 0; i--) {
    [d, g] = [g, d];
    g[0] = (i === 0 ? c[0] / 2 : c[i]) / size + alpha * d[0];
    if (order >= 1) g[1] = beta * d[0] + alpha * d[1];
    for (let j = 2; j <= order; j++) g[j] = d[j - 1] + alpha * (d[j] - g[j - 1]);
  }
  return g;
}

/** The model's per-frame features, frames × 43. */
export function sifiGanFeatures(x: Float32Array, f0: Float64Array, formantShift = 1): { features: Float32Array; level: Float64Array } {
  const n = f0.length;
  const at = Float64Array.from({ length: n }, (_, i) => (i * FRAME_MS) / 1000);
  const envelopes = cheapTrick(x, FS, at, f0, { fftSize: FFT_SIZE });
  const aperiodicity = d4c(x, FS, at, f0, FFT_SIZE);
  const axis = Float64Array.from({ length: FFT_SIZE / 2 + 1 }, (_, k) => (k * FS) / FFT_SIZE);
  const bandHz = Float64Array.from({ length: BANDS }, (_, b) => (b + 1) * BAND_HZ);
  const coded = new Float64Array(BANDS);
  const features = new Float32Array(n * WIDTH);
  const level = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const envelope = formantShift === 1 ? envelopes[i] : warpEnvelope(envelopes[i], formantShift);
    const cepstrum = envelopeToMelCepstrum(envelope, ORDER, ALPHA);
    features.set(cepstrum, i * WIDTH);
    level[i] = cepstrum[0];
    interp1(axis, aperiodicity[i].map((a) => 20 * Math.log10(a)), axis.length, bandHz, BANDS, coded);
    features.set(coded, i * WIDTH + ORDER + 1);
  }
  return { features, level };
}

/** The source network's input: a sine at f0 (held over each frame) in faint noise. */
function excitation(f0: Float32Array): Float32Array {
  const out = new Float32Array(f0.length * HOP);
  const noise = new Randn();
  let phase = 0;
  for (let s = 0; s < out.length; s++) {
    const f = f0[Math.floor(s / HOP)];
    phase = (phase + f / FS) % 1;
    out[s] = f > 0 ? SINE_AMP * Math.sin(2 * Math.PI * phase) + NOISE_AMP * noise.next() : (NOISE_AMP / 3) * noise.next();
  }
  return out;
}

/**
 * Shift the pitch by `ratio` (a constant or one value per input sample).
 * Output length = input length. The model works at 24 kHz: nothing above
 * 12 kHz comes back.
 */
export async function sifiGanShift(
  x: Float32Array,
  sampleRate: number,
  ratio: number | Float32Array,
  run: ModelRunner,
  opts: SifiGanOptions = {},
): Promise<Float32Array> {
  const L = x.length;
  if (typeof ratio !== 'number' && ratio.length !== L) throw new Error('ratio curve must match input length');
  const formantShift = opts.formantShift ?? 1;
  if (!(formantShift >= 0.5 && formantShift <= 2)) throw new RangeError('formantShift must be between 0.5 and 2');
  const maxFrames = opts.maxFrames ?? 2400;
  if (!(maxFrames >= 400)) throw new RangeError('maxFrames must be at least 400');
  if (L === 0) return new Float32Array(0);

  const signal = resampleRate(x, sampleRate, FS);
  // One frame more than the signal fills, so that it can be resampled back to L samples.
  const frames = Math.floor(signal.length / HOP) + 1;
  const padded = new Float32Array(frames * HOP);
  padded.set(signal);
  const f0 = opts.f0Track
    ? f0TrackToWorld(opts.f0Track, L, sampleRate, FRAME_MS)
    : harvestRaw(padded, FS, { fmin: opts.harvest?.fmin ?? 60, fmax: opts.harvest?.fmax ?? 1000, framePeriod: FRAME_MS }).f0;
  const source = new Float64Array(frames);
  source.set(f0.subarray(0, frames));
  const voiced = Uint8Array.from(source, (f) => (f > 0 ? 1 : 0));
  const { features, level } = sifiGanFeatures(padded, source, formantShift);

  const track: F0Track = { f0: Float32Array.from(source), voiced, aperiodicity: new Float32Array(frames), hop: HOP, sampleRate: FS };
  const target = Float32Array.from(continuousF0(track, frames, HOP / FS), (v, i) => {
    const r = typeof ratio === 'number' ? ratio : ratio[Math.min(L - 1, Math.round((i * HOP * sampleRate) / FS))];
    return v * r;
  });
  const sine = excitation(target);

  const y = await renderPieces({
    frames,
    hop: HOP,
    maxFrames,
    // The slowest pitch-dependent layer looks 48000/f0 samples at 1200 Hz away: 0.67 s at 60 Hz.
    context: 160,
    fade: 4,
    level,
    voiced,
    render: async (from, to) => {
      const n = to - from;
      const out = await run({
        features: { data: features.slice(from * WIDTH, to * WIDTH), dims: [1, n, WIDTH] },
        f0: { data: target.slice(from, to), dims: [1, n] },
        sine: { data: sine.slice(from * HOP, to * HOP), dims: [1, n * HOP] },
      });
      return modelOutput(out, 'waveform', [1, n * HOP]).data;
    },
  });
  const back = resampleRate(y, FS, sampleRate);
  const result = new Float32Array(L);
  result.set(back.subarray(0, L));
  return result;
}
