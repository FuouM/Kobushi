/**
 * hspe.ts — HSPE neural pitch tracker, run by the caller's ONNX runtime
 * (neural.ts). The models are not bundled: their authors publish them as ONNX,
 * for research and non-commercial evaluation only. HSPE has 1.1 M parameters
 * (6.6 MB); HSPE-Fast has 0.12 M (1 MB) and looks only 40 ms ahead.
 *
 * P. Aznar, "HSPE: Fast, Noise-Robust Harmonic–Spectral Pitch Estimation,"
 * 2026; https://github.com/IAHispano/HSPE (code MIT).
 *
 * Processing follows the package (2.0.1). The spectra and the pitch decoding
 * are inside the model, which takes 16 kHz audio and gives a pitch and a
 * confidence every 10 ms. Long signals run in cross-faded windows of 2–2.5 s,
 * about the length the models were trained on: over a longer input, a loud
 * part lowers the confidence in a quiet one.
 */

import { modelOutput, type ModelRunner } from './neural.ts';
import { resampleRate } from './resample.ts';
import type { F0Track } from './yin.ts';

const RATE = 16000;
const HOP = 160;
const FMIN = 32.7;
const FMAX = 2134;
/** Frames in which neighbouring windows overlap. */
const FADE = 25;
/** Window estimates closer than this (natural log, about 2 semitones) are averaged. */
const AGREE = 0.12;
/** A frame whose samples all stay below this is silent. */
const SILENCE = 1e-5;

/** Frames per window, and the frames of context it is given on each side. */
const WINDOWS = {
  offline: { frames: 250, left: 60, right: 60 },
  fast: { frames: 200, left: 151, right: 4 },
} as const;

export interface HspeOptions {
  /** The model that `run` holds: HSPE ('offline', the default) or HSPE-Fast ('fast'). */
  model?: keyof typeof WINDOWS;
  /** Lowest pitch reported, Hz: frames that sound lower are unvoiced. Default 32.7. */
  fmin?: number;
  /** Highest pitch reported, Hz: frames that sound higher are unvoiced. Default 2134. */
  fmax?: number;
  /** A frame is voiced when its confidence reaches this. Default 0.5. */
  threshold?: number;
}

export interface HspeTrack extends F0Track {
  /** The model's confidence per frame that there is a pitch and `f0` is it (0–1). */
  confidence: Float32Array;
}

/**
 * HSPE over a whole signal. Frame i is centred on input sample i·hop,
 * hop = sampleRate / 100. The model has the inputs "audio" [1, samples],
 * "fmin" and "fmax" (scalars) and the outputs "pitch" (Hz) and "confidence",
 * both [1, ⌊samples / 160⌋].
 */
export async function hspe(x: Float32Array, sampleRate: number, run: ModelRunner, opts: HspeOptions = {}): Promise<HspeTrack> {
  const fmin = Math.max(FMIN, opts.fmin ?? FMIN);
  const fmax = Math.min(FMAX, opts.fmax ?? FMAX);
  if (!(fmin < fmax)) throw new RangeError(`hspe: need fmin < fmax within ${FMIN}–${FMAX} Hz`);
  const window = WINDOWS[opts.model ?? 'offline'];
  let signal = resampleRate(x, sampleRate, RATE);
  const n = Math.max(1, Math.floor(signal.length / HOP));
  // The model compares neighbouring frames, so it needs two.
  if (signal.length < 2 * HOP) {
    const padded = new Float32Array(2 * HOP);
    padded.set(signal);
    signal = padded;
  }

  const pitch = new Float64Array(n);
  const confidence = new Float64Array(n);
  const weight = new Float64Array(n);
  for (let start = 0, end = 0; end < n; start = end - FADE) {
    end = Math.min(n, start + window.frames);
    const first = Math.max(0, start - window.left);
    const audio = signal.slice(first * HOP, end < n ? (end + window.right) * HOP : undefined);
    const outputs = await run({
      audio: { data: audio, dims: [1, audio.length] },
      fmin: { data: Float32Array.of(fmin), dims: [] },
      fmax: { data: Float32Array.of(fmax), dims: [] },
    });
    const dims = [1, Math.floor(audio.length / HOP)];
    const hz = modelOutput(outputs, 'pitch', dims).data;
    const conf = modelOutput(outputs, 'confidence', dims).data;
    for (let i = start; i < end; i++) {
      const fadeIn = start > 0 ? (i - start + 0.5) / FADE : 1;
      const fadeOut = end < n ? (end - i - 0.5) / FADE : 1;
      const w = Math.min(1, fadeIn, fadeOut);
      const before = weight[i];
      const f = hz[i - first];
      const c = conf[i - first];
      const total = before + w;
      if (before === 0) pitch[i] = f;
      else if (Math.abs(Math.log(f / pitch[i])) < AGREE) pitch[i] *= Math.pow(f / pitch[i], w / total);
      else if (w >= before) pitch[i] = f;
      confidence[i] = (before * confidence[i] + w * c) / total;
      weight[i] = total;
    }
  }

  const voiced = new Uint8Array(n);
  const threshold = opts.threshold ?? 0.5;
  for (let i = 0; i < n; i++) {
    const samples = signal.subarray(i * HOP, (i + 1) * HOP);
    if (samples.every((v) => Math.abs(v) < SILENCE)) confidence[i] = 0;
    voiced[i] = confidence[i] >= threshold ? 1 : 0;
  }
  return {
    f0: Float32Array.from(pitch),
    voiced,
    aperiodicity: Float32Array.from(confidence, (c) => 1 - c),
    confidence: Float32Array.from(confidence),
    hop: (HOP * sampleRate) / RATE,
    sampleRate,
  };
}
