/**
 * swiftf0.ts — SwiftF0 neural pitch tracker, run with the built-in ONNX
 * interpreter (no ONNX Runtime package).
 *
 * Model: SwiftF0 0.3.0 by Lars Nieradzik (MIT), https://github.com/lars76/swift-f0;
 * L. Nieradzik, "SwiftF0: Fast and Accurate Monophonic Pitch Detection",
 * arXiv:2508.18440 (2025). 14 386 parameters reading a log-frequency
 * spectrogram of 16 kHz audio; one pitch and one confidence per 256-sample
 * (16 ms) frame, 46.875–2093.75 Hz.
 *
 * Processing follows the reference package (swift_f0/core.py, `detect`):
 * resample to 16 kHz, run windows of 1875 frames with 11 frames of left
 * context and 10 of look-ahead, and zero the confidence of frames whose audio
 * peaks below 1e-3 (digital silence makes the model guess). A frame is voiced
 * when its confidence is ≥ 0.5.
 */

import { OnnxModel, tensor } from './onnx-runtime.ts';
import { resampleRate } from './resample.ts';
import { SWIFTF0_ONNX_BASE64 } from './swiftf0-model.ts';
import type { F0Track } from './yin.ts';

const SR = 16000;
const HOP = 256;
export const SWIFTF0_FMIN = 46.875;
export const SWIFTF0_FMAX = 2093.75;
const LOOKAHEAD_FRAMES = 10;
const LEFT_FRAMES = 11;
const WINDOW_FRAMES = 1875;
const SILENCE_PEAK = 1e-3;

export interface SwiftF0Options {
  /** Lowest pitch searched, Hz (≥ 46.875). */
  fmin?: number;
  /** Highest pitch searched, Hz (≤ 2093.75). */
  fmax?: number;
  /** Confidence at or above which a frame is voiced. Default 0.5. */
  threshold?: number;
}

export interface SwiftF0Track extends F0Track {
  /** Model confidence per frame (0–1). */
  confidence: Float32Array;
}

let model: OnnxModel | null = null;

function getModel(): OnnxModel {
  if (!model) {
    const bin = atob(SWIFTF0_ONNX_BASE64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    model = new OnnxModel(bytes);
  }
  return model;
}

/** SwiftF0 over a whole signal. Frame i is centred on input sample i·hop, hop = 256·sampleRate/16000. */
export function swiftF0(x: Float32Array, sampleRate: number, opts: SwiftF0Options = {}): SwiftF0Track {
  const fmin = Math.max(SWIFTF0_FMIN, opts.fmin ?? SWIFTF0_FMIN);
  const fmax = Math.min(SWIFTF0_FMAX, opts.fmax ?? SWIFTF0_FMAX);
  if (!(fmin < fmax)) throw new Error(`swiftF0: need fmin < fmax within ${SWIFTF0_FMIN}–${SWIFTF0_FMAX} Hz`);
  const threshold = opts.threshold ?? 0.5;
  const signal = sampleRate === SR ? x : resampleRate(x, sampleRate, SR);
  const n = Math.max(1, Math.floor(signal.length / HOP));
  const f0 = new Float32Array(n);
  const confidence = new Float32Array(n);
  const m = getModel();
  const fminT = tensor('f32', [], [fmin]);
  const fmaxT = tensor('f32', [], [fmax]);
  for (let start = 0; start < n; start += WINDOW_FRAMES) {
    const end = Math.min(start + WINDOW_FRAMES, n);
    const left = Math.max(0, start - LEFT_FRAMES);
    const window = signal.subarray(left * HOP, end < n ? (end + LOOKAHEAD_FRAMES) * HOP : signal.length);
    const out = m.run({ audio: tensor('f32', [1, window.length], window), fmin: fminT, fmax: fmaxT });
    const pitch = out.pitch.data;
    const conf = out.confidence.data;
    for (let i = start; i < end; i++) {
      const j = i - left;
      f0[i] = pitch[j];
      let peak = 0;
      const a = j * HOP;
      for (let s = a; s < Math.min(a + HOP, window.length); s++) peak = Math.max(peak, Math.abs(window[s]));
      confidence[i] = peak < SILENCE_PEAK ? 0 : conf[j];
    }
  }
  const voiced = new Uint8Array(n);
  const aperiodicity = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    voiced[i] = confidence[i] >= threshold ? 1 : 0;
    aperiodicity[i] = 1 - confidence[i];
  }
  return { f0, voiced, aperiodicity, confidence, hop: (HOP * sampleRate) / SR, sampleRate };
}
