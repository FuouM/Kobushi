/**
 * f0.ts — one entry point for every f0 tracker in the library.
 *
 *   'yin'     YIN + median smoothing (de Cheveigné & Kawahara 2002).
 *   'swiftf0' SwiftF0 neural tracker (Nieradzik 2025, MIT), built-in ONNX interpreter.
 *   'ac'      autocorrelation + Viterbi path (Boersma 1993, as in Praat).
 *   'shs'     subharmonic summation + Viterbi path (Hermes 1988); the default.
 *   'contrast' warped harmonic contrast: SHS's candidates re-scored on
 *             chirp-warped frames (new here, contrast.ts).
 *   'harvest' Harvest (Morise 2017), from the WORLD port.
 *
 * All return an F0Track (frame i centred on sample i·hop; f0 kept in
 * unvoiced frames, `voiced` marks the voicing decision).
 */

import { yin, smoothF0, type F0Track } from './yin.ts';
import { swiftF0 } from './swiftf0.ts';
import { acPitch } from './ac-pitch.ts';
import { shsPitch } from './shs.ts';
import { contrastPitch } from './contrast.ts';
import { harvest } from './world/harvest.ts';

export type F0Method = 'yin' | 'swiftf0' | 'ac' | 'shs' | 'contrast' | 'harvest';

export const F0_METHODS: readonly F0Method[] = ['yin', 'swiftf0', 'ac', 'shs', 'contrast', 'harvest'];

/**
 * Tracker used when none is named, by `trackF0` and by every shifter that
 * needs f0 (WORLD excepted: it uses Harvest). SHS: on vocadito's sung tracks
 * 98.0 % raw pitch accuracy and 5.9 % voicing error against YIN's 94.2 % and
 * 8.0 %, at about the same speed (bench/f0.ts).
 */
export const DEFAULT_F0: F0Method = 'shs';

export interface F0Options {
  /** Lowest f0 searched, Hz. Default: each tracker's own (YIN 60, SwiftF0 46.875, ac 75, shs and contrast 50, harvest 71). */
  fmin?: number;
  /** Highest f0 searched, Hz. Default: each tracker's own (YIN 800, SwiftF0 2093.75, ac 600, shs and contrast 1000, harvest 800). */
  fmax?: number;
}

/** Run the chosen f0 tracker over a whole signal. */
export function trackF0(x: Float32Array, sampleRate: number, method: F0Method = DEFAULT_F0, opts: F0Options = {}): F0Track {
  switch (method) {
    case 'yin':
      return smoothF0(yin(x, sampleRate, opts));
    case 'swiftf0':
      return swiftF0(x, sampleRate, opts);
    case 'ac':
      return acPitch(x, sampleRate, opts);
    case 'shs':
      return shsPitch(x, sampleRate, opts);
    case 'contrast':
      return contrastPitch(x, sampleRate, opts);
    case 'harvest':
      return harvest(x, sampleRate, opts);
    default: {
      const never: never = method;
      throw new Error(`unknown f0 method ${String(never)}`);
    }
  }
}
