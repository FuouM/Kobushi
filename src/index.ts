/**
 * index.ts — uniform entry point for the classic voice pitch shifters.
 *
 *   pitchShift(input, sampleRate, semitones, { method })
 *
 * Methods:
 *   'psola'      TD-PSOLA (Moulines & Charpentier 1990) — keeps formants.
 *   'wsola'      WSOLA stretch + resample (Verhelst & Roelands 1993) — formants move.
 *   'pv'         Phase vocoder w/ identity phase locking (Laroche & Dolson 1999) + resample — formants move.
 *   'pv-formant' Same, plus spectral-envelope correction (harmonic-peak envelope by default; true envelope optional, Röbel & Rodet 2005) — keeps formants.
 *   'lpc'        LPC source–filter: shift the LPC residual (PSOLA), re-filter (Makhoul 1975) — keeps formants.
 *
 * Input/output: mono Float32Array; output has the same length as the input.
 * `semitones` may be a per-sample Float32Array (pitch curve) for 'psola' and
 * 'lpc'; the other methods take a constant shift.
 */

import { psolaShift, type PsolaOptions } from './psola.ts';
import { wsolaShift, type WsolaOptions } from './wsola.ts';
import { pvShift, type PhaseVocoderOptions } from './phaseVocoder.ts';
import { lpcShift, type LpcOptions } from './lpc.ts';

export { FFT, getFFT, rfft, irfftHalf, hann, nextPowerOfTwo, princArg } from './fft.ts';
export { yin, smoothF0, f0PerSample, medianVoicedF0 } from './yin.ts';
export type { F0Track, YinOptions } from './yin.ts';
export { psolaShift, findPitchMarks } from './psola.ts';
export type { PsolaOptions, PitchMarks } from './psola.ts';
export { wsolaShift, wsolaStretch } from './wsola.ts';
export type { WsolaOptions } from './wsola.ts';
export { pvShift, pvStretch, cepstralEnvelope } from './phaseVocoder.ts';
export type { PhaseVocoderOptions } from './phaseVocoder.ts';
export { lpcShift, levinson, lpcFrame, autocorrelation, reflectionToDirect } from './lpc.ts';
export type { LpcOptions, LevinsonResult } from './lpc.ts';
export { resampleByStep, resampleRate, linearResampleByStep } from './resample.ts';
export type { SincOptions } from './resample.ts';
export { decodeWav, encodeWav, toMono } from './wav.ts';
export type { WavData, WavEncoding } from './wav.ts';
export { synthVoice, DEFAULT_FORMANTS } from './synth.ts';
export type { SynthVoiceOptions, SynthVoiceResult, Formant } from './synth.ts';

export type PitchShiftMethod = 'psola' | 'wsola' | 'pv' | 'pv-formant' | 'lpc';

export const PITCH_SHIFT_METHODS: readonly PitchShiftMethod[] = ['psola', 'wsola', 'pv', 'pv-formant', 'lpc'];

export interface PitchShiftOptions {
  /** Default 'psola'. */
  method?: PitchShiftMethod;
  psola?: PsolaOptions;
  wsola?: WsolaOptions;
  pv?: PhaseVocoderOptions;
  lpc?: LpcOptions;
}

/** 2^(st/12). */
export function semitonesToRatio(semitones: number): number {
  return Math.pow(2, semitones / 12);
}

/** Shift the pitch of `input` by `semitones`. Output length = input length. */
export function pitchShift(
  input: Float32Array,
  sampleRate: number,
  semitones: number | Float32Array,
  opts: PitchShiftOptions = {},
): Float32Array {
  const method = opts.method ?? 'psola';
  let ratio: number | Float32Array;
  if (typeof semitones === 'number') {
    ratio = semitonesToRatio(semitones);
  } else {
    if (semitones.length !== input.length) throw new Error('per-sample semitones must match input length');
    const r = new Float32Array(semitones.length);
    for (let i = 0; i < r.length; i++) r[i] = semitonesToRatio(semitones[i]);
    ratio = r;
  }
  const constant = (): number => {
    if (typeof ratio !== 'number') throw new Error(`method '${method}' needs a constant semitone shift`);
    return ratio;
  };
  switch (method) {
    case 'psola':
      return psolaShift(input, sampleRate, ratio, opts.psola);
    case 'wsola':
      return wsolaShift(input, sampleRate, constant(), opts.wsola);
    case 'pv':
      return pvShift(input, sampleRate, constant(), { ...opts.pv, preserveFormants: false });
    case 'pv-formant':
      return pvShift(input, sampleRate, constant(), { ...opts.pv, preserveFormants: true });
    case 'lpc':
      return lpcShift(input, sampleRate, ratio, opts.lpc);
    default: {
      const never: never = method;
      throw new Error(`unknown method ${String(never)}`);
    }
  }
}
