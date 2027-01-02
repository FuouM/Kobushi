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
 *   'pghi'       'pv-formant' with phases from Phase Gradient Heap Integration (Průša & Holighaus 2017) — keeps formants.
 *   'signalsmith' Signalsmith Stretch (MIT) port with formant compensation — keeps formants.
 *   'hnm'        Harmonic + noise model (Stylianou 2001; McAulay & Quatieri 1986 synthesis) — keeps formants.
 *   'world'      WORLD vocoder (Morise et al. 2016, BSD-3 port): Harvest/CheapTrick/D4C analysis, f0 × ratio, resynthesis — keeps formants.
 *   'whisp'      WHiSP (this library): chirp-warped harmonic model, each harmonic keeps its own phase — keeps formants.
 *
 * Input/output: mono Float32Array; output has the same length as the input.
 * `semitones` may be a constant or a per-sample Float32Array (pitch curve),
 * for every method. `f0` picks the f0 tracker (src/f0.ts) for the methods
 * that need one, or supplies a precomputed track.
 *
 * Every method has its own option group (`psola`, `wsola`, `pv`, …), named
 * variants (`preset`) and, where the formants are kept, `formantShift`;
 * src/variants.ts lists them all with their ranges and defaults.
 */

import { psolaShift, type PsolaOptions } from './psola.ts';
import { wsolaShift, type WsolaOptions } from './wsola.ts';
import { pvShift, type PhaseVocoderOptions } from './phaseVocoder.ts';
import { lpcShift, type LpcOptions } from './lpc.ts';
import { signalsmithShift, type SignalsmithOptions } from './signalsmith.ts';
import { worldShift, type WorldOptions } from './world/shift.ts';
import { hnmShift, type HnmOptions } from './hnm.ts';
import { whispShift, type WhispOptions } from './whisp.ts';
import { trackF0, DEFAULT_F0, type F0Method, type F0Options } from './f0.ts';
import type { F0Track } from './yin.ts';
import { FORMANT_SHIFT_METHODS, OPTION_GROUP, mergePreset, validateMethodOptions, type PitchShiftMethod } from './variants.ts';

export { FFT, getFFT, rfft, irfftHalf, hann, nextPowerOfTwo, princArg } from './fft.ts';
export { setAcceleration, getAcceleration } from './wasm/runtime.ts';
export type { AccelerationMode } from './wasm/runtime.ts';
export { yin, smoothF0, f0PerSample, medianVoicedF0 } from './yin.ts';
export type { F0Track, YinOptions } from './yin.ts';
export { trackF0, F0_METHODS, DEFAULT_F0 } from './f0.ts';
export type { F0Method, F0Options } from './f0.ts';
export { swiftF0 } from './swiftf0.ts';
export { fcpe, FCPE_MEL } from './fcpe.ts';
export type { FcpeOptions, FcpeTrack } from './fcpe.ts';
export { astraF0, ASTRAF0_MEL } from './astraf0.ts';
export type { AstraF0Options } from './astraf0.ts';
export { astraF0Light } from './astraf0-light.ts';
export type { AstraF0LightOptions } from './astraf0-light.ts';
export { hspe } from './hspe.ts';
export type { HspeOptions, HspeTrack } from './hspe.ts';
export type { PitchBinTrack } from './pitch-bins.ts';
export { nsfHifiganShift, NSF_HIFIGAN_MEL } from './nsf-hifigan.ts';
export type { NsfHifiganOptions } from './nsf-hifigan.ts';
export { sifiGanShift } from './sifigan.ts';
export type { SifiGanOptions } from './sifigan.ts';
export { repairShift, roundTrip, shiftTrack } from './repair.ts';
export type { RepairModels, RepairOptions, RoundTripOptions } from './repair.ts';
export { ortRunner } from './neural.ts';
export type { ModelRunner, ModelTensor, OrtModule, OrtSession } from './neural.ts';
export { logMel, melFilterbank } from './mel.ts';
export type { MelConfig, MelFilter, LogMel } from './mel.ts';
export { acPitch } from './ac-pitch.ts';
export type { AcPitchOptions } from './ac-pitch.ts';
export { shsPitch } from './shs.ts';
export type { ShsOptions } from './shs.ts';
export { harvest } from './world/harvest.ts';
export type { HarvestOptions } from './world/harvest.ts';
export { psolaShift, findPitchMarks } from './psola.ts';
export type { PsolaOptions, PitchMarks } from './psola.ts';
export { wsolaShift, wsolaStretch } from './wsola.ts';
export type { WsolaOptions } from './wsola.ts';
export { pvShift, pvStretch, cepstralEnvelope } from './phaseVocoder.ts';
export type { PhaseVocoderOptions } from './phaseVocoder.ts';
export { signalsmithShift } from './signalsmith.ts';
export type { SignalsmithOptions } from './signalsmith.ts';
export { PghiIntegrator } from './pghi.ts';
export { hnmShift } from './hnm.ts';
export type { HnmOptions } from './hnm.ts';
export { whispShift, whispDecompose } from './whisp.ts';
export type { WhispOptions } from './whisp.ts';
export { worldShift, f0TrackToWorld } from './world/shift.ts';
export type { WorldOptions } from './world/shift.ts';
export { cheapTrick } from './world/cheaptrick.ts';
export { d4c } from './world/d4c.ts';
export { worldSynthesis } from './world/synthesis.ts';
export { lpcShift, levinson, lpcFrame, autocorrelation, reflectionToDirect } from './lpc.ts';
export type { LpcOptions, LevinsonResult } from './lpc.ts';
export { resampleByStep, resampleAt, resampleRate, linearResampleByStep, timeMap, invertTimeMap } from './resample.ts';
export type { SincOptions } from './resample.ts';
export { decodeWav, encodeWav, toMono } from './wav.ts';
export { makeWindow, taper, WINDOW_SHAPES } from './windows.ts';
export type { WindowShape } from './windows.ts';
export {
  METHOD_OPTIONS,
  METHOD_PRESETS,
  OPTION_GROUP,
  FORMANT_SHIFT_METHODS,
  getPreset,
  mergePreset,
  validateMethodOptions,
} from './variants.ts';
export type {
  PitchShiftMethod,
  OptionGroup,
  OptionSpec,
  NumberOptionSpec,
  ChoiceOptionSpec,
  BooleanOptionSpec,
  Preset,
  MethodOptionGroups,
} from './variants.ts';
export type { PitchMarkOptions } from './psola.ts';
export type { CheapTrickOptions } from './world/cheaptrick.ts';
export type { D4COptions } from './world/d4c.ts';
export type { WavData, WavEncoding } from './wav.ts';
export { synthVoice, DEFAULT_FORMANTS } from './synth.ts';
export type { SynthVoiceOptions, SynthVoiceResult, Formant } from './synth.ts';

export const PITCH_SHIFT_METHODS: readonly PitchShiftMethod[] = [
  'psola',
  'wsola',
  'pv',
  'pv-formant',
  'lpc',
  'pghi',
  'signalsmith',
  'hnm',
  'world',
  'whisp',
];

export interface PitchShiftOptions {
  /** Default 'psola'. */
  method?: PitchShiftMethod;
  /**
   * f0 for the methods that use one (all but wsola and pv): a tracker name
   * (run on the input) or a precomputed track. Default: SHS (`DEFAULT_F0`), except Harvest for 'world'.
   */
  f0?: F0Method | F0Track;
  /**
   * Search range for the f0 tracker (fmin / fmax, Hz): used with a tracker
   * name in `f0`, and without `f0` by the method's default tracker (SHS;
   * Harvest for 'world'). Default: each tracker's own range.
   */
  f0Range?: F0Options;
  /**
   * A named variant of the method (see `METHOD_PRESETS`): its options are
   * applied under the ones given here. Default 'default' (none).
   */
  preset?: string;
  /**
   * Formant shift as a frequency ratio, for the methods that keep formants
   * (all but 'wsola' and 'pv'); same as setting `formantShift` in the
   * method's option group, which wins if both are set. Default 1.
   */
  formantShift?: number;
  psola?: PsolaOptions;
  wsola?: WsolaOptions;
  pv?: PhaseVocoderOptions;
  lpc?: LpcOptions;
  signalsmith?: SignalsmithOptions;
  hnm?: HnmOptions;
  world?: WorldOptions;
  whisp?: WhispOptions;
}

/** 2^(st/12). */
export function semitonesToRatio(semitones: number): number {
  return Math.pow(2, semitones / 12);
}

/**
 * Apply `preset` and `formantShift` to the method's option group and
 * validate it (RangeError on a bad value). Exposed for callers who want the
 * final options without shifting.
 */
export function resolveOptions(method: PitchShiftMethod, opts: PitchShiftOptions): PitchShiftOptions {
  if (!(method in OPTION_GROUP)) throw new RangeError(`unknown method ${String(method)}`);
  let out = mergePreset(method, opts.preset, opts);
  const group = OPTION_GROUP[method];
  if (opts.formantShift !== undefined && opts.formantShift !== 1) {
    if (!FORMANT_SHIFT_METHODS.includes(method)) {
      throw new RangeError(`${method} moves the formants with the pitch; formantShift needs a formant-preserving method`);
    }
    const g = (out[group] ?? {}) as { formantShift?: number };
    if (g.formantShift === undefined) out = { ...out, [group]: { ...g, formantShift: opts.formantShift } };
  }
  if (method === 'world' && opts.f0Range && opts.f0 === undefined) {
    out = { ...out, world: { ...out.world, harvest: { ...opts.f0Range, ...out.world?.harvest } } };
  }
  if (opts.formantShift !== undefined && !(opts.formantShift > 0 && Number.isFinite(opts.formantShift))) {
    throw new RangeError('formantShift must be a positive number');
  }
  validateMethodOptions(method, out);
  return out;
}

/** Shift the pitch of `input` by `semitones`. Output length = input length. */
export function pitchShift(
  input: Float32Array,
  sampleRate: number,
  semitones: number | Float32Array,
  opts: PitchShiftOptions = {},
): Float32Array {
  const method = opts.method ?? 'psola';
  opts = resolveOptions(method, opts);
  let ratio: number | Float32Array;
  if (typeof semitones === 'number') {
    ratio = semitonesToRatio(semitones);
  } else {
    if (semitones.length !== input.length) throw new Error('per-sample semitones must match input length');
    const r = new Float32Array(semitones.length);
    for (let i = 0; i < r.length; i++) r[i] = semitonesToRatio(semitones[i]);
    ratio = r;
  }
  const usesF0 = method !== 'wsola' && method !== 'pv';
  let f0Track: F0Track | undefined;
  if (usesF0 && opts.f0 !== undefined) {
    f0Track = typeof opts.f0 === 'string' ? trackF0(input, sampleRate, opts.f0, opts.f0Range) : opts.f0;
  } else if (usesF0 && opts.f0Range && method !== 'world') {
    f0Track = trackF0(input, sampleRate, DEFAULT_F0, opts.f0Range);
  }
  const psola: PsolaOptions | undefined = f0Track ? { ...opts.psola, f0Track } : opts.psola;
  switch (method) {
    case 'psola':
      return psolaShift(input, sampleRate, ratio, psola);
    case 'wsola':
      return wsolaShift(input, sampleRate, ratio, opts.wsola);
    case 'pv':
      return pvShift(input, sampleRate, ratio, { ...opts.pv, preserveFormants: false });
    case 'pv-formant':
      return pvShift(input, sampleRate, ratio, { ...opts.pv, ...(f0Track ? { f0Track } : {}), preserveFormants: true });
    case 'lpc':
      return lpcShift(input, sampleRate, ratio, f0Track ? { ...opts.lpc, psola: { ...opts.lpc?.psola, f0Track } } : opts.lpc);
    case 'pghi':
      return pvShift(input, sampleRate, ratio, { ...opts.pv, ...(f0Track ? { f0Track } : {}), preserveFormants: true, phase: 'pghi' });
    case 'signalsmith':
      return signalsmithShift(input, sampleRate, ratio, {
        ...opts.signalsmith,
        f0Track: f0Track ?? opts.signalsmith?.f0Track ?? trackF0(input, sampleRate),
      });
    case 'hnm':
      return hnmShift(input, sampleRate, ratio, {
        ...opts.hnm,
        f0Track: f0Track ?? opts.hnm?.f0Track ?? trackF0(input, sampleRate),
      });
    case 'world':
      return worldShift(input, sampleRate, ratio, f0Track ? { ...opts.world, f0Track } : opts.world);
    case 'whisp':
      return whispShift(input, sampleRate, ratio, {
        ...opts.whisp,
        f0Track: f0Track ?? opts.whisp?.f0Track ?? trackF0(input, sampleRate),
      });
    default: {
      const never: never = method;
      throw new Error(`unknown method ${String(never)}`);
    }
  }
}
