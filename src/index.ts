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
 *   'mix'        Full mixes, chords and instruments: percussive part in the time domain, the rest in a phase vocoder, attacks unstretched — formants move unless `mix.formants`.
 *   'drums'      Drums and percussion: attacks copied, WSOLA between them, resampling — the whole timbre moves.
 *
 * Input/output: mono Float32Array; output has the same length as the input.
 * `timePitch` takes several channels and a time ratio as well, with 'mix' and 'drums'.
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
import { mixShift, type MixOptions } from './mix.ts';
import { drumsShift, type DrumsOptions } from './drums.ts';
import { TimeWarp } from './time-warp.ts';
import { FORMANT_SHIFT_METHODS, OPTION_GROUP, mergePreset, validateMethodOptions, type MaterialMethod, type PitchShiftMethod, type VoiceMethod } from './variants.ts';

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
  MATERIALS,
  getPreset,
  mergePreset,
  validateMethodOptions,
} from './variants.ts';
export type {
  PitchShiftMethod,
  VoiceMethod,
  MaterialMethod,
  Material,
  OptionGroup,
  OptionSpec,
  NumberOptionSpec,
  ChoiceOptionSpec,
  BooleanOptionSpec,
  Preset,
  MethodOptionGroups,
} from './variants.ts';
export type { MixOptions } from './mix.ts';
export type { DrumsOptions } from './drums.ts';
export { findOnsets } from './onsets.ts';
export type { PitchMarkOptions } from './psola.ts';
export type { CheapTrickOptions } from './world/cheaptrick.ts';
export type { D4COptions } from './world/d4c.ts';
export type { WavData, WavEncoding } from './wav.ts';
export { synthVoice, DEFAULT_FORMANTS } from './synth.ts';
export type { SynthVoiceOptions, SynthVoiceResult, Formant } from './synth.ts';

export const VOICE_METHODS: readonly VoiceMethod[] = [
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

export const MATERIAL_METHODS: readonly MaterialMethod[] = ['mix', 'drums'];

export const PITCH_SHIFT_METHODS: readonly PitchShiftMethod[] = [...VOICE_METHODS, ...MATERIAL_METHODS];

export interface PitchShiftOptions {
  /** Default 'psola'. */
  method?: PitchShiftMethod;
  /**
   * f0 for the methods that use one (all but wsola, pv, mix and drums): a tracker name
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
   * (all but 'wsola', 'pv' and 'drums'); same as setting `formantShift` in the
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
  mix?: MixOptions;
  drums?: DrumsOptions;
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

/** One ratio, or one per input sample for a pitch curve. */
function ratios(semitones: number | Float32Array, length: number): number | Float32Array {
  if (typeof semitones === 'number') return semitonesToRatio(semitones);
  if (semitones.length !== length) throw new Error('per-sample semitones must match input length');
  return semitones.map(semitonesToRatio);
}

/** Options of `timePitch`: `pitchShift`'s for these methods, and the time ratio. */
export interface TimePitchOptions extends Pick<PitchShiftOptions, 'preset' | 'formantShift' | 'mix' | 'drums'> {
  /** Default 'mix'. */
  method?: MaterialMethod;
  /** Pitch shift: one value, or one per input sample. Default 0. */
  semitones?: number | Float32Array;
  /** Output length over input length: 2 is half the speed. Default 1. */
  timeRatio?: number;
}

/**
 * Change pitch and time of a sound that is not a single voice: a mix, drums,
 * an instrument. All channels are treated as one sound and keep their phase
 * and level relations. Every output channel has round(length · timeRatio)
 * samples; the input is not written to.
 */
export function timePitch(channels: readonly Float32Array[], sampleRate: number, opts: TimePitchOptions = {}): Float32Array[] {
  const method = opts.method ?? 'mix';
  const timeRatio = opts.timeRatio ?? 1;
  if (!(timeRatio > 0 && Number.isFinite(timeRatio))) throw new RangeError('timeRatio must be a positive number');
  if (channels.length === 0) return [];
  const { length } = channels[0];
  if (channels.some((x) => x.length !== length)) throw new RangeError('channels must have the same length');
  return shiftMaterial(channels, sampleRate, method, ratios(opts.semitones ?? 0, length), timeRatio, resolveOptions(method, opts));
}

function shiftMaterial(
  channels: readonly Float32Array[],
  sampleRate: number,
  method: MaterialMethod,
  ratio: number | Float32Array,
  timeRatio: number,
  opts: Pick<PitchShiftOptions, 'mix' | 'drums'>,
): Float32Array[] {
  if (!(sampleRate >= 8000 && sampleRate <= 192000)) throw new RangeError(`${method} works at sample rates from 8000 to 192000 Hz`);
  const samePitch = typeof ratio === 'number' ? ratio === 1 : ratio.every((r) => r === 1);
  const sameTimbre = method === 'drums' || (opts.mix?.formantShift ?? 1) === 1;
  if (channels[0].length === 0 || (samePitch && timeRatio === 1 && sameTimbre)) return channels.map((x) => x.slice());
  const warp = new TimeWarp(channels[0].length, samePitch ? 1 : ratio, timeRatio);
  return method === 'mix' ? mixShift(channels, sampleRate, warp, opts.mix) : drumsShift(channels, sampleRate, warp, opts.drums);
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
  const ratio = ratios(semitones, input.length);
  if (method === 'mix' || method === 'drums') return shiftMaterial([input], sampleRate, method, ratio, 1, opts)[0];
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
