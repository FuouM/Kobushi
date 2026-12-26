/**
 * repair.ts — remove a pitch shifter's artefacts with a network trained on
 * them, run by the caller's ONNX runtime (neural.ts).
 *
 * Experimental: in the test in the README, `nsfHifiganShift` with a
 * pitch-controllable model sounds more natural to UTMOS than any repair.
 *
 * Shift with any formant-preserving method, take the log-mel spectrogram, let
 * the network clean it, and render it with the vocoder of nsf-hifigan.ts.
 * Training needs no recordings of shifted voices: `roundTrip` shifts a clean
 * take away and back, which leaves the pitch, the words and the length and
 * adds the artefacts, so the take itself is the target.
 *
 *   "Self-supervised restoration of singing voice degraded by pitch shifting
 *   using shallow diffusion," 2026 (arXiv:2601.10345)
 *
 * The idea is the paper's; the network is not: scripts/train-repair.py trains
 * a small convolutional one instead of a diffusion model.
 *
 * Model interface: "mel" [1, frames, bands] and "f0" [1, frames], as the
 * vocoder's → "repaired" [1, frames, bands].
 */

import { trackF0 } from './f0.ts';
import { pitchShift, type PitchShiftOptions } from './index.ts';
import { modelOutput, type ModelRunner } from './neural.ts';
import { nsfHifiganShift, type NsfHifiganOptions } from './nsf-hifigan.ts';
import type { F0Track } from './yin.ts';

/** `track` with every f0 moved by `semitones` (a constant or one value per input sample). */
export function shiftTrack(track: F0Track, semitones: number | Float32Array): F0Track {
  const f0 = track.f0.map((v, i) => {
    const st = typeof semitones === 'number' ? semitones : (semitones[Math.min(semitones.length - 1, i * track.hop)] ?? 0);
    return v * 2 ** (st / 12);
  });
  return { ...track, f0 };
}

export type RoundTripOptions = Omit<PitchShiftOptions, 'f0'> & { f0Track?: F0Track };

/**
 * `input` shifted by `semitones` and back with one method: the same pitch,
 * formants and length, with the artefacts of the two shifts. The way back
 * uses the known f0 of the shifted voice, not a second tracking.
 */
export function roundTrip(input: Float32Array, sampleRate: number, semitones: number, { f0Track, ...opts }: RoundTripOptions = {}): Float32Array {
  const track = f0Track ?? trackF0(input, sampleRate);
  const away = pitchShift(input, sampleRate, semitones, { ...opts, f0: track });
  return pitchShift(away, sampleRate, -semitones, { ...opts, f0: shiftTrack(track, semitones) });
}

export interface RepairModels {
  /** Cleans the spectrogram (scripts/train-repair.py). */
  repair: ModelRunner;
  /** NSF-HiFiGAN (nsf-hifigan.ts). */
  vocoder: ModelRunner;
}

export interface RepairOptions {
  /** The shift to repair. Default method 'world', the one of the paper. */
  shift?: Omit<PitchShiftOptions, 'f0'>;
  /** f0 of the input. Default: `trackF0` with the default tracker. */
  f0Track?: F0Track;
  /** Spectrogram settings, if both models use others than `NSF_HIFIGAN_MEL`. */
  mel?: NsfHifiganOptions['mel'];
  maxFrames?: NsfHifiganOptions['maxFrames'];
}

/**
 * Shift the pitch, then repair the result. Output length = input length.
 *
 * @experimental `nsfHifiganShift` scores better; see the README.
 */
export async function repairShift(
  input: Float32Array,
  sampleRate: number,
  semitones: number | Float32Array,
  { repair, vocoder }: RepairModels,
  opts: RepairOptions = {},
): Promise<Float32Array> {
  if (input.length === 0) return new Float32Array(0);
  const method = opts.shift?.method ?? 'world';
  if (method === 'wsola' || method === 'pv') throw new RangeError(`${method} moves the formants with the pitch, which a repair cannot undo; use a formant-preserving method`);
  const track = opts.f0Track ?? trackF0(input, sampleRate);
  const shifted = pitchShift(input, sampleRate, semitones, { ...opts.shift, method, f0: track });
  const cleaned: ModelRunner = async (inputs) => {
    const { data, dims } = modelOutput(await repair(inputs), 'repaired', inputs.mel.dims);
    return vocoder({ mel: { data, dims }, f0: inputs.f0 });
  };
  return nsfHifiganShift(shifted, sampleRate, 1, cleaned, { f0Track: shiftTrack(track, semitones), mel: opts.mel, maxFrames: opts.maxFrames });
}
