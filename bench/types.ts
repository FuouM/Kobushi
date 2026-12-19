/**
 * bench/types.ts — the contract every pitch shifter in the benchmark meets.
 *
 * A shifter takes mono float audio and a constant shift in semitones and must
 * return audio of exactly the same length (length preservation is scored as a
 * metric, not assumed). Neural or external tools are wrapped the same way, so
 * DSP and model-based shifters run side by side on the same clips.
 */

import type { F0Track } from '../src/yin.ts';

export interface PitchShifter {
  /** Short id used in tables, e.g. 'psola' or 'rubberband-r3'. */
  id: string;
  /** Human-readable description. */
  label: string;
  /** Licence of the implementation, for the report. */
  license: string;
  /** Whether the method claims to keep formants (used only for reporting). */
  preservesFormants: boolean;
  /**
   * The f0 tracker the shifter runs on its input, when a scoring backend may
   * run it instead and pass the track as `f0` (the same tracker, so the same
   * shift): 'shs' is src/shs.ts shsPitch at its defaults.
   */
  tracker?: 'shs';
  /** `f0`: the track of `input` from `tracker`, when the backend computed it. */
  shift(input: Float32Array, sampleRate: number, semitones: number, f0?: F0Track): Float32Array | Promise<Float32Array>;
}

export interface Clip {
  id: string;
  signal: Float32Array;
  sampleRate: number;
  /** Optional reference f0 per sample (Hz, 0 = unvoiced), e.g. from synthetic data or a laryngograph track. */
  referenceF0?: Float32Array;
}

export interface Measurement {
  /** Corpus the clip came from ('' when measured outside a suite run). */
  corpus: string;
  clip: string;
  method: string;
  semitones: number;
  /** output.length === input.length (before any padding the harness does). */
  lengthOk: boolean;
  lengthDelta: number;
  /** Median |cents| between output f0 and (input f0 × ratio), frames voiced in both. */
  f0MedianAbsCents: number;
  /** Share of voiced frames off by more than 50 cents (gross pitch error), %. */
  grossPitchErrorPct: number;
  /** Share of frames whose voicing decision changed, %. */
  vuvErrorPct: number;
  /** Cepstral-envelope log-spectral distance input vs output, dB (low = formants kept). */
  envelopeLsdDb: number;
  /** Harmonics-to-noise ratio of the output minus that of the input, dB (negative = rougher). */
  hnrDeltaDb: number;
  /** Shift by +s then −s and compare with the input: log-spectral distance, dB (NaN when round trips are off). */
  roundTripLsdDb: number;
  /** Same round trip: scale-invariant SDR, dB (phase-sensitive; low for PV-type methods; NaN when off). */
  roundTripSiSdrDb: number;
  /** Processing time per second of audio, ms (single forward shift). */
  msPerSecond: number;
  /** Peak absolute sample of the output. */
  peak: number;
  /** Further per-output scores keyed by metric id (a `MetricSpec` in bench/run.ts says how to read each). */
  extra: Record<string, number>;
}
