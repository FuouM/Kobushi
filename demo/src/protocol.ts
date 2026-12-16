import type { F0Method, PitchShiftMethod } from '../../src/index.ts';
import type { Melody } from '../../bench/melody.ts';

/** A constant shift, or retune onto a melody aligned to the source. */
export type ShiftTarget = { kind: 'semitones'; semitones: number } | { kind: 'melody'; melody: Melody };

/** Frame-wise f0 in Hz, 0 where unvoiced; frame i is centred on sample i·hop. */
export interface PitchFrames {
  f0: Float32Array;
  hop: number;
}

/** The selected method's preset and the options changed in the options panel (that method's option group). */
export interface MethodSettings {
  preset: string;
  values: Record<string, number | string | boolean>;
}

export type WorkerRequest =
  | { id: number; kind: 'analyze'; samples: Float32Array; sampleRate: number }
  | {
      id: number;
      kind: 'shift';
      samples: Float32Array;
      sampleRate: number;
      target: ShiftTarget;
      method: PitchShiftMethod;
      /** Tracker for the shifter and the retune curve; 'default' = each method's own (and YIN for the curve). */
      f0: F0Method | 'default';
      settings: MethodSettings;
    };

export type WorkerResponse =
  | { id: number; kind: 'analyze'; f0: number; pitch: PitchFrames }
  | { id: number; kind: 'shift'; output: Float32Array; ms: number; peak: number; f0: number; pitch: PitchFrames }
  | { id: number; kind: 'error'; message: string };
