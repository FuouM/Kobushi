import type { PitchShiftMethod } from '../../src/index.ts';
import type { Melody } from '../../bench/melody.ts';

/** A constant shift, or retune onto a melody aligned to the source. */
export type ShiftTarget = { kind: 'semitones'; semitones: number } | { kind: 'melody'; melody: Melody };

/** Frame-wise f0 in Hz, 0 where unvoiced; frame i is centred on sample i·hop. */
export interface PitchFrames {
  f0: Float32Array;
  hop: number;
}

export type WorkerRequest =
  | { id: number; kind: 'analyze'; samples: Float32Array; sampleRate: number }
  | { id: number; kind: 'shift'; samples: Float32Array; sampleRate: number; target: ShiftTarget; method: PitchShiftMethod };

export type WorkerResponse =
  | { id: number; kind: 'analyze'; f0: number; pitch: PitchFrames }
  | { id: number; kind: 'shift'; output: Float32Array; ms: number; peak: number; f0: number; pitch: PitchFrames }
  | { id: number; kind: 'error'; message: string };
