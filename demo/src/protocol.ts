import type { F0Method, PitchShiftMethod } from '../../src/index.ts';
import type { Notes } from './notes.ts';

/** A constant shift, or retune onto notes aligned to the source (see notes.ts). */
export type ShiftTarget = { kind: 'semitones'; semitones: number } | { kind: 'melody'; melody: Notes };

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
      /** Changes whenever the source does; the worker reuses its last render of the same source. */
      sourceId: number;
      samples: Float32Array;
      sampleRate: number;
      target: ShiftTarget;
      method: PitchShiftMethod;
      /** Tracker for the shifter and the retune curve; 'default' = the library default (SHS; Harvest in WORLD). */
      f0: F0Method | 'default';
      settings: MethodSettings;
    };

export type WorkerResponse =
  | { id: number; kind: 'analyze'; f0: number; pitch: PitchFrames }
  | {
      id: number;
      kind: 'shift';
      output: Float32Array;
      ms: number;
      /** Source samples shifted for this response (less than the output when only changed spans were re-rendered). */
      rendered: number;
      peak: number;
      f0: number;
      pitch: PitchFrames;
    }
  | { id: number; kind: 'error'; message: string };
