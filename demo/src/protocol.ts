import type { PitchShiftMethod } from '../../src/index.ts';

export type WorkerRequest =
  | { id: number; kind: 'analyze'; samples: Float32Array; sampleRate: number }
  | { id: number; kind: 'shift'; samples: Float32Array; sampleRate: number; semitones: number; method: PitchShiftMethod };

export type WorkerResponse =
  | { id: number; kind: 'analyze'; f0: number }
  | { id: number; kind: 'shift'; output: Float32Array; ms: number; peak: number; f0: number }
  | { id: number; kind: 'error'; message: string };
