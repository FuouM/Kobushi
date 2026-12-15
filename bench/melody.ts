/**
 * bench/melody.ts — pitch-curve targets for retuning a take.
 *
 * A melody is a baked note list (scripts/bake-midi.ts). Both builders return a
 * per-sample semitone curve for `pitchShift(source, sr, curve, { method })`
 * that moves the source's measured f0 onto the target pitch. Where either side
 * is unvoiced the last shift is held, so consonants keep a steady shift.
 */

import type { F0Track } from '../src/index.ts';
import { f0PerSample } from '../src/index.ts';

export interface MelodyNote {
  /** MIDI note number (60 = C4). */
  midi: number;
  /** Seconds from the start of the MIDI file. */
  start: number;
  end: number;
}

export interface Melody {
  source: string;
  bpm: number;
  /** Seconds to add to note times to line them up with the audio. */
  offset: number;
  notes: MelodyNote[];
}

/** Target f0 per sample from the notes (0 between notes). */
export function melodyF0(melody: Melody, sampleRate: number, length: number): Float32Array {
  const out = new Float32Array(length);
  for (const n of melody.notes) {
    const hz = 440 * Math.pow(2, (n.midi - 69) / 12);
    const a = Math.max(0, Math.round((n.start + melody.offset) * sampleRate));
    const b = Math.min(length, Math.round((n.end + melody.offset) * sampleRate));
    out.fill(hz, a, b);
  }
  return out;
}

/** Semitone curve that moves `sourceTrack`'s f0 onto `targetF0` (per sample, 0 = unvoiced). */
export function retuneCurve(sourceTrack: F0Track, targetF0: Float32Array): Float32Array {
  const src = f0PerSample(sourceTrack, targetF0.length);
  const curve = new Float32Array(targetF0.length);
  let last = 0;
  for (let i = 0; i < curve.length; i++) {
    if (src[i] > 0 && targetF0[i] > 0) last = 12 * Math.log2(targetF0[i] / src[i]);
    curve[i] = last;
  }
  return curve;
}
