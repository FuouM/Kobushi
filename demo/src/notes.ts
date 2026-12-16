/**
 * Notes for the pitch view: transcription of a take's f0 into notes, the
 * semitone curve that renders a melody, and splitting a note.
 *
 * A note either sets an absolute pitch (the bundled melody: the source's f0 is
 * moved onto the note) or, when it has `from`, shifts the sung pitch by
 * `midi − from` semitones (transcribed notes: the voice keeps its vibrato and
 * drift, and an untouched note changes nothing).
 */

import { f0PerSample, type F0Track } from '../../src/index.ts';
import type { Melody, MelodyNote } from '../../bench/melody.ts';
import type { PitchFrames } from './protocol.ts';

export interface Note extends MelodyNote {
  /** MIDI note the take was sung at; set on transcribed notes. */
  from?: number;
}

export interface Notes extends Melody {
  notes: Note[];
}

/** A new note starts where the pitch stays this far (semitones) from the current note's mean… */
const CHANGE_ST = 0.8;
/** …for this long (seconds); shorter excursions (vibrato, scoops) stay in the note. */
const CHANGE_S = 0.08;
/** Unvoiced gaps up to this long (seconds) do not end a note. */
const BRIDGE_S = 0.04;
/** Notes shorter than this (seconds) are dropped. */
export const MIN_NOTE_S = 0.06;

const hzToMidi = (f: number) => 69 + 12 * Math.log2(f / 440);

/** Notes from an f0 track (0 = unvoiced), each at its median pitch rounded to a semitone, with `from` = that pitch. */
export function transcribe(pitch: PitchFrames, sampleRate: number, name: string): Notes {
  const dt = pitch.hop / sampleRate;
  const change = Math.max(1, Math.round(CHANGE_S / dt));
  const bridge = Math.round(BRIDGE_S / dt);
  const notes: Note[] = [];
  let frames: number[] = []; // midi of the current note's voiced frames
  let start = 0;
  let sum = 0;
  let lastVoiced = -1;
  let away = 0; // consecutive frames off the current note's mean
  const close = (end: number) => {
    if (frames.length > 0 && (end - start) * dt >= MIN_NOTE_S) {
      const sorted = frames.slice().sort((a, b) => a - b);
      const midi = Math.round(sorted[sorted.length >> 1]);
      notes.push({ midi, from: midi, start: start * dt, end: end * dt });
    }
    frames = [];
    sum = 0;
    away = 0;
  };
  for (let i = 0; i < pitch.f0.length; i++) {
    const f = pitch.f0[i];
    if (f <= 0) {
      if (frames.length > 0 && i - lastVoiced > bridge) close(lastVoiced + 1);
      continue;
    }
    const m = hzToMidi(f);
    if (frames.length === 0) start = i;
    else if (Math.abs(m - sum / frames.length) > CHANGE_ST) {
      away++;
      if (away >= change) {
        // The pitch moved: the note ends where the excursion began.
        const moved = frames.splice(frames.length - (away - 1));
        const at = i - (away - 1);
        close(at);
        start = at;
        frames = moved;
        sum = moved.reduce((a, b) => a + b, 0);
      }
    } else away = 0;
    frames.push(m);
    sum += m;
    lastVoiced = i;
  }
  close(lastVoiced + 1);
  return { source: name, bpm: 0, offset: 0, notes };
}

/**
 * Semitone curve per sample for `melody` over the source's f0 `track`. Where
 * no note applies (and in unvoiced parts of absolute notes) the last shift is
 * held, so consonants keep a steady shift.
 */
export function notesCurve(track: F0Track, melody: Notes, sampleRate: number, length: number): Float32Array {
  const rel = new Float32Array(length).fill(NaN);
  const hz = new Float32Array(length);
  for (const n of melody.notes) {
    const a = Math.max(0, Math.round((n.start + melody.offset) * sampleRate));
    const b = Math.min(length, Math.round((n.end + melody.offset) * sampleRate));
    if (n.from === undefined) {
      rel.fill(NaN, a, b);
      hz.fill(440 * Math.pow(2, (n.midi - 69) / 12), a, b);
    } else {
      rel.fill(n.midi - n.from, a, b);
      hz.fill(0, a, b);
    }
  }
  const src = f0PerSample(track, length);
  const curve = new Float32Array(length);
  let last = 0;
  for (let i = 0; i < length; i++) {
    if (!Number.isNaN(rel[i])) last = rel[i];
    else if (src[i] > 0 && hz[i] > 0) last = 12 * Math.log2(hz[i] / src[i]);
    curve[i] = last;
  }
  return curve;
}

/** Notes further apart than this (seconds) are not merged. */
export const MERGE_GAP_S = 0.5;

/**
 * Merge note `index` with the next note: one note from the first's start to
 * the second's end, at the first note's pitch (and `from`). Null when there is
 * no next note or it starts more than MERGE_GAP_S after the first ends.
 */
export function mergeNotes(melody: Notes, index: number): Note[] | null {
  const a = melody.notes[index];
  const b = melody.notes[index + 1];
  if (!a || !b || b.start - a.end > MERGE_GAP_S) return null;
  const notes = melody.notes.map((x) => ({ ...x }));
  notes.splice(index, 2, { ...a, end: Math.max(a.end, b.end) });
  return notes;
}

/** Split note `index` at `time` (seconds on the audio's clock); both halves keep its pitch. Notes under 2 × MIN_NOTE_S are not split. */
export function splitNote(melody: Notes, index: number, time: number): Note[] | null {
  const n = melody.notes[index];
  const at = time - melody.offset;
  if (at - n.start < MIN_NOTE_S || n.end - at < MIN_NOTE_S) return null;
  const notes = melody.notes.map((x) => ({ ...x }));
  notes.splice(index, 1, { ...n, end: at }, { ...n, start: at });
  return notes;
}
