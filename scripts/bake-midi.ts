/**
 * bake-midi.ts — turn a Standard MIDI File melody into a JSON note list (seconds),
 * optionally aligned to a sung take.
 *
 *   node --experimental-strip-types --no-warnings scripts/bake-midi.ts in.mid out.json [--align sung.wav]
 *
 * Reads SMF format 0/1: tempo meta events (any track) and note on/off on every
 * track and channel, with running status. Notes are kept monophonic as written.
 * `--align` searches the time offset (−0.5 … +1 s, 5 ms steps) that minimises the
 * median |cents| between the note pitches and the YIN f0 of the given WAV, and
 * stores it as `offset` (seconds to add to every note time to match the audio).
 */

import { readFileSync, writeFileSync } from 'node:fs';
import { decodeWav, toMono } from '../src/index.ts';
import { f0Track } from '../bench/metrics.ts';
import type { Melody, MelodyNote } from '../bench/melody.ts';

interface TempoEvent {
  tick: number;
  usPerQuarter: number;
}

function parseSmf(bytes: Uint8Array): { ticksPerQuarter: number; tempos: TempoEvent[]; notes: { tick: number; endTick: number; midi: number }[] } {
  const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tag = (o: number) => String.fromCharCode(...bytes.subarray(o, o + 4));
  if (tag(0) !== 'MThd') throw new Error('not a Standard MIDI File');
  const nTracks = v.getUint16(10);
  const division = v.getUint16(12);
  if (division & 0x8000) throw new Error('SMPTE time division is not supported');
  const tempos: TempoEvent[] = [];
  const notes: { tick: number; endTick: number; midi: number }[] = [];
  let off = 8 + v.getUint32(4);
  for (let t = 0; t < nTracks; t++) {
    if (tag(off) !== 'MTrk') throw new Error(`track ${t}: missing MTrk`);
    const end = off + 8 + v.getUint32(off + 4);
    let p = off + 8;
    let tick = 0;
    let status = 0;
    const open = new Map<number, number>(); // channel << 8 | key → start tick
    const vlq = (): number => {
      let n = 0;
      let b: number;
      do {
        b = bytes[p++];
        n = (n << 7) | (b & 0x7f);
      } while (b & 0x80);
      return n;
    };
    while (p < end) {
      tick += vlq();
      if (bytes[p] & 0x80) status = bytes[p++];
      if (status === 0xff) {
        const type = bytes[p++];
        const len = vlq();
        if (type === 0x51) tempos.push({ tick, usPerQuarter: (bytes[p] << 16) | (bytes[p + 1] << 8) | bytes[p + 2] });
        p += len;
      } else if (status === 0xf0 || status === 0xf7) {
        p += vlq();
      } else {
        const kind = status & 0xf0;
        const key = ((status & 0x0f) << 8) | bytes[p];
        const vel = bytes[p + 1];
        if (kind === 0x90 && vel > 0) {
          open.set(key, tick);
        } else if (kind === 0x80 || kind === 0x90) {
          const start = open.get(key);
          if (start !== undefined) notes.push({ tick: start, endTick: tick, midi: key & 0xff });
          open.delete(key);
        }
        p += kind === 0xc0 || kind === 0xd0 ? 1 : 2;
      }
    }
    off = end;
  }
  tempos.sort((a, b) => a.tick - b.tick);
  notes.sort((a, b) => a.tick - b.tick);
  return { ticksPerQuarter: division, tempos, notes };
}

/** Tick → seconds through the tempo map (default 120 BPM until the first tempo event). */
function tickToSeconds(tick: number, tpq: number, tempos: TempoEvent[]): number {
  let sec = 0;
  let lastTick = 0;
  let us = 500000;
  for (const e of tempos) {
    if (e.tick >= tick) break;
    sec += ((e.tick - lastTick) * us) / tpq / 1e6;
    lastTick = e.tick;
    us = e.usPerQuarter;
  }
  return sec + ((tick - lastTick) * us) / tpq / 1e6;
}

function alignOffset(notes: MelodyNote[], wavPath: string): number {
  const w = decodeWav(readFileSync(wavPath));
  const tr = f0Track(toMono(w.channels), w.sampleRate);
  const frameTime = (i: number) => (i * tr.hop) / w.sampleRate;
  let best = { offset: 0, cents: Infinity };
  for (let offset = -0.5; offset <= 1; offset += 0.005) {
    const errs: number[] = [];
    let k = 0;
    for (let i = 0; i < tr.f0.length; i++) {
      if (!tr.voiced[i]) continue;
      const t = frameTime(i) - offset;
      while (k < notes.length - 1 && notes[k].end <= t) k++;
      if (t < notes[k].start || t >= notes[k].end) continue;
      errs.push(Math.abs(1200 * Math.log2(tr.f0[i] / 440) + 6900 - 100 * notes[k].midi));
    }
    errs.sort((a, b) => a - b);
    const med = errs.length ? errs[errs.length >> 1] : Infinity;
    if (med < best.cents) best = { offset, cents: med };
    k = 0;
  }
  console.log(`aligned: offset ${best.offset.toFixed(3)} s, median |cents| ${best.cents.toFixed(1)}`);
  return Math.round(best.offset * 1000) / 1000;
}

const [inPath, outPath, ...rest] = process.argv.slice(2);
if (!inPath || !outPath) {
  console.error('usage: bake-midi.ts in.mid out.json [--align sung.wav]');
  process.exit(2);
}
const smf = parseSmf(readFileSync(inPath));
const notes: MelodyNote[] = smf.notes.map((n) => ({
  midi: n.midi,
  start: Number(tickToSeconds(n.tick, smf.ticksPerQuarter, smf.tempos).toFixed(6)),
  end: Number(tickToSeconds(n.endTick, smf.ticksPerQuarter, smf.tempos).toFixed(6)),
}));
const alignIdx = rest.indexOf('--align');
const melody: Melody = {
  source: inPath.split(/[\\/]/).pop() ?? inPath,
  bpm: Number((60e6 / (smf.tempos[0]?.usPerQuarter ?? 500000)).toFixed(3)),
  offset: alignIdx >= 0 ? alignOffset(notes, rest[alignIdx + 1]) : 0,
  notes,
};
writeFileSync(outPath, JSON.stringify(melody, null, 1) + '\n');
console.log(`wrote ${notes.length} notes → ${outPath}`);
