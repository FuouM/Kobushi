/**
 * bench/corpora/vocadito.ts — vocadito, solo singing with f0 annotations.
 *
 * Bittner, Pasalo, Bosch, Meseguer-Brocal & Rubinstein, "vocadito: A dataset
 * of solo vocals with f0, note, and lyric annotations", arXiv:2110.05580, 2021.
 * https://doi.org/10.5281/zenodo.5578807 — Licence: CC BY 4.0.
 *
 * 40 short a cappella tracks by 29 singers in 7 languages, 44.1 kHz mono,
 * with a manually checked f0 track (256-sample hop, 0 = unvoiced), which
 * becomes `Clip.referenceF0`.
 *
 * Source: vocadito.zip (58 MB); the metadata and the chosen tracks' audio and
 * F0 members are fetched with range requests into `<cache>/vocadito/raw/`,
 * which keeps the archive layout, so `readVocadito` reads either it or a full
 * unzipped copy (bench/f0.ts --vocadito <dir>). Subset: 24 tracks, singers
 * interleaved (sex is not in the metadata), see prepare.ts.
 */

import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { RemoteZip } from './remote.ts';
import { fetchMembers, interleaveGroups, roundRobin, writeCorpus, DEFAULT_CLIPS, type ClipSource, type Manifest } from './prepare.ts';
import { decodeWav, toMono } from '../../src/wav.ts';
import { mulberry32 } from '../../src/synth.ts';

export const VOCADITO_URL = 'https://zenodo.org/api/records/5578807/files/vocadito.zip/content';
const SEED = 1;

export interface VocaditoTrack {
  signal: Float32Array;
  sampleRate: number;
  /** Annotation times (s), evenly spaced. */
  times: Float64Array;
  /** Hz per annotation time, 0 = no f0. */
  f0: Float64Array;
}

/** Track `id` from a folder with the archive layout (Audio/, Annotations/F0/). */
export function readVocadito(dir: string, id: number): VocaditoTrack {
  const wav = decodeWav(readFileSync(join(dir, 'Audio', `vocadito_${id}.wav`)));
  const rows = readFileSync(join(dir, 'Annotations', 'F0', `vocadito_${id}_f0.csv`), 'utf8')
    .trim()
    .split(/\r?\n/)
    .map((l) => l.split(',').map(Number));
  return {
    signal: toMono(wav.channels),
    sampleRate: wav.sampleRate,
    times: Float64Array.from(rows, (r) => r[0]),
    f0: Float64Array.from(rows, (r) => r[1]),
  };
}

export async function fetchVocadito(dir: string, log: (s: string) => void): Promise<Manifest> {
  const zip = await RemoteZip.open(VOCADITO_URL);
  const [meta] = await fetchMembers(zip, [zip.find('vocadito_metadata.csv')], dir, log);
  const singerOf = new Map<number, string>();
  for (const line of new TextDecoder().decode(meta).trim().split(/\r?\n/).slice(1)) {
    const [track, singer] = line.split(',');
    singerOf.set(Number(track), singer);
  }
  const bySinger = new Map<string, number[]>();
  for (const [track, singer] of singerOf) bySinger.set(singer, [...(bySinger.get(singer) ?? []), track]);
  const rng = mulberry32(SEED);
  const order = interleaveGroups([...bySinger.keys()].map((id) => ({ id })), rng);
  const picks = roundRobin(order, (g) => bySinger.get(g)!.sort((a, b) => a - b), DEFAULT_CLIPS, rng);
  await fetchMembers(
    zip,
    picks.flatMap((id) => [zip.find(`Audio/vocadito_${id}.wav`), zip.find(`Annotations/F0/vocadito_${id}_f0.csv`)]),
    dir,
    log,
  );
  const sources = picks.map((id): ClipSource => {
    const t = readVocadito(join(dir, 'raw'), id);
    const hop = Math.round((t.times[1] - t.times[0]) * t.sampleRate);
    if (t.times[0] !== 0) throw new Error(`vocadito_${id}: annotation does not start at 0 s`);
    return {
      id: `vocadito_${id}`,
      group: singerOf.get(id)!,
      source: `Audio/vocadito_${id}.wav`,
      signal: t.signal,
      sampleRate: t.sampleRate,
      ref: { hop, f0: Array.from(t.f0) },
    };
  });
  return writeCorpus(dir, 'vocadito', VOCADITO_URL, SEED, sources);
}
