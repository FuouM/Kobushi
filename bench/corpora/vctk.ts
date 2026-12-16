/**
 * bench/corpora/vctk.ts — CSTR VCTK Corpus 0.92, multi-speaker read English.
 *
 * Yamagishi, Veaux & MacDonald, "CSTR VCTK Corpus: English Multi-speaker
 * Corpus for CSTR Voice Cloning Toolkit (version 0.92)", University of
 * Edinburgh, The Centre for Speech Technology Research, 2019.
 * https://doi.org/10.7488/ds/2645 — Licence: CC BY 4.0.
 *
 * 110 speakers with various accents, ~400 sentences each, 48 kHz / 16 bit
 * FLAC (decoded by flac.ts), leading/trailing silence already trimmed. The
 * `mic2` channel (Sennheiser MKH 800) is used: the release notes say the mic1
 * (DPA 4035) files carry very low-frequency noise. No reference f0.
 *
 * Source: VCTK-Corpus-0.92.zip (11.7 GB); only speaker-info.txt and the chosen
 * FLAC members are fetched with range requests. Subset: 24 utterances from 24
 * different speakers, 12 F + 12 M, interleaved, see prepare.ts.
 */

import { RemoteZip } from './remote.ts';
import { decodeFlac } from './flac.ts';
import { fetchMembers, interleaveGroups, roundRobin, writeCorpus, DEFAULT_CLIPS, type ClipSource, type Manifest } from './prepare.ts';
import { mulberry32 } from '../../src/synth.ts';

export const VCTK_URL = 'https://datashare.ed.ac.uk/server/api/core/bitstreams/535f4286-e54c-4038-838c-a02285e32cb2/content';
const SEED = 1;

export async function fetchVctk(dir: string, log: (s: string) => void): Promise<Manifest> {
  const zip = await RemoteZip.open(VCTK_URL);
  const [info] = await fetchMembers(zip, [zip.find('speaker-info.txt')], dir, log);
  const sex = new Map<string, 'F' | 'M'>();
  for (const line of new TextDecoder().decode(info).split(/\r?\n/)) {
    const m = /^(p\d+|s\d+)\s+\d+\s+([FM])\b/.exec(line);
    if (m) sex.set(m[1], m[2] as 'F' | 'M');
  }
  const utts = new Map<string, string[]>();
  for (const e of zip.entries) {
    const m = /^wav48_silence_trimmed\/(\w+)\/\1_\d+_mic2\.flac$/.exec(e.name);
    if (m && sex.has(m[1])) utts.set(m[1], [...(utts.get(m[1]) ?? []), e.name]);
  }
  const rng = mulberry32(SEED);
  const order = interleaveGroups([...utts.keys()].map((id) => ({ id, sex: sex.get(id) })), rng).slice(0, DEFAULT_CLIPS);
  const picks = roundRobin(order, (g) => utts.get(g)!.sort(), DEFAULT_CLIPS, rng);
  const bytes = await fetchMembers(zip, picks.map((n) => zip.find(n)), dir, log);
  const sources = picks.map((name, i): ClipSource => {
    const flac = decodeFlac(bytes[i]);
    const id = /(\w+)_mic2\.flac$/.exec(name)![1];
    const speaker = id.split('_')[0];
    return { id, group: speaker, sex: sex.get(speaker), source: name, signal: flac.channels[0], sampleRate: flac.sampleRate };
  });
  return writeCorpus(dir, 'vctk', VCTK_URL, SEED, sources);
}
