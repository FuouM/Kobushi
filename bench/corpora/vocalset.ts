/**
 * bench/corpora/vocalset.ts — VocalSet, professional singers, many techniques.
 *
 * Wilkins, Seetharaman, Wahl & Pardo, "VocalSet: A Singing Voice Dataset",
 * ISMIR 2018. https://doi.org/10.5281/zenodo.1442513 — Licence: CC BY 4.0.
 *
 * 20 singers (9 F, 11 M), 10.1 h of a cappella scales, arpeggios, long tones
 * and song excerpts in 17 techniques, 44.1 kHz mono. No reference f0.
 *
 * Source: VocalSet11.zip (2.1 GB, layout FULL/<singer>/<exercise>/<technique>/)
 * from the v1.2 record; only the chosen WAV members are fetched with range
 * requests. Subset: 24 recordings, singers interleaved F/M, cycling through
 * the twelve pitched, modal-voice techniques below (two recordings each;
 * fry, inhaled, trills, lip trills, spoken and fast runs are left out).
 */

import { RemoteZip } from './remote.ts';
import { fetchMembers, interleaveGroups, shuffle, wavMono, writeCorpus, DEFAULT_CLIPS, type ClipSource, type Manifest } from './prepare.ts';
import { mulberry32 } from '../../src/synth.ts';

export const VOCALSET_URL = 'https://zenodo.org/api/records/1442513/files/VocalSet11.zip/content';
const SEED = 1;

const TECHNIQUES = [
  'excerpts/straight',
  'excerpts/vibrato',
  'arpeggios/straight',
  'arpeggios/vibrato',
  'arpeggios/belt',
  'arpeggios/breathy',
  'arpeggios/slow_piano',
  'scales/straight',
  'scales/vibrato',
  'scales/slow_forte',
  'long_tones/straight',
  'long_tones/messa',
];

export async function fetchVocalset(dir: string, log: (s: string) => void): Promise<Manifest> {
  const zip = await RemoteZip.open(VOCALSET_URL);
  const files = new Map<string, string[]>(); // `${singer}|${technique}` → members
  const singers = new Set<string>();
  for (const e of zip.entries) {
    const m = /^FULL\/((?:fe)?male\d+)\/(\w+\/\w+)\/[^/]+\.wav$/.exec(e.name);
    if (!m || !TECHNIQUES.includes(m[2])) continue;
    singers.add(m[1]);
    const k = `${m[1]}|${m[2]}`;
    files.set(k, [...(files.get(k) ?? []), e.name]);
  }
  const rng = mulberry32(SEED);
  const order = interleaveGroups([...singers].map((id) => ({ id, sex: id.startsWith('female') ? ('F' as const) : ('M' as const) })), rng);
  const techniques = shuffle(TECHNIQUES, rng);
  const picks: { singer: string; name: string }[] = [];
  for (let i = 0; picks.length < DEFAULT_CLIPS; i++) {
    const technique = techniques[i % techniques.length];
    // this turn's singer, or the next one in the order that recorded the technique
    for (let s = 0; s < order.length; s++) {
      const singer = order[(i + s) % order.length];
      const pool = (files.get(`${singer}|${technique}`) ?? []).filter((n) => !picks.some((p) => p.name === n)).sort();
      if (!pool.length) continue;
      picks.push({ singer, name: pool[Math.floor(rng() * pool.length)] });
      break;
    }
  }
  const bytes = await fetchMembers(zip, picks.map((p) => zip.find(p.name)), dir, log);
  const sources = picks.map((p, i): ClipSource => ({
    id: p.name.split('/').pop()!.replace(/\.wav$/, ''),
    group: p.singer,
    sex: p.singer.startsWith('female') ? 'F' : 'M',
    source: p.name,
    ...wavMono(bytes[i]),
  }));
  return writeCorpus(dir, 'vocalset', VOCALSET_URL, SEED, sources);
}
