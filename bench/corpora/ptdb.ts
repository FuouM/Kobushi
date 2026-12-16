/**
 * bench/corpora/ptdb.ts — PTDB-TUG, read speech with laryngograph reference f0.
 *
 * Pirker, Wohlmayr, Petrik & Pernkopf, "A Pitch Tracking Corpus with
 * Evaluation on Multipitch Tracking Scenario", Interspeech 2011, pp. 1509–1512.
 * https://www.spsc.tugraz.at/databases-and-tools/ptdb-tug-pitch-tracking-database-from-graz-university-of-technology.html
 * Licence: Open Database License 1.0 (database), Database Contents License 1.0
 * (contents); cite the paper above.
 *
 * 20 native English speakers (10 F, 10 M), 236 TIMIT sentences each, headset
 * microphone at 48 kHz / 16 bit. `REF/*.f0` is RAPT run on the high-pass
 * filtered laryngograph signal (32 ms window, 10 ms hop; columns f0, voicing
 * probability, RMS, peak cross-correlation). It becomes `Clip.referenceF0`.
 * RAPT frame k describes the microphone signal at k·10 ms + 27 ms: the offset
 * that minimises the median |cents| and V/UV disagreement between the
 * reference and YIN on the microphone over the 24 subset utterances (the half
 * window is 16 ms; the rest is the laryngograph/filter delay). The reference
 * is re-sampled onto a 10 ms grid starting at 0 with that offset.
 *
 * Source: SPEECH_DATA_ZIPPED.zip (4.2 GB); only the chosen MIC/REF members are
 * fetched with range requests. Subset: 24 utterances, speakers interleaved
 * F/M (every speaker once, four of them twice), see prepare.ts.
 */

import { RemoteZip } from './remote.ts';
import { fetchMembers, interleaveGroups, roundRobin, wavMono, writeCorpus, DEFAULT_CLIPS, type ClipSource, type Manifest } from './prepare.ts';
import { mulberry32 } from '../../src/synth.ts';
import { f0PerSample, type F0Track } from '../../src/yin.ts';

export const PTDB_URL = 'https://www2.spsc.tugraz.at/databases/PTDB-TUG/SPEECH_DATA_ZIPPED.zip';
const SEED = 1;
const REF_HOP_S = 0.01;
const REF_OFFSET_S = 0.027;

/** RAPT `.f0` file → f0 on a 10 ms grid aligned with the microphone (frame j at j·10 ms, 0 = unvoiced). */
export function parsePtdbF0(text: string, sampleRate: number): number[] {
  const raw = Float32Array.from(
    text
      .trim()
      .split(/\r?\n/)
      .map((line) => {
        const [f0, voicing] = line.trim().split(/\s+/).map(Number);
        return voicing > 0 && f0 > 0 ? f0 : 0;
      }),
  );
  const hop = Math.round(REF_HOP_S * sampleRate);
  const offset = Math.round(REF_OFFSET_S * sampleRate);
  const track: F0Track = { f0: raw, voiced: Uint8Array.from(raw, (v) => (v > 0 ? 1 : 0)), aperiodicity: new Float32Array(raw.length), hop, sampleRate };
  const perSample = f0PerSample(track, raw.length * hop);
  const frames = raw.length + Math.ceil(offset / hop);
  return Array.from({ length: frames }, (_, j) => {
    const s = j * hop - offset;
    return s >= 0 && s < perSample.length ? perSample[s] : 0;
  });
}

export async function fetchPtdb(dir: string, log: (s: string) => void): Promise<Manifest> {
  const zip = await RemoteZip.open(PTDB_URL);
  const mic = new Map<string, { speaker: string; utt: string; name: string }[]>();
  for (const e of zip.entries) {
    const m = /^SPEECH DATA\/(?:FE)?MALE\/MIC\/([FM]\d\d)\/mic_\1_(\w+)\.wav$/.exec(e.name);
    if (!m) continue;
    mic.set(m[1], [...(mic.get(m[1]) ?? []), { speaker: m[1], utt: m[2], name: e.name }]);
  }
  const rng = mulberry32(SEED);
  const order = interleaveGroups([...mic.keys()].map((id) => ({ id, sex: id[0] as 'F' | 'M' })), rng);
  const picks = roundRobin(order, (g) => mic.get(g)!.sort((a, b) => a.utt.localeCompare(b.utt)), DEFAULT_CLIPS, rng);
  const members = picks.flatMap((p) => [
    zip.find(p.name),
    zip.find(p.name.replace('/MIC/', '/REF/').replace(`mic_${p.speaker}`, `ref_${p.speaker}`).replace(/\.wav$/, '.f0')),
  ]);
  const bytes = await fetchMembers(zip, members, dir, log);
  const dec = new TextDecoder();
  const sources = picks.map((p, i): ClipSource => {
    const audio = wavMono(bytes[2 * i]);
    return {
      id: `${p.speaker}_${p.utt}`,
      group: p.speaker,
      sex: p.speaker[0] as 'F' | 'M',
      source: p.name,
      ...audio,
      ref: { hop: Math.round(REF_HOP_S * audio.sampleRate), f0: parsePtdbF0(dec.decode(bytes[2 * i + 1]), audio.sampleRate) },
    };
  });
  return writeCorpus(dir, 'ptdb', PTDB_URL, SEED, sources);
}
