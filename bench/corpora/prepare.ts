/**
 * bench/corpora/prepare.ts — turn downloaded recordings into benchmark clips,
 * the same way for every corpus, and load them back.
 *
 * Subset rules (all corpora):
 *   - selection is seeded (mulberry32 from src/synth.ts) and depends only on the archive listing,
 *     so every machine gets the same clips;
 *   - speakers / singers are shuffled per sex and interleaved F, M, F, M, …
 *     (`interleaveGroups`), so any prefix (`--limit N`) stays balanced;
 *   - each clip is cut to the ≤ 6 s window with the most voiced frames (the
 *     corpus's reference f0 when it has one, else YIN on the input), starting
 *     on a frame of that track; 10 ms raised-cosine fades at both ends;
 *   - peak-normalised to 0.5 (−6 dBFS), mono, native sample rate (48 kHz for
 *     PTDB-TUG and VCTK, 44.1 kHz for VocalSet and vocadito): no resampling,
 *     so no resampler sits between the corpus and the shifters;
 *   - stored as float32 WAV in `<cache>/<corpus>/clips/`, with a
 *     `manifest.json` that lists every clip (source member, start, length,
 *     byte size, reference f0 on its frame grid). A corpus counts as prepared
 *     when the manifest's version matches and every clip file has its size.
 */

import { existsSync, mkdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import type { Clip } from '../types.ts';
import { decodeWav, encodeWav, toMono } from '../../src/wav.ts';
import { f0PerSample, type F0Track } from '../../src/yin.ts';
import { f0Track } from '../metrics.ts';
import { RemoteZip, mapLimit, type ZipEntry } from './remote.ts';

/** Bump when the preparation changes so cached corpora are rebuilt. */
export const PREPARE_VERSION = 1;
export const MAX_SECONDS = 6;
export const DEFAULT_CLIPS = 24;
const PEAK = 0.5;
const FADE_S = 0.01;

export interface ReferenceF0 {
  /** Frame spacing in samples; frame k sits on clip sample k*hop. */
  hop: number;
  /** Hz per frame, 0 = unvoiced. */
  f0: number[];
}

export interface PreparedClip {
  id: string;
  file: string;
  bytes: number;
  sampleRate: number;
  /** Speaker or singer id. */
  group: string;
  sex?: 'F' | 'M';
  /** Archive member the clip was cut from. */
  source: string;
  startSeconds: number;
  seconds: number;
  ref?: ReferenceF0;
}

export interface Manifest {
  corpus: string;
  version: number;
  url: string;
  seed: number;
  clips: PreparedClip[];
}

export function readManifest(dir: string): Manifest | undefined {
  const p = join(dir, 'manifest.json');
  if (!existsSync(p)) return undefined;
  const m = JSON.parse(readFileSync(p, 'utf8')) as Manifest;
  if (m.version !== PREPARE_VERSION) return undefined;
  const complete = m.clips.every((c) => {
    const f = join(dir, c.file);
    return existsSync(f) && statSync(f).size === c.bytes;
  });
  return complete ? m : undefined;
}

/** Fisher–Yates with the given generator. */
export function shuffle<T>(items: T[], rng: () => number): T[] {
  const a = items.slice();
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

/** Group ids shuffled per sex and interleaved F, M, F, M, … (groups without a sex go last, shuffled). */
export function interleaveGroups(groups: { id: string; sex?: 'F' | 'M' }[], rng: () => number): string[] {
  const sorted = groups.slice().sort((a, b) => a.id.localeCompare(b.id));
  const f = shuffle(sorted.filter((g) => g.sex === 'F'), rng).map((g) => g.id);
  const m = shuffle(sorted.filter((g) => g.sex === 'M'), rng).map((g) => g.id);
  const rest = shuffle(sorted.filter((g) => !g.sex), rng).map((g) => g.id);
  const out: string[] = [];
  for (let i = 0; i < Math.max(f.length, m.length); i++) {
    if (i < f.length) out.push(f[i]);
    if (i < m.length) out.push(m[i]);
  }
  return [...out, ...rest];
}

/**
 * Pick `n` items round-robin over `order` (group ids), one random unused item
 * of the group per visit; exhausted groups are skipped.
 */
export function roundRobin<T>(order: string[], itemsOf: (group: string) => T[], n: number, rng: () => number): T[] {
  const pools = new Map(order.map((g) => [g, shuffle(itemsOf(g), rng)]));
  const out: T[] = [];
  while (out.length < n) {
    let took = false;
    for (const g of order) {
      const pool = pools.get(g)!;
      if (out.length < n && pool.length) {
        out.push(pool.shift()!);
        took = true;
      }
    }
    if (!took) break;
  }
  return out;
}

/**
 * Frame index where the window with the most voiced frames starts. Ties (a
 * short utterance fits in many windows) take the middle of the tied starts,
 * which centres the speech instead of keeping all the leading silence.
 */
function voicedRichStart(voiced: ArrayLike<number>, framesPerWindow: number): number {
  let count = 0;
  for (let k = 0; k < Math.min(framesPerWindow, voiced.length); k++) count += voiced[k] ? 1 : 0;
  let best = count;
  let ties = [0];
  for (let s = 1; s + framesPerWindow <= voiced.length; s++) {
    count += (voiced[s + framesPerWindow - 1] ? 1 : 0) - (voiced[s - 1] ? 1 : 0);
    if (count > best) {
      best = count;
      ties = [];
    }
    if (count === best) ties.push(s);
  }
  return ties[ties.length >> 1];
}

export interface CutInput {
  signal: Float32Array;
  sampleRate: number;
  /** Reference f0 frames for the whole recording (frame k on sample k*hop); YIN when absent. */
  ref?: ReferenceF0;
}

/** Cut, fade and normalise one recording; returns the clip and its reference on the clip's grid. */
export function cutClip(input: CutInput, maxSeconds = MAX_SECONDS): { signal: Float32Array; startSeconds: number; ref?: ReferenceF0 } {
  const { signal, sampleRate: sr } = input;
  let track = input.ref;
  if (!track) {
    // The range the published excerpts were chosen with: another one would choose other clips.
    const t = f0Track(signal, sr, { fmin: 40, fmax: 1000 });
    track = { hop: t.hop, f0: Array.from(t.f0, (v, k) => (t.voiced[k] ? v : 0)) };
  }
  const maxLen = Math.min(signal.length, Math.floor(maxSeconds * sr));
  const k0 = voicedRichStart(track.f0, Math.floor(maxLen / track.hop));
  const start = k0 * track.hop;
  const y = signal.slice(start, Math.min(signal.length, start + maxLen));
  const fade = Math.round(FADE_S * sr);
  for (let i = 0; i < fade && i < y.length; i++) {
    const g = 0.5 - 0.5 * Math.cos((Math.PI * i) / fade);
    y[i] *= g;
    y[y.length - 1 - i] *= g;
  }
  let peak = 0;
  for (let i = 0; i < y.length; i++) peak = Math.max(peak, Math.abs(y[i]));
  if (peak > 0) for (let i = 0; i < y.length; i++) y[i] *= PEAK / peak;
  const ref = input.ref
    ? { hop: input.ref.hop, f0: input.ref.f0.slice(k0, k0 + Math.ceil(y.length / input.ref.hop) + 1).map((v) => Math.round(v * 100) / 100) }
    : undefined;
  return { signal: y, startSeconds: start / sr, ref };
}

/** Mono float audio of a WAV member. */
export function wavMono(bytes: Uint8Array): { signal: Float32Array; sampleRate: number } {
  const wav = decodeWav(bytes);
  return { signal: toMono(wav.channels), sampleRate: wav.sampleRate };
}

/** Raw member bytes, cached under `<dir>/raw/<member name>` (re-downloaded when the size differs). */
export async function fetchMembers(zip: RemoteZip, entries: ZipEntry[], dir: string, log: (s: string) => void): Promise<Uint8Array[]> {
  let downloaded = 0;
  const out = await mapLimit(entries, 8, async (e) => {
    const p = join(dir, 'raw', e.name);
    if (existsSync(p) && statSync(p).size === e.size) return new Uint8Array(readFileSync(p));
    const bytes = await zip.read(e);
    mkdirSync(dirname(p), { recursive: true });
    writeFileSync(p, bytes);
    downloaded += e.compressedSize;
    return bytes;
  });
  log(`  ${entries.length} members, ${(downloaded / 1e6).toFixed(1)} MB downloaded (rest cached)`);
  return out;
}

export interface ClipSource extends CutInput {
  id: string;
  group: string;
  sex?: 'F' | 'M';
  source: string;
}

/** Cut every source, write the clips and the manifest. */
export function writeCorpus(dir: string, corpus: string, url: string, seed: number, sources: ClipSource[]): Manifest {
  mkdirSync(join(dir, 'clips'), { recursive: true });
  const clips = sources.map((s): PreparedClip => {
    const cut = cutClip(s);
    const file = `clips/${s.id}.wav`;
    const bytes = encodeWav([cut.signal], s.sampleRate, 'float32');
    writeFileSync(join(dir, file), bytes);
    return {
      id: s.id,
      file,
      bytes: bytes.length,
      sampleRate: s.sampleRate,
      group: s.group,
      sex: s.sex,
      source: s.source,
      startSeconds: Math.round(cut.startSeconds * 1e4) / 1e4,
      seconds: Math.round((cut.signal.length / s.sampleRate) * 1e4) / 1e4,
      ref: cut.ref,
    };
  });
  const manifest: Manifest = { corpus, version: PREPARE_VERSION, url, seed, clips };
  writeFileSync(join(dir, 'manifest.json'), JSON.stringify(manifest, null, 1));
  return manifest;
}

/** Load the prepared clips of a corpus (first `limit` in manifest order). */
export function loadPrepared(dir: string, corpus: string, limit = Infinity): Clip[] {
  const m = readManifest(dir);
  if (!m) throw new Error(`${corpus}: not prepared in ${dir}; run \`npm run bench:fetch -- ${corpus}\``);
  return m.clips.slice(0, limit).map((c) => {
    const { signal, sampleRate } = wavMono(new Uint8Array(readFileSync(join(dir, c.file))));
    let referenceF0: Float32Array | undefined;
    if (c.ref) {
      const f0 = Float32Array.from(c.ref.f0);
      const track: F0Track = { f0, voiced: Uint8Array.from(f0, (v) => (v > 0 ? 1 : 0)), aperiodicity: new Float32Array(f0.length), hop: c.ref.hop, sampleRate };
      referenceF0 = f0PerSample(track, signal.length);
    }
    return { id: c.id, signal, sampleRate, referenceF0 };
  });
}
