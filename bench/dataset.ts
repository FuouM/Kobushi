/**
 * bench/dataset.ts — clip sources for the benchmark.
 *
 * - syntheticClips(): voice-like vowels with known f0 (no download needed).
 * - wavFolderClips(dir): every .wav under a folder, e.g. an extracted subset of
 *   VCTK, LibriTTS-R test-clean, PTDB-TUG (MIC files) or VocalSet. Node only.
 *   For PTDB-TUG you can pass the laryngograph-derived reference pitch through
 *   `referenceF0` yourself; the harness then scores against it.
 */

import { readdirSync, readFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import type { Clip } from './types.ts';
import { synthVoice } from '../src/synth.ts';
import { decodeWav, toMono } from '../src/wav.ts';

export function syntheticClips(sampleRate = 44100): Clip[] {
  const specs = [
    { id: 'synth-110Hz', f0: 110, vib: 0 },
    { id: 'synth-150Hz', f0: 150, vib: 0 },
    { id: 'synth-220Hz-vibrato', f0: 220, vib: 0.03 },
    { id: 'synth-330Hz-vibrato', f0: 330, vib: 0.03 },
  ];
  return specs.map((s) => {
    const v = synthVoice({ sampleRate, f0: s.f0, vibratoDepth: s.vib, duration: 2 });
    return { id: s.id, signal: v.signal, sampleRate, referenceF0: v.f0 };
  });
}

/** Load up to `limit` WAV files (sorted by path), cropped to `maxSeconds`. */
export function wavFolderClips(dir: string, limit = Infinity, maxSeconds = 10): Clip[] {
  const paths: string[] = [];
  const walk = (d: string): void => {
    const entries = readdirSync(d, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
    for (const e of entries) {
      const p = join(d, e.name);
      if (e.isDirectory()) walk(p);
      else if (e.isFile() && e.name.toLowerCase().endsWith('.wav')) paths.push(p);
    }
  };
  walk(dir);
  const clips: Clip[] = [];
  for (const p of paths.slice(0, limit)) {
    const wav = decodeWav(readFileSync(p));
    let x = toMono(wav.channels);
    const max = Math.floor(maxSeconds * wav.sampleRate);
    if (x.length > max) x = x.slice(0, max);
    clips.push({ id: relative(dir, p).replaceAll('\\', '/'), signal: x, sampleRate: wav.sampleRate });
  }
  return clips;
}
