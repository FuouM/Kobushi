/**
 * vocode.ts — what the neural vocoder shifters share: an f0 contour without
 * gaps, and running a model over a long signal piece by piece.
 */

import type { F0Track } from './yin.ts';

/**
 * f0 (Hz) at `frames` positions `step` seconds apart, unvoiced stretches
 * bridged in log frequency and the ends held; all 0 when nothing is voiced.
 */
export function continuousF0(track: F0Track, frames: number, step: number): Float64Array {
  const out = new Float64Array(frames);
  const at: number[] = [];
  const log: number[] = [];
  for (let i = 0; i < track.f0.length; i++) {
    if (!track.voiced[i] || !(track.f0[i] > 0)) continue;
    at.push((i * track.hop) / track.sampleRate);
    log.push(Math.log(track.f0[i]));
  }
  if (at.length === 0) return out;
  let k = 0;
  for (let i = 0; i < frames; i++) {
    const t = i * step;
    while (k < at.length - 1 && at[k + 1] <= t) k++;
    const next = Math.min(at.length - 1, k + 1);
    const w = next > k ? Math.max(0, Math.min(1, (t - at[k]) / (at[next] - at[k]))) : 0;
    out[i] = Math.exp(log[k] + w * (log[next] - log[k]));
  }
  return out;
}

/** The track's voicing at `frames` positions `step` seconds apart. */
export function trackVoicing(track: F0Track, frames: number, step: number): Uint8Array {
  const last = track.voiced.length - 1;
  return Uint8Array.from({ length: frames }, (_, i) => track.voiced[Math.min(last, Math.round((i * step * track.sampleRate) / track.hop))]);
}

export interface PieceOptions {
  frames: number;
  /** Samples per frame. */
  hop: number;
  /** Longest piece, in frames, without its context. */
  maxFrames: number;
  /** Frames added on each side of a cut. */
  context: number;
  /** Half the length of the cross-fade around a cut, in frames; at most `context`. */
  fade: number;
  /** Log level per frame: cuts go to the quietest unvoiced frame in reach, or else the quietest one. */
  level: ArrayLike<number>;
  voiced: ArrayLike<number>;
  /** The waveform of frames from..to−1, (to − from) · hop samples. */
  render(from: number, to: number): Promise<Float32Array>;
}

/** Ends of the pieces, each cut in the second half of the longest piece possible. */
function pieceEnds({ frames, maxFrames, level, voiced }: PieceOptions): number[] {
  const better = (a: number, b: number) => (voiced[a] ? 1 : 0) - (voiced[b] ? 1 : 0) || level[a] - level[b];
  const ends: number[] = [];
  let start = 0;
  while (frames - start > maxFrames) {
    let best = start + maxFrames;
    for (let i = best - 1; i > start + maxFrames / 2; i--) if (better(i, best) < 0) best = i;
    ends.push(best);
    start = best;
  }
  return [...ends, frames];
}

/** Render a signal of any length in overlapping pieces, cross-faded at the cuts. */
export async function renderPieces(opts: PieceOptions): Promise<Float32Array> {
  const { frames, hop, context, render } = opts;
  const ends = pieceEnds(opts);
  const y = new Float32Array(frames * hop);
  const fade = opts.fade * hop;
  let start = 0;
  for (const end of ends) {
    const first = start === 0;
    const last = end === frames;
    const from = Math.max(0, start - context);
    const to = Math.min(frames, end + context);
    const wave = await render(from, to);
    // Weights rise over ±fade around `start` and fall around `end`; neighbours sum to 1.
    const a = start * hop;
    const b = end * hop;
    const hi = Math.min(to * hop, b + fade);
    for (let s = first ? 0 : Math.max(from * hop, a - fade); s < hi; s++) {
      const rise = first ? 1 : Math.min(1, (s - a + fade + 0.5) / (2 * fade));
      const fall = last ? 1 : Math.min(1, (b + fade - s - 0.5) / (2 * fade));
      y[s] += wave[s - from * hop] * Math.min(rise, fall);
    }
    start = end;
  }
  return y;
}
