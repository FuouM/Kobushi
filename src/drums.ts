/**
 * drums.ts — pitch and time for drums, percussion and loops, in any number of
 * channels (method 'drums').
 *
 * Everything happens on the waveform. Each attack (onsets.ts) is copied, sample
 * for sample, to its new place; what lies between two attacks is stretched or
 * shortened by WSOLA (wsola.ts):
 *   W. Verhelst and M. Roelands, "An overlap-add technique based on waveform
 *   similarity (WSOLA) for high quality time-scale modification of speech,"
 *   Proc. IEEE ICASSP 1993, vol. 2, pp. 554–557.
 * No piece that is moved reaches into an attack, so none is heard twice or
 * lost. The pitch then changes by resampling, attacks included.
 *
 * The channels are cut at the same places, chosen by the similarity of all of
 * them together, and share their cross-fades: the stereo image stays.
 *
 * Two pieces of noise, a cymbal's tail for instance, do not match anywhere. A
 * plain cross-fade dips by 3 dB between them, over and over. Here each fade is
 * scaled by how alike the two pieces are, so that the power stays level:
 *   M. Fink, M. Holters and U. Zölzer, "Signal-matched power-complementary
 *   cross-fading and dry-wet mixing," Proc. DAFx 2016.
 */

import { findOnsets, ONSET_THRESHOLD } from './onsets.ts';
import { between, makeAnchors, type TimeWarp } from './time-warp.ts';
import { withArena } from './wasm/signal.ts';
import { Matcher } from './wsola.ts';

export interface DrumsOptions {
  /** How much of each hit is copied unstretched from its attack on, seconds. Default 0.04; less where hits follow closely. */
  attackSeconds?: number;
  /** Length of the pieces between attacks, seconds; they overlap by half. Default 0.024. */
  frameSeconds?: number;
  /** How far (±) a piece may move to match the one before, seconds. Default 0.012. */
  toleranceSeconds?: number;
  /** Mean rise over the spectrum, dB, that counts as an attack. Default 3. */
  onsetThreshold?: number;
}

/** Copied before the attack, seconds. */
const PRE = 0.002;

/** The channels stretched and shifted as `warp` says; each comes out warp.outLength long. */
export function drumsShift(channels: readonly Float32Array[], sampleRate: number, warp: TimeWarp, opts: DrumsOptions = {}): Float32Array[] {
  const onsets = findOnsets(channels, sampleRate, opts.onsetThreshold ?? ONSET_THRESHOLD);
  return stretchHits(channels, sampleRate, warp, onsets, opts).map((y) => warp.read(y));
}

/** The stretch alone: every channel to warp.stretchedLength, with the attacks at `onsets` copied. */
export function stretchHits(
  x: readonly Float32Array[],
  sampleRate: number,
  warp: TimeWarp,
  onsets: readonly number[],
  opts: Omit<DrumsOptions, 'onsetThreshold'>,
): Float32Array[] {
  const fade = Math.max(2, Math.round(((opts.frameSeconds ?? 0.024) * sampleRate) / 2));
  const tolerance = Math.round((opts.toleranceSeconds ?? 0.012) * sampleRate);
  const anchors = makeAnchors(warp, onsets, Math.round(PRE * sampleRate), Math.round((opts.attackSeconds ?? 0.04) * sampleRate));
  const y = x.map(() => new Float32Array(warp.stretchedLength));
  let pos = 0; // input position of the next output sample, o
  let o = 0;

  const copy = (n: number): void => {
    for (let c = 0; c < x.length; c++) y[c].set(x[c].subarray(pos, pos + n), o);
    pos += n;
    o += n;
  };
  /** Cross-fade over n samples from the running piece to the one at q, `alike` from 0 (unrelated) to 1. */
  const cross = (q: number, n: number, alike: number): void => {
    for (let i = 0; i < n; i++) {
      const up = 0.5 - 0.5 * Math.cos((Math.PI * (i + 0.5)) / n);
      const down = 1 - up;
      const g = 1 / Math.sqrt(up * up + down * down + 2 * alike * up * down);
      for (let c = 0; c < x.length; c++) y[c][o + i] = g * (down * x[c][pos + i] + up * x[c][q + i]);
    }
    pos = q + n;
    o += n;
  };

  withArena((m) => {
    const match = new Matcher(m, x, 'ncc', false);
    for (let s = 0; s + 1 < anchors.length; s++) {
      const a = anchors[s];
      const b = anchors[s + 1];
      copy(a.before + a.after);
      const end = b.u - b.before; // the next copy starts here, at input sample `to`
      const to = b.t - b.before;
      if (end - o === to - pos) {
        copy(end - o);
        continue;
      }
      const from = pos;
      const n = Math.min(fade, Math.floor((end - o) / 2), Math.floor((to - from) / 2));
      if (n === 0) {
        // Only in sounds of a few samples: no room for a fade.
        copy(Math.min(end - o, to - pos));
        pos = to;
        o = end;
        continue;
      }
      while (end - o >= 2 * n) {
        // A piece runs for n samples and then fades out over n more, all before the attack.
        const hi = Math.min(to - 2 * n, Math.round(between(warp, a, b, o)) + tolerance);
        const lo = Math.max(from, Math.min(hi, hi - 2 * tolerance));
        if (pos >= lo && pos <= hi) copy(n);
        else {
          const q = match.best(pos, n, lo, hi);
          cross(q, n, match.likeness(pos, q, n));
        }
      }
      const rest = end - o;
      const q = to - rest;
      if (rest > 0) {
        const last = Math.min(n, rest);
        cross(q, last, match.likeness(pos, q, last));
        copy(end - o);
      }
    }
  });
  return y;
}
