/**
 * f0-path.ts — Viterbi selection of one pitch candidate per frame, as in
 * P. Boersma, "Accurate short-term analysis of the fundamental frequency and
 * the harmonics-to-noise ratio of a sampled sound," IFA Proceedings 17
 * (1993) 97–110 (the path finder Praat uses for its autocorrelation, cross-
 * correlation and SHS pitch analyses).
 *
 * Each frame offers candidates (frequency, strength); frequency 0 is the
 * unvoiced candidate. The path maximises Σ strength − Σ transition cost, with
 *   voiced ↔ unvoiced:  voicedUnvoicedCost
 *   voiced → voiced:    octaveJumpCost · |log2(f₁ / f₂)|
 * both scaled by 0.01 s / timeStep so the costs do not depend on the hop.
 */

import type { F0Track } from './yin.ts';

export interface PitchCandidate {
  /** Hz; 0 = unvoiced. */
  f: number;
  strength: number;
}

export interface PathCosts {
  /** Default 0.35. */
  octaveJumpCost?: number;
  /** Default 0.14. */
  voicedUnvoicedCost?: number;
}

/** Best path through the candidate lists; returns an F0Track (f0 = 0 where unvoiced is chosen). */
export function viterbiPath(
  frames: PitchCandidate[][],
  hop: number,
  sampleRate: number,
  costs: PathCosts = {},
): F0Track {
  const n = frames.length;
  const scale = 0.01 / (hop / sampleRate);
  const jump = (costs.octaveJumpCost ?? 0.35) * scale;
  const vu = (costs.voicedUnvoicedCost ?? 0.14) * scale;
  const transition = (a: number, b: number) => {
    if (a === 0 && b === 0) return 0;
    if (a === 0 || b === 0) return vu;
    return jump * Math.abs(Math.log2(a / b));
  };
  let score = frames[0]?.map((c) => c.strength) ?? [];
  const back: Int32Array[] = [];
  for (let t = 1; t < n; t++) {
    const prev = frames[t - 1];
    const cur = frames[t];
    const next = new Array<number>(cur.length);
    const bp = new Int32Array(cur.length);
    for (let j = 0; j < cur.length; j++) {
      let best = -Infinity;
      let arg = 0;
      for (let i = 0; i < prev.length; i++) {
        const v = score[i] - transition(prev[i].f, cur[j].f);
        if (v > best) {
          best = v;
          arg = i;
        }
      }
      next[j] = best + cur[j].strength;
      bp[j] = arg;
    }
    back.push(bp);
    score = next;
  }
  const f0 = new Float32Array(n);
  const voiced = new Uint8Array(n);
  const aperiodicity = new Float32Array(n);
  if (n === 0) return { f0, voiced, aperiodicity, hop, sampleRate };
  let k = score.indexOf(Math.max(...score));
  for (let t = n - 1; t >= 0; t--) {
    const c = frames[t][k];
    f0[t] = c.f;
    voiced[t] = c.f > 0 ? 1 : 0;
    aperiodicity[t] = c.f > 0 ? Math.max(0, 1 - c.strength) : 1;
    if (t > 0) k = back[t - 1][k];
  }
  // Unvoiced frames keep the nearest voiced estimate in f0 (F0Track convention).
  let last = 0;
  for (let t = 0; t < n; t++) {
    if (voiced[t]) last = f0[t];
    else f0[t] = last;
  }
  // Frames before the first voiced one take its value.
  const firstVoiced = voiced.indexOf(1);
  if (firstVoiced > 0) f0.fill(f0[firstVoiced], 0, firstVoiced);
  return { f0, voiced, aperiodicity, hop, sampleRate };
}
