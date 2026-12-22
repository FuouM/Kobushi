/**
 * oscillators.ts — additive synthesis of a harmonic voice, shared by hnm.ts
 * and whisp.ts: harmonic k is a_k(n)·cos(k·φ(n) + ψ_k(n)), with a and ψ
 * linear between frame centres (ψ along the shorter way round) and one
 * fundamental phase φ(n). The sum runs in the oscillator bank kernel
 * (wasm/kernels.ts): rotating phasors, no trigonometry per harmonic.
 */

import { princArg } from './fft.ts';
import { withArena } from './wasm/signal.ts';

/** A frame's harmonics 1..K at index k − 1: amplitudes and phases ψ_k relative to k·φ. */
export interface HarmonicFrame {
  amp: Float64Array;
  rel: Float64Array;
}

/**
 * Sum the harmonics over n samples. Frame l is centred on sample l·hop;
 * `frame(l)` is called once per frame, in order, for every l from 0 to
 * ⌈n / hop⌉, and may have at most `maxHarmonics` harmonics; a frame outside
 * the analysed ones is undefined. A harmonic missing on one side of a segment
 * fades in or out. `phase(l, t)` is φ at sample l·hop + t, 0 ≤ t < hop.
 */
export function harmonicSum(
  n: number,
  hop: number,
  maxHarmonics: number,
  frame: (l: number) => HarmonicFrame | undefined,
  phase: (l: number, t: number) => number,
): Float64Array {
  const out = new Float64Array(n);
  const W = (maxHarmonics + 3) & ~3;
  if (n === 0 || W === 0) return out;
  return withArena((m) => {
    const state = m.f64(6 * W);
    const c1 = m.f64(hop);
    const s1 = m.f64(hop);
    const seg = m.f64(hop);
    const S = state.data;
    let A = frame(0);
    for (let l = 0; l * hop < n; l++) {
      const B = frame(l + 1);
      const KA = A?.amp.length ?? 0;
      const KB = B?.amp.length ?? 0;
      // Harmonics up to the last one that sounds.
      let K = Math.max(KA, KB);
      while (K > 0 && !(K <= KA && A!.amp[K - 1] !== 0) && !(K <= KB && B!.amp[K - 1] !== 0)) K--;
      if (K > 0) {
        for (let k = 0; k < K; k++) {
          const a0 = k < KA ? A!.amp[k] : 0;
          const a1 = k < KB ? B!.amp[k] : 0;
          const p0 = k < KA ? A!.rel[k] : B!.rel[k];
          const p1 = k < KB ? B!.rel[k] : p0;
          const dp = princArg(p1 - p0) / hop;
          S[k] = a0;
          S[W + k] = (a1 - a0) / hop;
          S[2 * W + k] = Math.cos(p0);
          S[3 * W + k] = Math.sin(p0);
          S[4 * W + k] = Math.cos(dp);
          S[5 * W + k] = Math.sin(dp);
        }
        const Kp = (K + 3) & ~3;
        for (let k = K; k < Kp; k++) for (let r = 0; r < 6; r++) S[r * W + k] = 0;
        const start = l * hop;
        const len = Math.min(hop, n - start);
        for (let t = 0; t < len; t++) {
          const p = phase(l, t);
          c1.data[t] = Math.cos(p);
          s1.data[t] = Math.sin(p);
        }
        m.bank(seg, c1, s1, len, state, W, Kp);
        out.set(seg.data.subarray(0, len), start);
      }
      A = B;
    }
    return out;
  });
}
