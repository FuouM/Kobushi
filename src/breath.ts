/**
 * breath.ts — breath remodulation: move the pulsing of a voice's noise to a
 * new pitch without moving the noise. Made for this library.
 *
 * Breath in a voiced sound is not steady: air rushes through the glottis once
 * per period, so its level pulses at f0. A harmonic + residual shifter that
 * adds the residual back unchanged leaves that pulsing at the old pitch; one
 * that copies grains of it to the new pulses (retime.ts) repeats or drops
 * stretches of noise, and a noise repeated at the period is a tone.
 *
 * Here the noise stays where it is and only its gain changes:
 *   1. The residual above ~1.5 kHz is taken (zero-phase split; below it, what
 *      is left is mostly harmonics the model missed, not breath).
 *   2. Its power is averaged against the fundamental's phase θ: with
 *      c_m = ⟨r² e^{−imθ}⟩ / ⟨r²⟩, m = 1, 2, over a sliding 50 ms Hann
 *      window, the pulsing is G²(θ) = 1 + 2 Re(c₁e^{iθ} + c₂e^{2iθ}).
 *   3. Every sample is multiplied by G(θ_new) / G(θ_old).
 * At ratio 1 the gain is 1 and the residual comes back unchanged. The pulsing
 * keeps its place within the period, so the breath stays aligned with the
 * glottal pulses of a synthesis that keeps the source phase (whisp.ts).
 *
 * Pulsed noise as part of a voice model: Stylianou 2001 (time envelope of the
 * noise part), Mehta & Quatieri 2005. Dividing out the measured pulsing and
 * putting it back at another phase is, as far as I know, new.
 *
 *   D. Mehta, T. F. Quatieri, "Synthesis, analysis, and pitch modification of
 *     the breathy vowel," IEEE WASPAA 2005, 199–202.
 */

const SPLIT_HZ = 1500;
const WINDOW_SECONDS = 0.05;
/** Floor on G²: measured pulsing never silences the noise completely. */
const FLOOR = 0.1;
/** Bound on the gain. */
const MAX_GAIN = 2;

/** Zero-phase one-pole low-pass (forward and backward). */
function lowpass(x: Float64Array, a: number): Float64Array {
  const y = new Float64Array(x.length);
  let s = 0;
  for (let i = 0; i < x.length; i++) y[i] = s += a * (x[i] - s);
  s = 0;
  for (let i = x.length - 1; i >= 0; i--) y[i] = s += a * (y[i] - s);
  return y;
}

/** The pulsing of a noise against a phase: complex c₁, c₂ every `hop` samples. */
export interface Pulsing {
  hop: number;
  c: Float64Array[];
}

/** Step 2: c₁ and c₂ of `noise` against the phase `phi`, where `active`. */
export function measurePulsing(noise: Float64Array, phi: Float64Array, active: Uint8Array, sampleRate: number): Pulsing {
  const n = noise.length;
  const hop = Math.max(1, Math.round(0.005 * sampleRate));
  // Sums per block of one hop, then a Hann-weighted average of blocks.
  const blocks = Math.ceil(n / hop);
  const sums = Array.from({ length: 5 }, () => new Float64Array(blocks));
  for (let b = 0; b < blocks; b++) {
    const end = Math.min(n, (b + 1) * hop);
    for (let s = b * hop; s < end; s++) {
      if (!active[s]) continue;
      const p = noise[s] * noise[s];
      const c = Math.cos(phi[s]);
      const d = Math.sin(phi[s]);
      sums[0][b] += p;
      sums[1][b] += p * c;
      sums[2][b] -= p * d;
      sums[3][b] += p * (c * c - d * d);
      sums[4][b] -= p * 2 * c * d;
    }
  }
  const half = Math.max(1, Math.round((WINDOW_SECONDS * sampleRate) / hop / 2));
  const c = Array.from({ length: 4 }, () => new Float64Array(blocks + 1));
  // Value j belongs to the block edge j·hop.
  for (let j = 0; j <= blocks; j++) {
    const acc = [0, 0, 0, 0, 0];
    for (let d = -half; d < half; d++) {
      const b = j + d;
      if (b < 0 || b >= blocks) continue;
      const w = 0.5 + 0.5 * Math.cos((Math.PI * (d + 0.5)) / half);
      for (let q = 0; q < 5; q++) acc[q] += w * sums[q][b];
    }
    if (acc[0] > 0) for (let q = 0; q < 4; q++) c[q][j] = acc[q + 1] / acc[0];
  }
  return { hop, c };
}

/** The high part of a residual, whose pulsing is measured and moved. */
export function breathBand(res: Float64Array, sampleRate: number): Float64Array {
  const low = lowpass(res, 1 - Math.exp((-2 * Math.PI * SPLIT_HZ) / sampleRate));
  return low.map((v, i) => res[i] - v);
}

/** Steps 1 to 3: `res` with its pulsing moved from phase `phiA` to phase `phiS` where `active`. */
export function remodulateBreath(res: Float64Array, phiA: Float64Array, phiS: Float64Array, active: Uint8Array, sampleRate: number): Float64Array {
  const high = breathBand(res, sampleRate);
  const { hop, c } = measurePulsing(high, phiA, active, sampleRate);
  const out = Float64Array.from(res);
  for (let s = 0; s < res.length; s++) {
    if (!active[s]) continue;
    const j = Math.floor(s / hop);
    const u = s / hop - j;
    const at = (q: number) => (1 - u) * c[q][j] + u * c[q][j + 1];
    const a = at(0);
    const b = at(1);
    const d = at(2);
    const e = at(3);
    const power = (phi: number) => {
      const x = Math.cos(phi);
      const y = Math.sin(phi);
      return Math.max(FLOOR, 1 + 2 * (a * x - b * y + d * (x * x - y * y) - e * 2 * x * y));
    };
    out[s] += high[s] * (Math.min(MAX_GAIN, Math.sqrt(power(phiS[s]) / power(phiA[s]))) - 1);
  }
  return out;
}
