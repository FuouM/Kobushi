/**
 * retime.ts — pitch-synchronous re-timing of a residual (the part of the
 * signal a harmonic model leaves out), shared by whisp.ts and hnm.ts.
 *
 * Harmonic + residual shifters resynthesise the harmonics at the new pitch but
 * add the residual back. In voiced speech the residual is not stationary
 * noise: it holds each glottal pulse's high-frequency burst and whatever
 * harmonic energy the analysis missed, at the old pulse times. Left in place
 * those bursts sit between the new pulses and are heard as crackling and a
 * faint voice at the old pitch; re-timed, they follow the new periods.
 */

const TWO_PI = 2 * Math.PI;

/**
 * Pitch-synchronous re-timing of the residual: a synthesis mark wherever the
 * shifted fundamental phase crosses 2π·m, an analysis mark wherever the
 * original one does; each synthesis mark takes a Hann grain of two local
 * synthesis periods from around the nearest analysis mark. Where no grain
 * lands the residual is kept.
 */
export function retimeResidual(res: Float64Array, phiA: Float64Array, phiS: Float64Array, active: Uint8Array, n: number): Float64Array {
  const marks = (phi: Float64Array): number[] => {
    const m: number[] = [];
    for (let s = 1; s < n; s++) {
      if (!active[s] || !active[s - 1]) continue;
      if (Math.floor(phi[s] / TWO_PI) !== Math.floor(phi[s - 1] / TWO_PI)) m.push(s);
    }
    return m;
  };
  const am = marks(phiA);
  const sm = marks(phiS);
  // Overlapping grains read from the same offset (a − s) add coherently and are
  // normalised by their summed window; grains from different offsets hold
  // different noise and add in power, so they are normalised by the root of the
  // summed squares. At ratio 1 every grain has offset 0 and the residual is
  // rebuilt exactly; elsewhere the noise keeps its level through the cross-fades.
  const acc = new Float64Array(n);
  const groupOff = new Int32Array(n).fill(-0x7fffffff);
  const groupW = new Float64Array(n);
  const closedSq = new Float64Array(n);
  let j = 0;
  for (const s of sm) {
    while (j + 1 < am.length && Math.abs(am[j + 1] - s) <= Math.abs(am[j] - s)) j++;
    if (am.length === 0) break;
    const a = am[j];
    const off = a - s;
    const dphi = s + 1 < n ? phiS[s + 1] - phiS[s] : phiS[s] - phiS[s - 1];
    const T = dphi > 1e-6 ? TWO_PI / dphi : 0;
    const half = Math.max(2, Math.min(4096, Math.round(T)));
    for (let d = -half + 1; d < half; d++) {
      const o = s + d;
      const i = a + d;
      if (o < 0 || o >= n || i < 0 || i >= n) continue;
      const w = 0.5 + 0.5 * Math.cos((Math.PI * d) / half);
      acc[o] += w * res[i];
      if (groupOff[o] === off) {
        groupW[o] += w;
      } else {
        closedSq[o] += groupW[o] * groupW[o];
        groupOff[o] = off;
        groupW[o] = w;
      }
    }
  }
  const out = new Float64Array(n);
  for (let s = 0; s < n; s++) {
    const norm = Math.sqrt(closedSq[s] + groupW[s] * groupW[s]);
    out[s] = norm > 1e-3 ? acc[s] / norm : res[s];
  }
  return out;
}
