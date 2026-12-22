/**
 * cycle-plane.ts — pitch shift that moves only what neighbouring pitch cycles
 * share. Made for this library; experimental, not registered in index.ts.
 *
 * PSOLA and LPC-PSOLA copy the nearest two-period grain to each new mark. The
 * grain's place is known only to its mark's accuracy, a grain copied twice
 * brings its breath along twice (a noise repeated at the period is a tone),
 * and the source jumps from one grain to the next. Here the LPC residual e is
 * seen as a surface u(j, φ), cycle number j by phase φ within the cycle, as in
 * waveform interpolation coding (Kleijn 1993). Averaged over a few cycles j at
 * constant φ, the surface splits into a periodic source, which changes slowly
 * from cycle to cycle, and a rest: breath, bursts, irregularities. The two are
 * then moved separately, and at ratio 1 they add up to the input again.
 *
 * Steps:
 *   1. A synthesis filter 1/A(z) and the residual e (lpc.ts). A is fitted to
 *      WORLD's CheapTrick envelope instead of to the frame itself: for a high
 *      voice, plain LPC follows single harmonics, and a new harmonic that
 *      falls on such a peak takes over the pitch.
 *   2. The pitch marks of e (psola.ts, lpc.ts) are the integers of the cycle
 *      phase Φ(n), linear in between; Φ'(n) = Σ ratio·ΔΦ is the new phase.
 *   3. Cycle mean at phase distance s: M(n, s) = Σ_j w(j + s)·e at phase
 *      Φ(n) + j + s, w a Hann weight over ± `cycles` cycles that sums to 1.
 *      The rest is e − M(n, 0).
 *   4. A new pulse stands wherever Φ' is an integer, at old phase p, between
 *      samples and between the old pulses: M(n, −p) under a Hann window of one
 *      old period on each side. It is a blend of the pulses around p, weighted
 *      by their distance, so the source changes smoothly from pulse to pulse.
 *   5. The rest is re-timed to the new periods (retime.ts), or kept in place.
 *   6. Both through the synthesis filter.
 * A pulse keeps its length in time, so the spectrum between the harmonics is
 * read by frequency, as in PSOLA, and the formants stay.
 *
 * Known limits: needs a reliable f0 track, one voice and marks that hold their
 * place in the cycle (creak and hoarse voice break this); a timbre that
 * changes faster than the averaging goes to the rest; a voiced run of fewer
 * than two cycles is left alone; far below the input's pitch the source has
 * gaps between its pulses, which only the filter's ringing fills. No formant
 * shift. Offline: the default f0 tracker and the marks look at the whole
 * signal.
 *
 *   W. B. Kleijn, "Encoding speech using prototype waveforms," IEEE Trans.
 *     Speech and Audio Processing 1(4):386–399, 1993.
 *   M. Morise, "CheapTrick, a spectral envelope estimator for high-quality
 *     speech synthesis," Speech Communication 67:1–7, 2015.
 */

import { trackF0 } from '../f0.ts';
import { irfftHalf } from '../fft.ts';
import { levinson, lpcBlockCoefficients, lpcLayout, lpcResidualMarks, lpcSynthesise, LPC_NOISE_FLOOR, preEmphasise, type LpcLayout } from '../lpc.ts';
import type { PitchMarks } from '../psola.ts';
import { SincReader } from '../resample.ts';
import { retimeResidual } from '../retime.ts';
import { withArena } from '../wasm/signal.ts';
import { cheapTrick, getFFTSizeForCheapTrick } from '../world/cheaptrick.ts';
import { f0PerSample, type F0Track } from '../yin.ts';

export interface CyclePlaneOptions {
  /** Precomputed f0 track. If omitted, the default tracker (`trackF0`) runs on the input. */
  f0Track?: F0Track;
  /**
   * Half-width of the cycle mean, in cycles, an integer ≥ 2. Default 2. More
   * cycles leave less noise in the periodic source and follow changes of the
   * voice less closely.
   */
  cycles?: number;
  /**
   * What the cycle mean leaves out. 'pitch-sync' (default): re-timed with the
   * new periods in voiced stretches. 'keep': added back in place.
   */
  rest?: 'pitch-sync' | 'keep';
  /**
   * Scale the pulses by 1/√ratio, so that more of them per second are not
   * louder (as whisp and hnm; psola and lpc don't). Default true.
   */
  loudnessCompensation?: boolean;
}

const TWO_PI = 2 * Math.PI;
/** Sinc half-width of the reads, zero crossings (as whisp.ts). */
const READ = { halfWidth: 8 };
/** Samples per read. */
const CHUNK = 4096;

/** One voiced run: `knots[k]` is the (fractional) sample where the cycle phase is k. */
interface Run {
  knots: Float64Array;
  /** First sample of the run. */
  start: number;
  /** Cycle phase Φ per sample, and one value past the end. */
  phase: Float64Array;
}

/** Step 1: reflection coefficients per LPC frame, an all-pole fit to the CheapTrick envelope there. */
function envelopeFilters(xp: Float64Array, sampleRate: number, track: F0Track, layout: LpcLayout): Float64Array[] {
  const f0s = f0PerSample(track, xp.length);
  const seconds = new Float64Array(layout.frames);
  const f0 = new Float64Array(layout.frames);
  for (let f = 0; f < layout.frames; f++) {
    seconds[f] = (f * layout.hop) / sampleRate;
    f0[f] = f0s[Math.min(xp.length - 1, f * layout.hop)];
  }
  const size = getFFTSizeForCheapTrick(sampleRate);
  const zero = new Float64Array(size / 2 + 1);
  const r = new Float64Array(size);
  const re = new Float64Array(size);
  const im = new Float64Array(size);
  return cheapTrick(Float32Array.from(xp), sampleRate, seconds, f0, { fftSize: size }).map((power) => {
    irfftHalf(power, zero, size, r, re, im);
    r[0] *= 1 + LPC_NOISE_FLOOR;
    return levinson(r, layout.order).k;
  });
}

/** The residual: the inverse of `lpcSynthesise` with the same coefficients. */
function inverseFilter(xp: Float64Array, coeffs: Float64Array[], layout: LpcLayout): Float32Array {
  const { order: p, subBlock } = layout;
  const e = new Float32Array(xp.length);
  withArena((m) => {
    const padded = m.f64(p + xp.length);
    const reversed = m.f64(p + 1);
    padded.data.set(xp, p);
    for (let n = 0; n < e.length; n++) {
      if (n % subBlock === 0) {
        const a = coeffs[n / subBlock];
        for (let j = 0; j <= p; j++) reversed.data[p - j] = a[j];
      }
      e[n] = m.dot64(reversed, 0, padded, n, p + 1);
    }
  });
  return e;
}

/**
 * Step 2: the voiced runs of `marks`, each extended by one cycle at both ends
 * (where the shifted source fades in and out) if that stays clear of the run
 * before and of the signal's ends.
 */
function voicedRuns(marks: PitchMarks, length: number): Run[] {
  const { positions, voiced, period, fraction } = marks;
  const at = (i: number) => positions[i] + (fraction ? fraction[i] : 0);
  const runs: Run[] = [];
  let free = 0; // where the last run ended
  for (let i = 0; i < positions.length; i++) {
    if (!voiced[i]) continue;
    const first = i;
    while (i + 1 < positions.length && voiced[i + 1]) i++;
    const knots: number[] = [];
    if (at(first) - period[first] >= free) knots.push(at(first) - period[first]);
    for (let j = first; j <= i; j++) if (at(j) >= free) knots.push(at(j));
    if (at(i) + period[i] <= length - 1) knots.push(at(i) + period[i]);
    if (knots.length < 3) continue;
    free = knots[knots.length - 1];
    const start = Math.ceil(knots[0]);
    const phase = new Float64Array(Math.min(length - 1, Math.floor(free)) - start + 2);
    let k = 0;
    for (let s = 0; s < phase.length; s++) {
      while (k + 2 < knots.length && knots[k + 1] <= start + s) k++;
      phase[s] = k + (start + s - knots[k]) / (knots[k + 1] - knots[k]);
    }
    runs.push({ knots: Float64Array.from(knots), start, phase });
  }
  return runs;
}

/** Fade over the first and the last of a run's `cycles` cycles; 0 outside. */
function edge(phase: number, cycles: number): number {
  const d = Math.min(phase, cycles - phase);
  if (d <= 0) return 0;
  return d >= 1 ? 1 : 0.5 - 0.5 * Math.cos(Math.PI * d);
}

/**
 * Step 3: M(n, shift) for the run's samples lo ≤ n < hi, times the run's fade.
 * Cycles near the run's ends count less, and those outside not at all.
 */
function cycleMean(reader: SincReader, run: Run, lo: number, hi: number, shift: number, half: number): Float64Array {
  const { knots, phase } = run;
  const cycles = knots.length - 1;
  const mean = new Float64Array(hi - lo);
  const weight = new Float64Array(hi - lo);
  const tau = reader.tau.data;
  const read = reader.out.data;
  for (let j = Math.floor(-half - shift) + 1; j + shift < half; j++) {
    const d = j + shift;
    const w = 1 + Math.cos((Math.PI * d) / half);
    let k = 0;
    for (let s = lo; s < hi; s += CHUNK) {
      const n = Math.min(CHUNK, hi - s);
      for (let i = 0; i <= n; i++) {
        const p = phase[s + i] + d;
        while (k + 1 < cycles && p >= k + 1) k++;
        tau[i] = knots[k] + (p - k) * (knots[k + 1] - knots[k]);
      }
      reader.read(n);
      for (let i = 0; i < n; i++) {
        const v = w * edge(phase[s + i] + d, cycles);
        mean[s - lo + i] += v * read[i];
        weight[s - lo + i] += v;
      }
    }
  }
  for (let i = 0; i < mean.length; i++) mean[i] *= edge(phase[lo + i], cycles) / weight[i];
  return mean;
}

/**
 * Cycle-plane pitch shift. `ratio` is a frequency ratio (2 = +12 semitones),
 * constant or one value per input sample. Output length = input length.
 */
export function cyclePlaneShift(x: Float32Array, sampleRate: number, ratio: number | Float32Array, opts: CyclePlaneOptions = {}): Float32Array {
  const L = x.length;
  if (typeof ratio !== 'number' && ratio.length !== L) throw new Error('ratio curve must match input length');
  if (!(typeof ratio === 'number' ? [ratio] : ratio).every((r) => r > 0 && r < Infinity)) throw new RangeError('ratio must be positive and finite');
  const half = opts.cycles ?? 2;
  if (!Number.isInteger(half) || half < 2) throw new RangeError('cycles must be an integer ≥ 2');
  if (L === 0) return new Float32Array(0);
  const loudness = opts.loudnessCompensation ?? true;
  const ratioAt = (n: number) => (typeof ratio === 'number' ? ratio : ratio[Math.min(L - 1, n)]);

  // 1. Filter and residual.
  const track = opts.f0Track ?? trackF0(x, sampleRate);
  // Fitted to the smooth envelope, so no harmonic locking: the textbook order fits it closer than lpc's default.
  const layout = lpcLayout(L, sampleRate, { order: Math.round(sampleRate / 1000) + 4 });
  const xp = preEmphasise(x, layout.preEmphasis);
  const coeffs = lpcBlockCoefficients(envelopeFilters(xp, sampleRate, track, layout), layout);
  const e = inverseFilter(xp, coeffs, layout);

  // 2. Cycle phases.
  const marks = lpcResidualMarks(x, e, sampleRate, track);
  if (!marks) throw new Error('cycle-plane: no pitch marks');
  const runs = voicedRuns(marks, L);

  const pulses = new Float32Array(L);
  let rest: Float64Array = Float64Array.from(e);
  const phiA = new Float64Array(L);
  const phiS = new Float64Array(L);
  const active = new Uint8Array(L);
  withArena((m) => {
    const reader = new SincReader(m, e, CHUNK, READ);
    for (const run of runs) {
      const { start, phase } = run;
      const n = phase.length - 1;
      // 3. The periodic source in place; the rest is what it leaves.
      const still = cycleMean(reader, run, 0, n, 0, half);
      for (let s = 0; s < n; s++) rest[start + s] -= still[s];

      // 4. New pulses. `ahead` is Φ' − Φ, exactly 0 at ratio 1.
      let ahead = 0;
      let next = 0; // the next pulse's number, Φ' there
      let lo = 0;
      for (let s = 0; s <= n; s++) {
        const r = ratioAt(start + s);
        const step = s > 0 ? phase[s] - phase[s - 1] : 0;
        const before = ahead;
        ahead += (r - 1) * step;
        if (s < n) {
          phiA[start + s] = TWO_PI * phase[s];
          phiS[start + s] = TWO_PI * (phase[s] + ahead);
          active[start + s] = 1;
        }
        for (; next <= phase[s] + ahead; next++) {
          // Old phase of the pulse, between samples s − 1 and s.
          const t = s > 0 ? (next - phase[s - 1] - before) / (r * step) : 0;
          const p = next - before - t * (ahead - before);
          while (lo < n && phase[lo] <= p - 1) lo++;
          let hi = lo;
          while (hi < n && phase[hi] < p + 1) hi++;
          const pulse = cycleMean(reader, run, lo, hi, -p, half);
          const gain = loudness ? 1 / Math.sqrt(r) : 1;
          for (let i = lo; i < hi; i++) pulses[start + i] += gain * (0.5 + 0.5 * Math.cos(Math.PI * (phase[i] - p))) * pulse[i - lo];
        }
      }
    }
  });

  // 5. and 6.
  if ((opts.rest ?? 'pitch-sync') === 'pitch-sync') rest = retimeResidual(rest, phiA, phiS, active, L);
  for (let n = 0; n < L; n++) pulses[n] += rest[n];
  return lpcSynthesise(pulses, coeffs, layout, null);
}
