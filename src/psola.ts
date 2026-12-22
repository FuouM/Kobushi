/**
 * psola.ts — TD-PSOLA (Time-Domain Pitch-Synchronous Overlap-Add) pitch shift.
 *
 * Follows: E. Moulines and F. Charpentier, "Pitch-synchronous waveform
 * processing techniques for text-to-speech synthesis using diphones,"
 * Speech Communication 9(5–6):453–467, 1990.
 *
 * Outline:
 *   1. f0 track (the default tracker, f0.ts, unless one is given), interpolated to every sample.
 *   2. Analysis pitch marks: inside voiced regions one mark per period, placed
 *      on the waveform's dominant-polarity peak (an epoch proxy) near the mark
 *      predicted from the previous one; in unvoiced regions marks sit on a
 *      fixed hop.
 *   3. Each mark owns a grain windowed by an asymmetric Hann window reaching
 *      to its neighbouring marks (≈ 2 periods long).
 *   4. Synthesis marks are laid out at spacing T(t)/ratio(t); each takes the
 *      grain of the nearest analysis mark (grains are repeated when raising
 *      pitch, skipped when lowering it). Unvoiced grains are copied in place
 *      afterwards, weighted by (1 − voiced window coverage) so voiced/unvoiced
 *      boundaries cross-fade instead of doubling pulses.
 *
 * Because each grain is roughly one period of the vocal-tract impulse
 * response, the spectral envelope (formants) is kept while the pulse rate —
 * the pitch — changes. Quality drops for large downward shifts (grains no
 * longer overlap, so ringing is truncated) and when marks are inconsistent.
 *
 * Latency: needs the f0 of the current frame plus about one period of
 * look-ahead for grain extraction, so a streaming version can run at roughly
 * the tracker's frame + 2 periods (≈ 40–50 ms at 44.1 kHz with a causal
 * frame tracker such as YIN; the default SHS decodes its path offline).
 */

import { f0PerSample, type F0Track } from './yin.ts';
import { trackF0 } from './f0.ts';
import { taper, type WindowShape } from './windows.ts';
import { withArena, type Arena, type Block32 } from './wasm/signal.ts';

export interface PsolaOptions {
  /** Precomputed f0 track (frame-based). If omitted, the default tracker (`trackF0`) runs on the input. */
  f0Track?: F0Track;
  /** Mark spacing in unvoiced regions, seconds. Default 0.005. */
  unvoicedHop?: number;
  /** Precomputed analysis marks (e.g. found on another, time-aligned signal). */
  marks?: PitchMarks;
  /** Grain window shape (each half stretched to its own length). Default 'hann'. */
  window?: WindowShape;
  /**
   * Longest half-grain, in local periods: each grain reaches to its
   * neighbouring marks but no further than this. Default 1.5. Smaller values
   * (≈ 1) give drier, more separated pulses; larger ones keep more of the
   * ringing at big downward shifts.
   */
  maxGrainPeriods?: number;
  /**
   * Peak search window around the predicted next epoch, and the alignment
   * window of each regularised mark, ± this fraction of a period. Default 0.3.
   */
  markSearch?: number;
  /** Waveform polarity whose peaks become marks. Default 'auto' (the stronger one in voiced parts). */
  markPolarity?: 'auto' | 'positive' | 'negative';
  /**
   * Remove the period-to-period jitter of the peak picks (see
   * `regularizeMarks` and `alignMarks`). Default true; false gives the raw
   * peak picks (textbook PSOLA, rougher on real voice).
   */
  regularizeMarks?: boolean;
  /**
   * Which analysis grain each synthesis mark copies.
   * 'nearest' (default): the grain of the nearest analysis mark (grains are
   *   repeated or skipped).
   * 'interpolate': a cross-fade of the two analysis grains around the
   *   synthesis mark, weighted by its position between them (smoother
   *   timbre changes, slightly softer pulses).
   */
  grainSelection?: 'nearest' | 'interpolate';
  /**
   * Formant shift as a frequency ratio (1.2 ≈ +3 st of formants, a smaller /
   * younger-sounding vocal tract). Voiced grains are resampled by this factor
   * before they are overlap-added. Default 1 (formants kept).
   */
  formantShift?: number;
  /**
   * Place voiced grains at sub-sample positions. Rounded to whole samples,
   * the pulses jitter by up to half a sample, which fills the gaps between
   * high harmonics with noise, the more so the higher the pitch. Default
   * true; false gives whole-sample PSOLA (a little faster).
   */
  subSample?: boolean;
}

/** Options for `findPitchMarks`. */
export interface PitchMarkOptions {
  /** Default 0.3; see PsolaOptions.markSearch. */
  search?: number;
  /** Default 'auto'. */
  polarity?: 'auto' | 'positive' | 'negative';
  /** Default true. */
  regularize?: boolean;
}

export interface PitchMarks {
  /** Sample positions, strictly increasing. */
  positions: Int32Array;
  /** 1 if the mark lies in a voiced region. */
  voiced: Uint8Array;
  /** Local analysis period (samples) at each mark; the unvoiced hop for unvoiced marks. */
  period: Float32Array;
  /** Sub-sample part of each position (−0.5..0.5), from the marks' alignment; whole samples if absent. */
  fraction?: Float32Array;
}

/**
 * Place analysis pitch marks. `f0s` is per-sample f0 in Hz with 0 = unvoiced.
 */
export function findPitchMarks(
  x: Float32Array,
  sampleRate: number,
  f0s: Float32Array,
  unvoicedHop: number,
  opts: PitchMarkOptions = {},
): PitchMarks {
  const L = x.length;
  const search = opts.search ?? 0.3;
  // Pick the waveform polarity whose peaks are strongest in voiced parts.
  let sign: number;
  if (opts.polarity === 'positive') sign = 1;
  else if (opts.polarity === 'negative') sign = -1;
  else {
    let maxPos = 0;
    let maxNeg = 0;
    for (let i = 0; i < L; i++) {
      if (f0s[i] <= 0) continue;
      if (x[i] > maxPos) maxPos = x[i];
      if (-x[i] > maxNeg) maxNeg = -x[i];
    }
    sign = maxNeg > maxPos ? -1 : 1;
  }

  const pos: number[] = [];
  const voi: number[] = [];
  const per: number[] = [];
  let p = 0;
  let prevVoicedMark = -1;
  while (p < L) {
    const f = f0s[p];
    if (f > 0) {
      const T = sampleRate / f;
      let lo: number;
      let hi: number;
      if (prevVoicedMark >= 0) {
        // Search around the predicted next epoch.
        lo = Math.round(p - search * T);
        hi = Math.round(p + search * T);
        lo = Math.max(lo, prevVoicedMark + Math.round(0.5 * T));
      } else {
        // First mark of a voiced run: strongest peak within one period.
        lo = p;
        hi = Math.round(p + T);
      }
      lo = Math.max(0, lo);
      hi = Math.min(L - 1, hi);
      let best = lo;
      let bestV = -Infinity;
      for (let i = lo; i <= hi; i++) {
        const v = sign * x[i];
        if (v > bestV) {
          bestV = v;
          best = i;
        }
      }
      if (pos.length > 0 && best <= pos[pos.length - 1]) best = pos[pos.length - 1] + 1;
      if (best >= L) break;
      const Tm = f0s[best] > 0 ? sampleRate / f0s[best] : T;
      pos.push(best);
      voi.push(1);
      per.push(Tm);
      prevVoicedMark = best;
      p = Math.round(best + Tm);
    } else {
      if (pos.length > 0 && p <= pos[pos.length - 1]) p = pos[pos.length - 1] + 1;
      if (p >= L) break;
      pos.push(p);
      voi.push(0);
      per.push(unvoicedHop);
      prevVoicedMark = -1;
      p += unvoicedHop;
    }
  }
  const marks = {
    positions: Int32Array.from(pos),
    voiced: Uint8Array.from(voi),
    period: Float32Array.from(per),
    fraction: new Float32Array(pos.length),
  };
  if (opts.regularize ?? true) {
    regularizeMarks(marks, L);
    alignMarks(x, marks, search);
  }
  return marks;
}

/**
 * Make consecutive voiced marks sit at the same point of their periods: each
 * mark moves (within ± `search` of a period of its regularised position) to
 * where the period around it best matches the period around the previous
 * mark (normalised cross-correlation). Peak picks, even regularised, sit at a
 * slightly different point of each period (the input's own jitter plus the
 * pick's noise); grains cut around them put the pulses that far off their
 * synthesis marks, which is heard as roughness and crackling. On the real
 * take's melody retune this halves the output's period jitter (Praat jitter
 * 1.7 % → 0.9 %, the input's own 0.85 %).
 */
function alignMarks(x: Float32Array, marks: PitchMarks, search: number): void {
  withArena((m) => alignMarksIn(m, m.f32(x), marks, search));
}

function alignMarksIn(m: Arena, loaded: Block32, marks: PitchMarks, search: number): void {
  const x = loaded.data;
  const P = marks.positions;
  const V = marks.voiced;
  const F = marks.fraction!;
  const L = x.length;
  for (let k = 1; k < P.length; k++) {
    if (!V[k] || !V[k - 1]) continue;
    const T = marks.period[k];
    const half = Math.max(4, Math.round(T / 2));
    const a = P[k - 1];
    const maxLag = Math.max(1, Math.round(search * T));
    const lo = Math.max(a + 1, half, P[k] - maxLag);
    const hi = Math.min(L - 1 - half, P[k] + maxLag);
    if (a - half < 0 || lo > hi) continue;
    const len = 2 * half + 1;
    const ea = m.dot32(loaded, a - half, loaded, a - half, len);
    // Energy of the candidate period, slid by one sample per lag.
    let eb = m.dot32(loaded, lo - half, loaded, lo - half, len);
    let best = P[k];
    let bestR = -Infinity;
    // Correlations just before and after the best lag, for the parabola.
    let before = NaN;
    let after = NaN;
    let last = NaN;
    for (let b = lo; b <= hi; b++) {
      if (b > lo) eb += x[b + half] * x[b + half] - x[b - half - 1] * x[b - half - 1];
      const c = m.dot32(loaded, a - half, loaded, b - half, len);
      const r = c / Math.sqrt(ea * Math.max(0, eb) + 1e-20);
      if (r > bestR) {
        bestR = r;
        best = b;
        before = last;
        after = NaN;
      } else if (b === best + 1) after = r;
      last = r;
    }
    // Sub-sample position: this lag's fraction on top of the previous mark's.
    const curve = before - 2 * bestR + after;
    let f = F[k - 1] + (curve < 0 ? (0.5 * (before - after)) / curve : 0);
    const whole = Math.round(f);
    if (whole !== 0 && best + whole > a && best + whole < L) best += whole;
    f -= whole;
    P[k] = best;
    F[k] = f;
  }
}

/**
 * Remove period-to-period jitter of the peak picks. When a period has two
 * peaks of similar height the pick flips between them, so neighbouring marks
 * sit a third of a period apart in waveform phase; overlap-adding grains cut
 * around such marks places the pulses irregularly and the output sounds rough
 * (crackling). Within each voiced run the marks are laid on a grid that
 * advances by the median of the surrounding peak-to-peak intervals, and each
 * mark keeps the median of its 9 neighbours' offsets between peak and grid:
 * the marks follow the epochs on average and a smooth period from one period
 * to the next. `alignMarks` then fine-tunes them on the waveform.
 */
function regularizeMarks(marks: PitchMarks, L: number): void {
  const P = marks.positions;
  const V = marks.voiced;
  const M = P.length;
  let i = 0;
  while (i < M) {
    if (!V[i]) {
      i++;
      continue;
    }
    let j = i;
    while (j + 1 < M && V[j + 1]) j++;
    const n = j - i + 1;
    if (n >= 3) {
      // Grid step: the median of the 5 surrounding peak-to-peak intervals (a
      // flip lengthens one interval and shortens the next, so the median
      // ignores it while following real period changes).
      const grid = new Float64Array(n);
      const lag = new Float64Array(n);
      const iv: number[] = [];
      grid[0] = P[i];
      for (let q = 1; q < n; q++) {
        iv.length = 0;
        for (let r = Math.max(1, q - 2); r <= Math.min(n - 1, q + 2); r++) iv.push(P[i + r] - P[i + r - 1]);
        iv.sort((a, b) => a - b);
        grid[q] = grid[q - 1] + iv[iv.length >> 1];
        lag[q] = P[i + q] - grid[q];
      }
      const win: number[] = [];
      const out = new Int32Array(n);
      for (let q = 0; q < n; q++) {
        win.length = 0;
        for (let r = Math.max(0, q - 4); r <= Math.min(n - 1, q + 4); r++) win.push(lag[r]);
        win.sort((a, b) => a - b);
        out[q] = Math.round(grid[q] + win[win.length >> 1]);
      }
      for (let q = 0; q < n; q++) {
        const k = i + q;
        const lo = k > 0 ? P[k - 1] + 1 : 0;
        P[k] = Math.max(lo, Math.min(L - 1, out[q]));
      }
    }
    i = j + 1;
  }
  for (let k = 1; k < M; k++) if (P[k] <= P[k - 1]) P[k] = P[k - 1] + 1;
}

/**
 * One grain of the overlap-add: x around `src` (a window reaching `left`
 * samples before it and `right` after, both > 0) times `gain`, added at
 * `dst`. src and dst may lie between samples.
 */
export interface PsolaGrain {
  src: number;
  dst: number;
  left: number;
  right: number;
  gain: number;
}

/**
 * PSOLA's overlap-add, in order: the voiced grains (moved, resampled by
 * `formant`), then the unvoiced ones (in place, weighted by 1 − the voiced
 * grains' window sum).
 */
export interface PsolaGrains {
  voiced: PsolaGrain[];
  unvoiced: PsolaGrain[];
  shape: WindowShape;
  formant: number;
}

/**
 * TD-PSOLA pitch shift. `ratio` is a frequency ratio (2 = +12 semitones),
 * either constant or one value per input sample. Output length = input length.
 */
export function psolaShift(
  x: Float32Array,
  sampleRate: number,
  ratio: number | Float32Array,
  opts: PsolaOptions = {},
): Float32Array {
  const grains = psolaGrains(x, sampleRate, ratio, opts);
  return grains ? psolaRender(x, grains) : new Float32Array(x);
}

/** psolaShift's grains; null without pitch marks (the output is then the input). */
export function psolaGrains(x: Float32Array, sampleRate: number, ratio: number | Float32Array, opts: PsolaOptions = {}): PsolaGrains | null {
  const L = x.length;
  if (L === 0) return null;
  const hopU = Math.max(8, Math.round((opts.unvoicedHop ?? 0.005) * sampleRate));
  const track = opts.f0Track ?? trackF0(x, sampleRate);
  const f0s = f0PerSample(track, L);
  const marks = opts.marks ?? findPitchMarks(x, sampleRate, f0s, hopU, psolaMarkOptions(opts));
  const M = marks.positions.length;
  const shape = opts.window ?? 'hann';
  const capPeriods = opts.maxGrainPeriods ?? 1.5;
  const formant = opts.formantShift ?? 1;
  const interpolate = opts.grainSelection === 'interpolate';
  const exact = opts.subSample ?? true;
  const frac = (i: number) => (exact ? (marks.fraction?.[i] ?? 0) : 0);
  if (M === 0) return null;

  // Grain extents (left/right half-window lengths) per analysis mark.
  const left = new Float32Array(M);
  const right = new Float32Array(M);
  for (let i = 0; i < M; i++) {
    const m = marks.positions[i] + frac(i);
    const T = marks.period[i];
    const cap = marks.voiced[i] ? capPeriods * T : hopU;
    const dl = i > 0 ? m - marks.positions[i - 1] - frac(i - 1) : T;
    const dr = i < M - 1 ? marks.positions[i + 1] + frac(i + 1) - m : T;
    left[i] = Math.max(2, Math.min(dl, cap));
    right[i] = Math.max(2, Math.min(dr, cap));
  }

  const ratioAt = (t: number): number => {
    if (typeof ratio === 'number') return ratio;
    const i = Math.min(ratio.length - 1, Math.max(0, Math.round(t)));
    return ratio[i];
  };

  // Pass 1: lay out the voiced synthesis grains.
  const voiced: PsolaGrain[] = [];
  const grain = (src: number, dst: number, i: number, gain: number) => voiced.push({ src, dst, left: left[i], right: right[i], gain });
  const uvSrc: number[] = [];
  let ts = marks.positions[0];
  let k = 0; // index of nearest analysis mark
  while (ts < L) {
    while (k + 1 < M && Math.abs(marks.positions[k + 1] - ts) <= Math.abs(marks.positions[k] - ts)) k++;
    const m = marks.positions[k];
    if (marks.voiced[k]) {
      const r = Math.max(1e-3, ratioAt(ts));
      // 'interpolate': the two voiced marks around ts, if there are two.
      const k0 = marks.positions[k] <= ts ? k : k - 1;
      if (interpolate && k0 >= 0 && k0 + 1 < M && marks.voiced[k0] && marks.voiced[k0 + 1]) {
        const p0 = marks.positions[k0] + frac(k0);
        const p1 = marks.positions[k0 + 1] + frac(k0 + 1);
        const t = Math.min(1, Math.max(0, (ts - p0) / Math.max(1, p1 - p0)));
        const dst = exact ? ts : Math.round(ts);
        grain(p0, dst, k0, 1 - t);
        grain(p1, dst, k0 + 1, t);
        ts += ((1 - t) * marks.period[k0] + t * marks.period[k0 + 1]) / r;
      } else {
        grain(m + frac(k), exact ? ts : Math.round(ts), k, 1);
        ts += marks.period[k] / r;
      }
    } else {
      // Unvoiced: grains are copied in place (no pitch to shift), in pass 2.
      if (uvSrc.length === 0 || uvSrc[uvSrc.length - 1] !== k) uvSrc.push(k);
      ts = m + hopU;
      if (k + 1 < M) ts = Math.max(ts, marks.positions[k + 1]);
    }
  }
  // Pass 2: unvoiced grains fill in only where voiced grains leave room
  // (weight 1 − coverage), which cross-fades voiced/unvoiced boundaries and
  // avoids doubling a pulse that the voicing decision missed.
  const unvoiced = uvSrc.map((i) => ({ src: marks.positions[i], dst: marks.positions[i], left: left[i], right: right[i], gain: 1 }));
  return { voiced, unvoiced, shape, formant };
}

/** The overlap-add of `grains` on x. */
export function psolaRender(x: Float32Array, grains: PsolaGrains): Float32Array {
  const y = new Float32Array(x.length);
  const cov = new Float32Array(x.length); // window sum of voiced grains
  const { shape, formant } = grains;
  for (const g of grains.voiced) overlapAddGrain(x, y, g.src, g.dst, g.left, g.right, cov, null, shape, formant, g.gain);
  for (const g of grains.unvoiced) overlapAddGrain(x, y, g.src, g.dst, g.left, g.right, null, cov, shape, 1, g.gain);
  return y;
}

/** The pitch-mark options carried by PsolaOptions. */
export function psolaMarkOptions(opts: PsolaOptions): PitchMarkOptions {
  return { search: opts.markSearch, polarity: opts.markPolarity, regularize: opts.regularizeMarks };
}

/**
 * Add x[src-l .. src+r] (asymmetric window, Hann by default) times `gain`
 * into y centred at dst. If `covOut` is given the window is accumulated into
 * it; if `covIn` is given each sample is weighted by max(0, 1 − covIn).
 * `formant` ≠ 1 resamples the grain: output offset j reads the input at
 * src + j·formant, over half-lengths l/formant, r/formant. src and dst may lie
 * between samples: the grain is then read by windowed-sinc interpolation.
 */
function overlapAddGrain(
  x: Float32Array,
  y: Float32Array,
  src: number,
  dst: number,
  l: number,
  r: number,
  covOut: Float32Array | null,
  covIn: Float32Array | null,
  shape: WindowShape,
  formant: number,
  gain: number,
): void {
  const L = x.length;
  if (formant !== 1 || !Number.isInteger(src) || !Number.isInteger(dst)) {
    addFractionalGrain(x, y, src, dst, l, r, covOut, covIn, shape, formant, gain);
    return;
  }
  const li = Math.floor(l);
  const ri = Math.floor(r);
  for (let j = -li; j <= ri; j++) {
    const s = src + j;
    const d = dst + j;
    if (s < 0 || s >= L || d < 0 || d >= L) continue;
    let w = gain * taper(shape, j < 0 ? (Math.PI * j) / l : (Math.PI * j) / r);
    if (covOut) covOut[d] += w;
    if (covIn) w *= Math.max(0, 1 - covIn[d]);
    y[d] += w * x[s];
  }
}

/** Taps of the grain interpolation: x[i − GRAIN_TAPS/2 + 1 .. i + GRAIN_TAPS/2] around position i + u. */
export const GRAIN_TAPS = 16;
/** Sub-sample steps of its table. */
export const GRAIN_PHASES = 256;
let interpolator: Float64Array | undefined;

/** Hann-windowed sinc, one row of GRAIN_TAPS per phase (each sums to 1): GRAIN_PHASES + 1 rows, row p for u = p / GRAIN_PHASES. */
export function sincTable(): Float64Array {
  if (interpolator) return interpolator;
  const t = new Float64Array((GRAIN_PHASES + 1) * GRAIN_TAPS);
  for (let p = 0; p <= GRAIN_PHASES; p++) {
    let sum = 0;
    for (let q = 0; q < GRAIN_TAPS; q++) {
      const d = q - (GRAIN_TAPS / 2 - 1) - p / GRAIN_PHASES;
      const c = Math.abs(d) >= GRAIN_TAPS / 2 ? 0 : (d === 0 ? 1 : Math.sin(Math.PI * d) / (Math.PI * d)) * (0.5 + 0.5 * Math.cos((2 * Math.PI * d) / GRAIN_TAPS));
      t[p * GRAIN_TAPS + q] = c;
      sum += c;
    }
    for (let q = 0; q < GRAIN_TAPS; q++) t[p * GRAIN_TAPS + q] /= sum;
  }
  return (interpolator = t);
}

function addFractionalGrain(
  x: Float32Array,
  y: Float32Array,
  src: number,
  dst: number,
  l: number,
  r: number,
  covOut: Float32Array | null,
  covIn: Float32Array | null,
  shape: WindowShape,
  formant: number,
  gain: number,
): void {
  const L = x.length;
  const table = sincTable();
  const lo = l / formant;
  const ro = r / formant;
  const end = Math.min(L - 1, Math.floor(dst + ro));
  for (let d = Math.max(0, Math.ceil(dst - lo)); d <= end; d++) {
    const j = d - dst;
    const sp = src + j * formant;
    let i = Math.floor(sp);
    let p = Math.round((sp - i) * GRAIN_PHASES) * GRAIN_TAPS;
    if (i < 0 || i >= L) continue;
    i -= GRAIN_TAPS / 2 - 1;
    let v = 0;
    if (i >= 0 && i + GRAIN_TAPS <= L) for (let q = 0; q < GRAIN_TAPS; q++) v += table[p++] * x[i + q];
    else for (let q = 0; q < GRAIN_TAPS; q++) v += table[p++] * (x[i + q] ?? 0);
    let w = gain * taper(shape, j < 0 ? (Math.PI * j) / lo : (Math.PI * j) / ro);
    if (covOut) covOut[d] += w;
    if (covIn) w *= Math.max(0, 1 - covIn[d]);
    y[d] += w * v;
  }
}
