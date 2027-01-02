/**
 * time-warp.ts — where the sound of a stretch + resample shifter goes, for a
 * pitch ratio and a time ratio together (mix.ts, drums.ts).
 *
 * The input (time t) is stretched to an intermediate signal (time u), which
 * the resampler reads `ratio` times faster to give the output (time o):
 *   o = timeRatio·t,   u(t) = timeRatio·Σ_{m<t} ratio(m),
 * so the output is timeRatio times longer and every frequency × ratio. This is
 * resample.ts's time map with a time ratio on top.
 *
 * Attacks are not stretched. An `Anchor` marks a stretch of input around an
 * attack that goes to the intermediate signal at speed 1, with the attack
 * itself exactly where the map puts it; the speed between two anchors makes up
 * for it (cf. Duxbury, Davies & Sandler, "Improved time-scaling of musical
 * audio using phase locking at transients," AES 112th Convention, 2002).
 */

import { invertTimeMap, resampleAt, resampleByStep, timeMap } from './resample.ts';

export class TimeWarp {
  /** Input length, samples. */
  readonly length: number;
  /** Output length: round(length·timeRatio). */
  readonly outLength: number;
  /** Length of the intermediate signal. */
  readonly stretchedLength: number;
  private readonly ratio: number | Float32Array;
  private readonly timeRatio: number;
  private readonly tau: Float64Array | null;

  constructor(length: number, ratio: number | Float32Array, timeRatio: number) {
    this.length = length;
    this.ratio = ratio;
    this.timeRatio = timeRatio;
    this.outLength = Math.round(length * timeRatio);
    this.tau = typeof ratio === 'number' ? null : timeMap(ratio);
    this.stretchedLength = Math.ceil(this.at(length));
  }

  /** Intermediate time of input time t, 0 ≤ t ≤ length. */
  at(t: number): number {
    if (!this.tau) return t * this.speed;
    const i = Math.min(this.length - 1, Math.floor(t));
    return this.timeRatio * (this.tau[i] + (t - i) * (this.tau[i + 1] - this.tau[i]));
  }

  /** Input time of intermediate time u. */
  inverse(u: number): number {
    return this.tau ? invertTimeMap(this.tau, u / this.timeRatio) : u / this.speed;
  }

  /** The pitch ratio at input time t. */
  ratioAt(t: number): number {
    return typeof this.ratio === 'number' ? this.ratio : this.ratio[Math.max(0, Math.min(this.length - 1, t))];
  }

  /** The output: the intermediate signal read at the pitch ratio. */
  read(stretched: Float32Array): Float32Array {
    const n = this.outLength;
    if (typeof this.ratio === 'number') {
      if (this.ratio !== 1) return resampleByStep(stretched, this.ratio, n);
      const out = new Float32Array(n);
      out.set(stretched.subarray(0, n));
      return out;
    }
    const at = new Float64Array(n + 1);
    for (let o = 0; o <= n; o++) at[o] = this.at(Math.min(this.length, o / this.timeRatio));
    // The last step has no successor: the rounded length may end past the map.
    at[n] = Math.max(at[n], (n > 0 ? at[n - 1] : 0) + 1e-3);
    return resampleAt(stretched, at, n);
  }

  private get speed(): number {
    return this.timeRatio * (this.ratio as number);
  }
}

/** Input [t − before, t + after) goes unstretched to intermediate [u − before, u + after). Whole samples. */
export interface Anchor {
  t: number;
  u: number;
  before: number;
  after: number;
}

/**
 * Anchors for the start, each onset (increasing input samples) and the end.
 * `before` and `after` are the wanted lengths; attacks that follow each other
 * closely get less, so that at least a quarter of the time between them (on
 * the shorter of the two time axes) is left to stretch.
 */
export function makeAnchors(warp: TimeWarp, onsets: readonly number[], before: number, after: number): Anchor[] {
  const all: Anchor[] = [{ t: 0, u: 0, before: 0, after }];
  for (const t of onsets) if (t > 0 && t < warp.length) all.push({ t, u: Math.round(warp.at(t)), before, after });
  all.push({ t: warp.length, u: warp.stretchedLength, before: 0, after: 0 });
  for (let i = 1; i < all.length; i++) {
    const a = all[i - 1];
    const b = all[i];
    const room = 0.75 * Math.min(b.t - a.t, b.u - a.u);
    const wanted = a.after + b.before;
    if (wanted > room) {
      b.before = Math.floor((b.before * room) / wanted);
      a.after = Math.floor((a.after * room) / wanted);
    }
  }
  return all;
}

/** Input time of intermediate time u between two anchors: the warp's own course, fitted to their ends. */
export function between(warp: TimeWarp, a: Anchor, b: Anchor, u: number): number {
  const t0 = a.t + a.after;
  const t1 = b.t - b.before;
  const from = warp.inverse(a.u + a.after);
  const to = warp.inverse(b.u - b.before);
  return to > from ? t0 + ((t1 - t0) * (warp.inverse(u) - from)) / (to - from) : t0;
}
