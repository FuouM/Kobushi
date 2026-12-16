/**
 * Partial re-rendering: when only part of the semitone curve changes (a note
 * dragged in the pitch view), shift just that part of the source and splice it
 * into the previous output.
 *
 * Each changed span is rendered with CONTEXT seconds of source on either side,
 * so the shifter has settled (pitch marks, phases, f0 smoothing) before the
 * splice. The splice is a FADE-long raised-cosine crossfade placed in the
 * quietest FADE window of the context's inner half, where the old and new
 * renders follow the same curve and differ least audibly.
 */

import type { F0Track } from '../../src/index.ts';

/** Seconds of unchanged source rendered on each side of a changed span. */
export const CONTEXT = 0.3;
/** Crossfade length in seconds. */
export const FADE = 0.03;

/** Half-open sample range. */
export interface Span {
  lo: number;
  hi: number;
}

/**
 * Sample ranges where the curves differ, merged when closer than `minGap`
 * (their contexts would overlap). Both curves have the same length.
 */
export function changedSpans(a: Float32Array, b: Float32Array, minGap: number): Span[] {
  const spans: Span[] = [];
  let i = 0;
  const n = a.length;
  while (i < n) {
    if (a[i] === b[i]) {
      i++;
      continue;
    }
    const lo = i;
    while (i < n && a[i] !== b[i]) i++;
    const last = spans[spans.length - 1];
    if (last && lo - last.hi < minGap) last.hi = i;
    else spans.push({ lo, hi: i });
  }
  return spans;
}

/** Frames of `t` whose centres fall in [a, b), as a track starting at sample `a` (`a` a multiple of t.hop). */
export function sliceTrack(t: F0Track, a: number, b: number): F0Track {
  const f = a / t.hop;
  const g = Math.min(t.f0.length, Math.ceil(b / t.hop));
  return { f0: t.f0.slice(f, g), voiced: t.voiced.slice(f, g), aperiodicity: t.aperiodicity.slice(f, g), hop: t.hop, sampleRate: t.sampleRate };
}

/** Start of the `len`-sample window in [from, to] with the least energy in `x`. */
export function quietestWindow(x: Float32Array, from: number, to: number, len: number): number {
  let e = 0;
  for (let i = from; i < from + len; i++) e += x[i] * x[i];
  let best = from;
  let bestE = e;
  for (let s = from + 1; s <= to; s++) {
    e += x[s + len - 1] * x[s + len - 1] - x[s - 1] * x[s - 1];
    if (e < bestE) {
      bestE = e;
      best = s;
    }
  }
  return best;
}

/** Where a span's render starts and ends, and where it is crossfaded into the old output. */
export interface Splice {
  /** Rendered source range (start aligned to `align`). */
  a: number;
  b: number;
  /** Fade-in starts at `left`, fade-out ends at `right`; 0 / n when the render reaches the signal's edge. */
  left: number;
  right: number;
}

/** Render range and crossfade points for a changed span of an n-sample signal. */
export function planSplice(span: Span, n: number, sampleRate: number, align: number, old: Float32Array): Splice {
  const ctx = Math.round(CONTEXT * sampleRate);
  const fade = Math.round(FADE * sampleRate);
  const a = Math.max(0, Math.floor((span.lo - ctx - fade) / align) * align);
  const b = Math.min(n, span.hi + ctx + fade);
  // The fades sit in the inner half of the context, away from the render's edges.
  const left = a === 0 ? 0 : quietestWindow(old, a + (ctx >> 1), span.lo - fade, fade);
  const right = b === n ? n : quietestWindow(old, span.hi, span.hi + (ctx >> 1), fade) + fade;
  return { a, b, left, right };
}

/** Crossfade `seg` (the render of [s.a, s.b)) into `out` between s.left and s.right. */
export function splice(out: Float32Array, seg: Float32Array, s: Splice, sampleRate: number): void {
  const fade = Math.round(FADE * sampleRate);
  for (let i = s.left; i < s.right; i++) {
    const fromStart = s.left === 0 ? fade : i - s.left;
    const fromEnd = s.right === out.length ? fade : s.right - 1 - i;
    const d = Math.min(fromStart, fromEnd);
    const w = d >= fade ? 1 : 0.5 - 0.5 * Math.cos((Math.PI * (d + 0.5)) / fade);
    out[i] += w * (seg[i - s.a] - out[i]);
  }
}

/** Copy the frames of `seg` (a track of the render starting at sample `a`) whose centres fall in [left, right) into `frames`. */
export function spliceFrames(frames: Float32Array, hop: number, seg: Float32Array, a: number, left: number, right: number): void {
  const j0 = Math.ceil(left / hop);
  const j1 = Math.min(frames.length, Math.ceil(right / hop));
  for (let j = j0; j < j1; j++) {
    const k = Math.round((j * hop - a) / hop);
    if (k >= 0 && k < seg.length) frames[j] = seg[k];
  }
}
