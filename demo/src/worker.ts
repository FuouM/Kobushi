/**
 * Runs analysis and pitch shifting off the main thread. The last render is
 * kept: when the next request differs from it only in the melody, just the
 * spans where the semitone curve changed are re-rendered (see partial.ts).
 */

import { pitchShift, medianVoicedF0, trackF0, OPTION_GROUP, type F0Track } from '../../src/index.ts';
import { notesCurve } from './notes.ts';
import { CONTEXT, FADE, changedSpans, planSplice, sliceTrack, splice, spliceFrames } from './partial.ts';
import type { PitchFrames, WorkerRequest, WorkerResponse } from './protocol.ts';

type ShiftRequest = Extract<WorkerRequest, { kind: 'shift' }>;

/** f0 track (the benchmark's analysis) as frames with 0 = unvoiced. */
function pitchFrames(track: F0Track): PitchFrames {
  const f0 = new Float32Array(track.f0.length);
  for (let i = 0; i < f0.length; i++) f0[i] = track.voiced[i] ? track.f0[i] : 0;
  return { f0, hop: track.hop };
}

/** Median of the voiced (non-zero) frames; NaN when none. */
function medianFrames(f0: Float32Array): number {
  const v = f0.filter((x) => x > 0).sort();
  if (v.length === 0) return NaN;
  const m = v.length >> 1;
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
}

/**
 * The source's f0 tracks; they depend on the source and the tracker only.
 * Display, notes and the retune curve use the library's default tracker
 * (`trackF0` without a method) unless a tracker is chosen in the panel.
 */
interface Tracks {
  key: string;
  /** Tracker chosen in the panel; undefined = the default. */
  chosen: F0Track | undefined;
  /** Track the retune curve is measured on (and the shifter's, but WORLD's default is Harvest). */
  curve: F0Track;
}

/** The last render; output is before peak normalisation. */
interface Render {
  key: string;
  curve: number | Float32Array;
  output: Float32Array;
  pitch: PitchFrames;
}

let tracks: Tracks | null = null;
let last: Render | null = null;

function sourceTracks(req: ShiftRequest): Tracks {
  const key = `${req.sourceId}:${req.samples.length}:${req.f0}`;
  if (tracks?.key !== key) {
    const chosen = req.f0 === 'default' ? undefined : trackF0(req.samples, req.sampleRate, req.f0);
    tracks = { key, chosen, curve: chosen ?? trackF0(req.samples, req.sampleRate) };
  }
  return tracks;
}

function shift(req: ShiftRequest): { res: WorkerResponse; transfer: Transferable[] } {
  const t0 = performance.now();
  const { samples, sampleRate, target } = req;
  const n = samples.length;
  const tr = sourceTracks(req);
  const curve = target.kind === 'semitones' ? target.semitones : notesCurve(tr.curve, target.melody, sampleRate, n);
  const opts = { method: req.method, preset: req.settings.preset, [OPTION_GROUP[req.method]]: req.settings.values };
  // The default tracker's track is already here; WORLD's default (Harvest) runs inside the method.
  const shifter = tr.chosen ?? (req.method === 'world' ? undefined : tr.curve);
  const render = (a: number, b: number) =>
    pitchShift(samples.subarray(a, b), sampleRate, typeof curve === 'number' ? curve : curve.subarray(a, b), {
      ...opts,
      f0: shifter && (a === 0 && b === n ? shifter : sliceTrack(shifter, a, b)),
    });

  const key = `${tr.key}|${req.method}|${JSON.stringify(req.settings)}`;
  const prev = last;
  // Dropped while it is edited, so a failed render leaves no half-spliced cache.
  last = null;
  let next: Render;
  let rendered = 0;
  if (prev?.key === key && typeof curve !== 'number' && typeof prev.curve !== 'number') {
    // Same source and shifter: re-render where the curve changed, splicing into
    // the previous render in place (the spans' render ranges do not overlap).
    const minGap = 2 * Math.round((CONTEXT + FADE) * sampleRate);
    const align = shifter?.hop ?? 1;
    for (const span of changedSpans(prev.curve, curve, minGap)) {
      const s = planSplice(span, n, sampleRate, align, prev.output);
      const seg = render(s.a, s.b);
      rendered += s.b - s.a;
      splice(prev.output, seg, s, sampleRate);
      spliceFrames(prev.pitch.f0, prev.pitch.hop, pitchFrames(trackF0(seg, sampleRate)).f0, s.a, s.left, s.right);
    }
    next = { ...prev, curve };
  } else if (prev?.key === key && curve === prev.curve) {
    next = prev;
  } else {
    const out = render(0, n);
    rendered = n;
    next = { key, curve, output: out, pitch: pitchFrames(trackF0(out, sampleRate)) };
  }
  last = next;
  const ms = performance.now() - t0;
  const output = next.output.slice();
  const pitch = { f0: next.pitch.f0.slice(), hop: next.pitch.hop };

  let peak = 0;
  for (let i = 0; i < n; i++) peak = Math.max(peak, Math.abs(output[i]));
  if (peak > 0.999) {
    const g = 0.999 / peak;
    for (let i = 0; i < n; i++) output[i] *= g;
  }
  return {
    res: { id: req.id, kind: 'shift', output, ms, rendered, peak, f0: medianFrames(pitch.f0), pitch },
    transfer: [output.buffer, pitch.f0.buffer],
  };
}

function handle(req: WorkerRequest): { res: WorkerResponse; transfer: Transferable[] } {
  if (req.kind === 'shift') return shift(req);
  const track = trackF0(req.samples, req.sampleRate);
  const pitch = pitchFrames(track);
  return { res: { id: req.id, kind: 'analyze', f0: medianVoicedF0(track), pitch }, transfer: [pitch.f0.buffer] };
}

self.addEventListener('message', (ev: MessageEvent<WorkerRequest>) => {
  try {
    const { res, transfer } = handle(ev.data);
    self.postMessage(res, { transfer });
  } catch (e: unknown) {
    const res: WorkerResponse = { id: ev.data.id, kind: 'error', message: e instanceof Error ? e.message : String(e) };
    self.postMessage(res);
  }
});
