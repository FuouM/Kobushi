/**
 * bench/scoring.ts — one task of the benchmark (a clip, a shifter, every
 * shift) turned into Measurement rows, on top of a `Scoring` backend.
 *
 * The backend computes what the rows are made of: the f0 track and
 * harmonics-to-noise ratio of a signal, its envelope and log-spectral
 * distance to the input, and UTMOS. `cpuScoring` does it with
 * bench/metrics.ts on the calling thread; bench/gpu/service.ts does it on the
 * GPU, a task's outputs in one batch. The rows are assembled here either way.
 */

import type { Clip, Measurement, PitchShifter } from './types.ts';
import type { F0Track } from '../src/yin.ts';
import { f0Track, referenceToTrack, f0Scores, envelopeDistance, harmonicsToNoise, logSpectralDistance, siSdr, peakAbs, fitLength } from './metrics.ts';

/** What a task needs about its input; the same for every shifter and shift of a clip. */
export interface InputAnalysis {
  /** Expected f0 before the ratio: the clip's reference, else YIN on the input. */
  track: F0Track;
  hnr: number;
  /** UTMOS of the input (NaN when MOS is off). */
  mos: number;
}

export interface OutputScores {
  /** bench/metrics.ts f0Track of the output. */
  track: F0Track;
  hnr: number;
  /** envelopeDistance(input, output). */
  envelope: number;
  /** UTMOS of the output (NaN when MOS is off). */
  mos: number;
}

/** f0 tracks from the backend, for shifters that declare a `tracker`. */
export interface Tracking {
  /** The clip's own track, and the time the backend took for it alone, ms. */
  input(clip: Clip, key: string): Promise<{ track: F0Track; ms: number }>;
  /** The track of each of `ys` (a task's outputs, all of one length). */
  signals(sampleRate: number, ys: Float32Array[]): Promise<F0Track[]>;
}

export interface Scoring {
  /** Whether UTMOS is scored (extra.utmos, extra.utmosDelta in the rows). */
  readonly mos: boolean;
  /** Runs the shifters' f0 trackers for them; without it each shift tracks its own input. */
  readonly tracking?: Tracking;
  /** `key` names the clip across tasks, so a backend can analyse each input once. */
  input(clip: Clip, key: string): Promise<InputAnalysis>;
  /** Scores of each output of `clip` (all of the clip's length); `key` as for `input`, which came first. */
  outputs(clip: Clip, key: string, ys: Float32Array[]): Promise<OutputScores[]>;
  /** logSpectralDistance(input, back) for each round-trip result; `key` as for `input`, which came first. */
  roundTrips(clip: Clip, key: string, backs: Float32Array[]): Promise<number[]>;
}

/** The input's own track, replaced by the clip's reference f0 where it has one. */
export function expectedTrack(clip: Clip, own: F0Track): F0Track {
  return clip.referenceF0 ? referenceToTrack(clip.referenceF0, own) : own;
}

/** Scoring with bench/metrics.ts on this thread. `mos`: a MOS predictor, e.g. `await loadUtmos()`. */
export function cpuScoring(mos?: (x: Float32Array, sampleRate: number) => number): Scoring {
  const inputs = new Map<string, InputAnalysis>();
  return {
    mos: mos !== undefined,
    async input(clip, key) {
      let a = inputs.get(key);
      if (!a) {
        a = {
          track: expectedTrack(clip, f0Track(clip.signal, clip.sampleRate)),
          hnr: harmonicsToNoise(clip.signal, clip.sampleRate),
          mos: mos ? mos(clip.signal, clip.sampleRate) : NaN,
        };
        inputs.set(key, a);
      }
      return a;
    },
    async outputs(clip, _key, ys) {
      const sr = clip.sampleRate;
      return ys.map((y) => ({
        track: f0Track(y, sr),
        hnr: harmonicsToNoise(y, sr),
        envelope: envelopeDistance(clip.signal, y, sr),
        mos: mos ? mos(y, sr) : NaN,
      }));
    },
    async roundTrips(clip, _key, backs) {
      return backs.map((b) => logSpectralDistance(clip.signal, b, clip.sampleRate));
    },
  };
}

export interface TaskOptions {
  corpus?: string;
  /** Names the clip for the backend's input cache. Default: corpus/clip id. */
  key?: string;
  /** Shift back and score the round trip (default true). */
  roundTrip?: boolean;
}

/** Every shift of one clip by one shifter: a row per shift that ran, an error line per shift that threw. */
export async function measureTask(
  sh: PitchShifter,
  clip: Clip,
  shifts: number[],
  scoring: Scoring,
  opts: TaskOptions = {},
): Promise<{ rows: Measurement[]; errors: string[]; shiftSeconds: number }> {
  const { signal: x, sampleRate: sr } = clip;
  let shiftMs = 0;
  const corpus = opts.corpus ?? '';
  const key = opts.key ?? `${corpus}/${clip.id}`;
  const input = await scoring.input(clip, key);
  const tracking = sh.tracker ? scoring.tracking : undefined;
  const own = tracking ? await tracking.input(clip, key) : undefined;
  const errors: string[] = [];
  const fail = (st: number, e: unknown): void => {
    errors.push(`${key} ${sh.id} ${st} st: ${(e as Error).message}`);
  };
  const forward: { st: number; raw: Float32Array; y: Float32Array; ms: number }[] = [];
  for (const st of shifts) {
    try {
      const t0 = performance.now();
      const raw = await sh.shift(x, sr, st, own?.track);
      // The shift's time, plus its tracker's where the backend ran it.
      const elapsed = performance.now() - t0;
      shiftMs += elapsed;
      const ms = elapsed + (own?.ms ?? 0);
      forward.push({ st, raw, y: fitLength(raw, x.length), ms });
    } catch (e) {
      fail(st, e);
    }
  }
  const done: { st: number; raw: Float32Array; y: Float32Array; back?: Float32Array; ms: number }[] = [];
  if (opts.roundTrip === false) {
    done.push(...forward);
  } else if (forward.length > 0) {
    const tracks = tracking ? await tracking.signals(sr, forward.map((d) => d.y)) : undefined;
    for (const [i, d] of forward.entries()) {
      try {
        const t0 = performance.now();
        const back = await sh.shift(d.y, sr, -d.st, tracks?.[i]);
        shiftMs += performance.now() - t0;
        done.push({ ...d, back: fitLength(back, x.length) });
      } catch (e) {
        fail(d.st, e);
      }
    }
  }
  if (done.length === 0) return { rows: [], errors, shiftSeconds: shiftMs / 1000 };
  const scores = await scoring.outputs(clip, key, done.map((d) => d.y));
  const lsd = opts.roundTrip === false ? [] : await scoring.roundTrips(clip, key, done.map((d) => d.back!));
  const rows = done.map((d, i): Measurement => {
    const f0 = f0Scores(input.track, scores[i].track, Math.pow(2, d.st / 12));
    return {
      corpus,
      clip: clip.id,
      method: sh.id,
      semitones: d.st,
      lengthOk: d.raw.length === x.length,
      lengthDelta: d.raw.length - x.length,
      f0MedianAbsCents: f0.medianAbsCents,
      grossPitchErrorPct: f0.grossPitchErrorPct,
      vuvErrorPct: f0.vuvErrorPct,
      envelopeLsdDb: scores[i].envelope,
      hnrDeltaDb: scores[i].hnr - input.hnr,
      roundTripLsdDb: d.back ? lsd[i] : NaN,
      roundTripSiSdrDb: d.back ? siSdr(x, d.back) : NaN,
      msPerSecond: d.ms / (x.length / sr),
      peak: peakAbs(d.y),
      extra: scoring.mos ? { utmos: scores[i].mos, utmosDelta: scores[i].mos - input.mos } : {},
    };
  });
  return { rows, errors, shiftSeconds: shiftMs / 1000 };
}

/** One shift, scored on the CPU; throws if the shifter does. */
export async function measure(sh: PitchShifter, clip: Clip, st: number, opts: TaskOptions = {}): Promise<Measurement> {
  const { rows, errors } = await measureTask(sh, clip, [st], cpuScoring(), opts);
  if (rows.length === 0) throw new Error(errors[0]);
  return rows[0];
}
