/** Runs analysis and pitch shifting off the main thread. */

import { pitchShift, medianVoicedF0, trackF0, OPTION_GROUP } from '../../src/index.ts';
import { f0Track } from '../../bench/metrics.ts';
import { melodyF0, retuneCurve } from '../../bench/melody.ts';
import type { PitchFrames, WorkerRequest, WorkerResponse } from './protocol.ts';

/** f0 track (the benchmark's analysis) as frames with 0 = unvoiced, plus its median. */
function analyze(x: Float32Array, sr: number): { f0: number; pitch: PitchFrames } {
  const track = f0Track(x, sr);
  const f0 = new Float32Array(track.f0.length);
  for (let i = 0; i < f0.length; i++) f0[i] = track.voiced[i] ? track.f0[i] : 0;
  return { f0: medianVoicedF0(track), pitch: { f0, hop: track.hop } };
}

function handle(req: WorkerRequest): { res: WorkerResponse; transfer: Transferable[] } {
  if (req.kind === 'analyze') {
    const a = analyze(req.samples, req.sampleRate);
    return { res: { id: req.id, kind: 'analyze', ...a }, transfer: [a.pitch.f0.buffer] };
  }
  const t0 = performance.now();
  const { samples, sampleRate, target } = req;
  const track = req.f0 === 'default' ? undefined : trackF0(samples, sampleRate, req.f0);
  const semitones =
    target.kind === 'semitones'
      ? target.semitones
      : retuneCurve(track ?? f0Track(samples, sampleRate), melodyF0(target.melody, sampleRate, samples.length));
  const output = pitchShift(samples, sampleRate, semitones, {
    method: req.method,
    f0: track,
    preset: req.settings.preset,
    [OPTION_GROUP[req.method]]: req.settings.values,
  });
  const ms = performance.now() - t0;
  let peak = 0;
  for (let i = 0; i < output.length; i++) peak = Math.max(peak, Math.abs(output[i]));
  if (peak > 0.999) {
    const g = 0.999 / peak;
    for (let i = 0; i < output.length; i++) output[i] *= g;
  }
  const a = analyze(output, sampleRate);
  return {
    res: { id: req.id, kind: 'shift', output, ms, peak, ...a },
    transfer: [output.buffer, a.pitch.f0.buffer],
  };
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
