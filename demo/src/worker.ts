/** Runs analysis and pitch shifting off the main thread. */

import { pitchShift, yin, medianVoicedF0 } from '../../src/index.ts';
import type { WorkerRequest, WorkerResponse } from './protocol.ts';

/** Median voiced f0 of the first 20 s (NaN when nothing is voiced). */
function medianF0(x: Float32Array, sr: number): number {
  return medianVoicedF0(yin(x.subarray(0, Math.min(x.length, sr * 20)), sr, { fmin: 50, fmax: 900 }));
}

function handle(req: WorkerRequest): { res: WorkerResponse; transfer: Transferable[] } {
  if (req.kind === 'analyze') {
    return { res: { id: req.id, kind: 'analyze', f0: medianF0(req.samples, req.sampleRate) }, transfer: [] };
  }
  const t0 = performance.now();
  const output = pitchShift(req.samples, req.sampleRate, req.semitones, { method: req.method });
  const ms = performance.now() - t0;
  let peak = 0;
  for (let i = 0; i < output.length; i++) peak = Math.max(peak, Math.abs(output[i]));
  if (peak > 0.999) {
    const g = 0.999 / peak;
    for (let i = 0; i < output.length; i++) output[i] *= g;
  }
  return {
    res: { id: req.id, kind: 'shift', output, ms, peak, f0: medianF0(output, req.sampleRate) },
    transfer: [output.buffer],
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
