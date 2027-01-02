/**
 * bench/shifters.ts — adapters that put every pitch shifter behind the same
 * PitchShifter interface.
 *
 * - builtinShifters(): every method in VOICE_METHODS, at its defaults.
 * - variantShifter(): a built-in method with other options than its defaults.
 * - commandShifter(): any external tool that reads and writes WAV files
 *   (Rubber Band CLI, a Python script running NSF-HiFiGAN, WORLD, etc.).
 *   Node only. The command template gets {in}, {out}, {st}, {ratio}, {sr}.
 *
 * A neural model exported to ONNX can be wrapped the same way in-process with
 * onnxruntime-node / onnxruntime-web: compute features in TypeScript, scale
 * the F0 input, run the session, return the waveform. That adapter is left as
 * an interface only, because it depends on which model and which runtime the
 * owner picks (see the research doc).
 */

import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import type { PitchShifter } from './types.ts';
import { pitchShift, decodeWav, encodeWav, toMono, DEFAULT_F0, VOICE_METHODS, type F0Track, type PitchShiftMethod, type VoiceMethod, type PitchShiftOptions } from '../src/index.ts';

const BUILTIN: Record<PitchShiftMethod, { label: string; license: string; formants: boolean }> = {
  psola: { label: 'TD-PSOLA (Moulines & Charpentier 1990)', license: 'MIT (Kobushi)', formants: true },
  wsola: { label: 'WSOLA stretch + Kaiser-sinc resample', license: 'MIT (Kobushi)', formants: false },
  pv: { label: 'Phase vocoder, identity phase locking + resample', license: 'MIT (Kobushi)', formants: false },
  'pv-formant': { label: 'Phase vocoder + harmonic envelope correction', license: 'MIT (Kobushi)', formants: true },
  lpc: { label: 'LPC residual shifted by PSOLA, re-filtered', license: 'MIT (Kobushi)', formants: true },
  pghi: { label: 'Phase vocoder with Phase Gradient Heap Integration + envelope correction', license: 'MIT (Kobushi)', formants: true },
  signalsmith: { label: 'Signalsmith Stretch 1.3.2 port, formant compensation', license: 'MIT (Signalsmith Audio port)', formants: true },
  hnm: { label: 'Harmonic + noise model resynthesis', license: 'MIT (Kobushi)', formants: true },
  world: { label: 'WORLD vocoder (Harvest, CheapTrick, D4C) resynthesis', license: 'BSD-3 (WORLD port)', formants: true },
  whisp: { label: 'WHiSP: chirp-warped harmonics + pitch-synchronous residual', license: 'MIT (Kobushi)', formants: true },
  mix: { label: 'Percussive part as waveform, the rest in a phase vocoder + resample', license: 'MIT (Kobushi)', formants: false },
  drums: { label: 'Attacks copied, WSOLA between them + resample', license: 'MIT (Kobushi)', formants: false },
};

/** Methods whose default f0 is `trackF0(input)`, the SHS tracker; wsola and pv use none, world runs Harvest. */
const TRACKS_WITH_SHS: readonly VoiceMethod[] = ['psola', 'pv-formant', 'lpc', 'pghi', 'signalsmith', 'hnm', 'whisp'];

export function builtinShifters(): PitchShifter[] {
  return VOICE_METHODS.map((method) => ({
    id: method,
    label: BUILTIN[method].label,
    license: BUILTIN[method].license,
    preservesFormants: BUILTIN[method].formants,
    tracker: TRACKS_WITH_SHS.includes(method) && DEFAULT_F0 === 'shs' ? 'shs' : undefined,
    shift: (x: Float32Array, sr: number, st: number, f0?: F0Track) => pitchShift(x, sr, st, f0 ? { method, f0 } : { method }),
  }));
}

export interface CommandShifterSpec {
  id: string;
  label?: string;
  license?: string;
  preservesFormants?: boolean;
  /** argv template, e.g. ["rubberband", "-3", "-F", "-p", "{st}", "{in}", "{out}"]. */
  command: string[];
}

export interface VariantShifterSpec {
  id: string;
  label?: string;
  /** `pitchShift` options, e.g. {"method": "whisp", "whisp": {"periods": 4}}. */
  options: PitchShiftOptions;
}

/** A built-in method with other options than its defaults. */
export function variantShifter(spec: VariantShifterSpec): PitchShifter {
  const base = BUILTIN[spec.options.method ?? 'psola'];
  return {
    id: spec.id,
    label: spec.label ?? `${base.label}, ${JSON.stringify(spec.options)}`,
    license: base.license,
    preservesFormants: base.formants,
    shift: (x: Float32Array, sr: number, st: number) => pitchShift(x, sr, st, spec.options),
  };
}

/** An entry of `--external`: a command-line tool, or a built-in method with options. */
export function externalShifter(spec: CommandShifterSpec | VariantShifterSpec): PitchShifter {
  return 'options' in spec ? variantShifter(spec) : commandShifter(spec);
}

/** Wrap a command-line tool that converts in.wav → out.wav. */
export function commandShifter(spec: CommandShifterSpec): PitchShifter {
  return {
    id: spec.id,
    label: spec.label ?? spec.command.join(' '),
    license: spec.license ?? 'see tool',
    preservesFormants: spec.preservesFormants ?? false,
    shift(x: Float32Array, sr: number, st: number): Float32Array {
      const dir = mkdtempSync(join(tmpdir(), 'kobushi-bench-'));
      try {
        const inPath = join(dir, 'in.wav');
        const outPath = join(dir, 'out.wav');
        writeFileSync(inPath, encodeWav([x], sr, 'float32'));
        const ratio = Math.pow(2, st / 12);
        const args = spec.command.map((a) =>
          a
            .replaceAll('{in}', inPath)
            .replaceAll('{out}', outPath)
            .replaceAll('{st}', String(st))
            .replaceAll('{ratio}', String(ratio))
            .replaceAll('{sr}', String(sr)),
        );
        execFileSync(args[0], args.slice(1), { stdio: 'ignore' });
        const wav = decodeWav(readFileSync(outPath));
        if (wav.sampleRate !== sr) throw new Error(`${spec.id}: tool changed the sample rate to ${wav.sampleRate}`);
        return toMono(wav.channels);
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    },
  };
}
