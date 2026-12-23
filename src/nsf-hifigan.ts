/**
 * nsf-hifigan.ts — pitch shifting with OpenVPI's NSF-HiFiGAN singing vocoder,
 * run by the caller's ONNX runtime (neural.ts).
 *
 * The vocoder turns a log-mel spectrogram and an f0 contour into a waveform:
 * HiFi-GAN with a sine at f0 mixed into its upsampling layers. The
 * pitch-controllable models (PC-NSF-HiFiGAN) are trained on spectrograms and
 * contours that disagree, so the shift is: spectrogram of the input, f0 ×
 * ratio, vocoder. The whole signal is regenerated, unvoiced parts too.
 *
 *   J. Kong, J. Kim, J. Bae, "HiFi-GAN," NeurIPS 2020 (arXiv:2010.05646)
 *   https://github.com/openvpi/SingingVocoders (MIT)
 *
 * The model is not bundled. OpenVPI's weights
 * (https://openvpi.github.io/vocoders) are CC BY-NC-SA 4.0, not MIT.
 *
 * Model interface (as exported by DiffSinger): "mel" [1, frames, bands],
 * natural log, and "f0" [1, frames] in Hz, at the frames' first samples →
 * "waveform" [1, frames · hop].
 */

import { trackF0 } from './f0.ts';
import { logMel, type MelConfig } from './mel.ts';
import { modelOutput, type ModelRunner } from './neural.ts';
import { resampleRate } from './resample.ts';
import { continuousF0, renderPieces, trackVoicing } from './vocode.ts';
import type { F0Track } from './yin.ts';

/** The spectrogram OpenVPI's 44.1 kHz vocoders read. */
export const NSF_HIFIGAN_MEL: MelConfig = {
  sampleRate: 44100,
  fftSize: 2048,
  hop: 512,
  bands: 128,
  fmin: 40,
  fmax: 16000,
  floor: 1e-5,
};

export interface NsfHifiganOptions {
  /** f0 of the input. Default: `trackF0` with the default tracker. */
  f0Track?: F0Track;
  /**
   * Formant shift as a frequency ratio: the spectrogram is stretched by it
   * (1.2 ≈ formants up 3 st). 0.5 to 2, default 1.
   */
  formantShift?: number;
  /** Changes to the spectrogram settings, for models with others than `NSF_HIFIGAN_MEL`. */
  mel?: Partial<MelConfig>;
  /**
   * Longest piece given to the model at once, in frames (512 samples each).
   * Longer signals are cut where they are unvoiced and quiet, and the pieces
   * cross-faded. Default 1024 (12 s), at least 128.
   */
  maxFrames?: number;
}

/**
 * Shift the pitch by `ratio` (a constant or one value per input sample).
 * Output length = input length. Input above the model's Nyquist is lost.
 */
export async function nsfHifiganShift(
  x: Float32Array,
  sampleRate: number,
  ratio: number | Float32Array,
  run: ModelRunner,
  opts: NsfHifiganOptions = {},
): Promise<Float32Array> {
  const L = x.length;
  if (typeof ratio !== 'number' && ratio.length !== L) throw new Error('ratio curve must match input length');
  const formantShift = opts.formantShift ?? 1;
  if (!(formantShift >= 0.5 && formantShift <= 2)) throw new RangeError('formantShift must be between 0.5 and 2');
  const maxFrames = opts.maxFrames ?? 1024;
  if (!(maxFrames >= 128)) throw new RangeError('maxFrames must be at least 128');
  if (L === 0) return new Float32Array(0);
  const cfg: MelConfig = { ...NSF_HIFIGAN_MEL, ...opts.mel };
  const { hop, bands, sampleRate: fs } = cfg;

  const signal = resampleRate(x, sampleRate, fs);
  const frames = Math.floor(signal.length / hop) + 1;
  const padded = new Float32Array(frames * hop);
  padded.set(signal);
  const mel = logMel(padded, cfg, formantShift);

  const track = opts.f0Track ?? trackF0(x, sampleRate);
  const f0 = Float32Array.from(continuousF0(track, frames, hop / fs), (v, i) => {
    const r = typeof ratio === 'number' ? ratio : ratio[Math.min(L - 1, Math.round((i * hop * sampleRate) / fs))];
    return v * r;
  });

  const level = new Float64Array(frames);
  for (let i = 0; i < frames; i++) {
    let sum = 0;
    for (let b = 0; b < bands; b++) sum += mel.data[i * bands + b];
    level[i] = sum / bands;
  }
  const y = await renderPieces({
    frames,
    hop,
    maxFrames,
    context: 16,
    fade: 4,
    level,
    voiced: trackVoicing(track, frames, hop / fs),
    render: async (from, to) => {
      const n = to - from;
      const out = await run({
        mel: { data: mel.data.slice(from * bands, to * bands), dims: [1, n, bands] },
        f0: { data: f0.slice(from, to), dims: [1, n] },
      });
      return modelOutput(out, 'waveform', [1, n * hop]).data;
    },
  });
  const back = resampleRate(y, fs, sampleRate);
  const result = new Float32Array(L);
  result.set(back.subarray(0, L));
  return result;
}
