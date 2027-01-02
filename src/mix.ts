/**
 * mix.ts — pitch and time for full mixes, chords and instruments, in any
 * number of channels (method 'mix').
 *
 * 1. Attacks are found (onsets.ts) and anchored: around each one the sound
 *    runs at speed 1 (time-warp.ts).
 * 2. The percussive part is split off (separate.ts) and stretched in short
 *    pieces of waveform (drums.ts); the tonal part goes through a phase
 *    vocoder with long frames. The two-part design is that of
 *      J. Driedger, M. Müller and S. Ewert, "Improving time-scale modification
 *      of music signals using harmonic-percussive separation," IEEE Signal
 *      Process. Lett. 21(1):105–109, 2014.
 * 3. Both are added and read at the new pitch (stretch + resample).
 *
 * The phase vocoder (`stretchTonal`) turns each spectral peak, with the bins
 * around it, by one angle:
 *   J. Laroche and M. Dolson, "Improved phase vocoder time-scale modification
 *   of audio," IEEE Trans. Speech Audio Process. 7(3):323–332, 1999
 *   (identity phase locking).
 * The angle comes from a second frame one synthesis hop before the analysis
 * frame, which needs no phase unwrapping and no frequency estimate:
 *   M. Puckette, "Phase-locked vocoder," Proc. IEEE WASPAA 1995.
 * All channels are turned by the same angle, found from all of them together,
 * so the phase and level between channels stay as they are in every bin (the
 * goal of J. Bonada, "Automatic technique in frequency domain for near-lossless
 * time-scale modification of audio," Proc. ICMC 2000, there by correcting the
 * second channel).
 *
 * At an anchored attack the peaks whose level rises are not turned at all, so
 * the attack comes out with its own waveform, while notes that were already
 * sounding keep their phase. Deciding this per peak follows
 *   A. Röbel, "A new approach to transient processing in the phase vocoder,"
 *   Proc. DAFx 2003.
 *
 * `formants` keeps the spectral envelope (the body of an instrument) in place:
 * one envelope for all channels, drawn through the partials as in
 * phaseVocoder.ts (`harmonicEnvelope`). Their spacing comes from the cepstrum of
 * each frame (A. M. Noll, "Cepstrum pitch determination," J. Acoust. Soc. Am.
 * 41(2):293–309, 1967), so no f0 track is needed.
 */

import { getFFT, hann } from './fft.ts';
import { stretchHits } from './drums.ts';
import { findOnsets, ONSET_THRESHOLD } from './onsets.ts';
import { cepstralEnvelope, harmonicEnvelope } from './phaseVocoder.ts';
import { percussivePart } from './separate.ts';
import { between, makeAnchors, type Anchor, type TimeWarp } from './time-warp.ts';

export interface MixOptions {
  /**
   * Frame of the phase vocoder, seconds (rounded to a power of two in
   * samples). Default 0.085: 4096 samples at 44.1 and 48 kHz. Longer frames
   * tell apart low notes and close partials, and blur changes in time.
   */
  frameSeconds?: number;
  /** Keep attacks unstretched and sharp. Default true. */
  attacks?: boolean;
  /** Mean rise over the spectrum, dB, that counts as an attack. Default 3. */
  onsetThreshold?: number;
  /** Stretch the percussive part on its own. Default true. */
  separation?: boolean;
  /** Keep the spectral envelope in place instead of moving it with the pitch. Default false. */
  formants?: boolean;
  /** Move the spectral envelope by this frequency ratio, on top of `formants`. Default 1. */
  formantShift?: number;
}

/** Waveform pieces for the percussive part, seconds: shorter than drums.ts's, for it holds no tones. */
const PERCUSSIVE = { frameSeconds: 0.012, toleranceSeconds: 0.006, attackSeconds: 0.02 };
/** A peak belongs to the attack when its power is this many times what it was before. */
const RISE = 4;
/** Peaks this far below the loudest of the frame are not followed on their own. */
const PEAK_FLOOR = 1e-10;
/** Range in which the spacing of the partials is looked for, Hz. */
const SPACING = [60, 1000];
/** Height of the cepstrum's peak (natural log) from which a frame counts as made of partials. */
const TONAL = 0.12;
/** Limit of the envelope correction, natural log (30 dB). */
const MAX_GAIN = (30 / 20) * Math.LN10;

/** FFT size of the phase vocoder. */
export function mixFrame(sampleRate: number, frameSeconds = 0.085): number {
  return 2 ** Math.round(Math.log2(frameSeconds * sampleRate));
}

/** The channels stretched and shifted as `warp` says; each comes out warp.outLength long. */
export function mixShift(channels: readonly Float32Array[], sampleRate: number, warp: TimeWarp, opts: MixOptions = {}): Float32Array[] {
  const N = mixFrame(sampleRate, opts.frameSeconds);
  const onsets = (opts.attacks ?? true) ? findOnsets(channels, sampleRate, opts.onsetThreshold ?? ONSET_THRESHOLD) : [];
  const anchors = makeAnchors(warp, onsets, N / 2, N / 2);
  const envelope = { keep: opts.formants ?? false, shift: opts.formantShift ?? 1 };
  if (!(opts.separation ?? true)) return stretchTonal(channels, sampleRate, warp, anchors, N, envelope).map((y) => warp.read(y));
  const hits = percussivePart(channels, sampleRate);
  const tonal = channels.map((x, c) => x.map((v, i) => v - hits[c][i]));
  const y = stretchTonal(tonal, sampleRate, warp, anchors, N, envelope);
  const z = stretchHits(hits, sampleRate, warp, onsets, PERCUSSIVE);
  return y.map((v, c) => {
    const part = z[c];
    for (let i = 0; i < v.length; i++) v[i] += part[i];
    return warp.read(v);
  });
}

/** A frame of two channels in one transform: the first is the real part of the signal, the second the imaginary one. */
interface Frame {
  re: Float64Array;
  im: Float64Array;
}

const newFrames = (pairs: number, N: number): Frame[] => Array.from({ length: pairs }, () => ({ re: new Float64Array(N), im: new Float64Array(N) }));

/** Phase-vocoder stretch of all channels to warp.stretchedLength, see the header. */
function stretchTonal(
  channels: readonly Float32Array[],
  sampleRate: number,
  warp: TimeWarp,
  anchors: readonly Anchor[],
  N: number,
  envelope: { keep: boolean; shift: number },
): Float32Array[] {
  const L = channels[0].length;
  const Lu = warp.stretchedLength;
  const H = N / 4;
  const half = N / 2;
  const w = hann(N);
  // Hann analysis and synthesis windows at a quarter-frame hop sum to 3/2.
  const gain = 1 / 1.5;
  const fft = getFFT(N);
  const pairs = Math.ceil(channels.length / 2);
  const out = channels.map(() => new Float32Array(Lu));

  let cur = newFrames(pairs, N);
  let last = newFrames(pairs, N);
  const back = newFrames(pairs, N);
  const prev = newFrames(pairs, N); // the previous output spectrum
  const power = new Float64Array(half + 1);
  const before = new Float64Array(half + 1); // power just before the attack
  const rotRe = new Float64Array(half + 1);
  const rotIm = new Float64Array(half + 1);
  const peaks = new Int32Array(half + 1);
  const shaped = envelope.keep || envelope.shift !== 1;
  const logMag = new Float64Array(shaped ? half + 1 : 0);
  const env = new Float64Array(shaped ? half + 1 : 0);
  const work = { re: new Float64Array(shaped ? N : 0), im: new Float64Array(shaped ? N : 0), target: new Float64Array(shaped ? half + 1 : 0) };

  const analyse = (frames: Frame[], t: number): void => {
    const start = t - half;
    for (let p = 0; p < pairs; p++) {
      const { re, im } = frames[p];
      const a = channels[2 * p];
      const b = channels[2 * p + 1];
      for (let i = 0; i < N; i++) {
        const s = start + i;
        const inside = s >= 0 && s < L;
        re[i] = inside ? a[s] * w[i] : 0;
        im[i] = inside && b ? b[s] * w[i] : 0;
      }
      fft.forward(re, im);
    }
  };

  /** Turn of bins lo..hi (inclusive) that carries the previous output on at peak p. */
  const turn = (source: Frame[], p: number, lo: number, hi: number): void => {
    let r = 0;
    let i = 0;
    for (let q = 0; q < pairs; q++) {
      const y = prev[q];
      const x = source[q];
      // Σ over the peak's three bins and both channels of output · conj(input).
      for (let b = Math.max(1, p - 1); b <= Math.min(half - 1, p + 1); b++) {
        const m = N - b;
        r += y.re[b] * x.re[b] + y.im[b] * x.im[b] + y.re[m] * x.re[m] + y.im[m] * x.im[m];
        i += y.im[b] * x.re[b] - y.re[b] * x.im[b] - (y.im[m] * x.re[m] - y.re[m] * x.im[m]);
      }
    }
    const d = Math.sqrt(r * r + i * i);
    rotRe.fill(d > 0 ? r / d : 1, lo, hi + 1);
    rotIm.fill(d > 0 ? i / d : 0, lo, hi + 1);
  };

  const shortest = Math.max(2, Math.round(sampleRate / SPACING[1]));
  const longest = Math.min(half - 1, Math.round(sampleRate / SPACING[0]));

  let segment = 0;
  let attack = -1; // the anchor whose `before` holds
  let tLast = 0;
  const frames = Math.floor((Lu + half) / H) + 1;
  for (let k = 0; k < frames; k++) {
    const u = k * H;
    while (segment + 1 < anchors.length && u >= anchors[segment + 1].u - anchors[segment + 1].before) segment++;
    const a = anchors[segment];
    const held = u < a.u + a.after;
    const t = held || segment + 1 === anchors.length ? a.t + u - a.u : Math.round(between(warp, a, anchors[segment + 1], u));
    if (held && attack !== segment) {
      attack = segment;
      if (k > 0) before.set(power);
    }
    analyse(cur, t);
    let max = 0;
    for (let b = 0; b <= half; b++) {
      const m = (N - b) % N;
      let e = 0;
      for (let q = 0; q < pairs; q++) {
        const { re, im } = cur[q];
        e += re[b] * re[b] + im[b] * im[b] + re[m] * re[m] + im[m] * im[m];
      }
      power[b] = e;
      if (e > max) max = e;
    }
    rotRe.fill(1);
    rotIm.fill(0);
    if (k > 0 && max > 0) {
      let source = last;
      if (t - H !== tLast) {
        analyse(back, t - H);
        source = back;
      }
      let count = 0;
      for (let b = 2; b < half - 1; b++) {
        const e = power[b];
        if (e > max * PEAK_FLOOR && e > power[b - 1] && e > power[b - 2] && e >= power[b + 1] && e >= power[b + 2]) peaks[count++] = b;
      }
      let lo = 1;
      for (let j = 0; j < count; j++) {
        const p = peaks[j];
        let hi = half - 1;
        if (j + 1 < count) {
          // Regions meet at the lowest bin between two peaks.
          hi = p + 1;
          for (let b = p + 2; b < peaks[j + 1]; b++) if (power[b] < power[hi]) hi = b;
        }
        const rising = held && power[p] > RISE * Math.max(before[p - 1], before[p], before[p + 1]);
        if (!rising) turn(source, p, lo, hi);
        lo = hi + 1;
      }
    }
    if (shaped && max > 0) shape(t);
    for (let q = 0; q < pairs; q++) {
      const x = cur[q];
      const y = prev[q];
      y.re[0] = x.re[0];
      y.im[0] = x.im[0];
      y.re[half] = x.re[half];
      y.im[half] = x.im[half];
      for (let b = 1; b < half; b++) {
        const m = N - b;
        const r = rotRe[b];
        const i = rotIm[b];
        y.re[b] = x.re[b] * r - x.im[b] * i;
        y.im[b] = x.re[b] * i + x.im[b] * r;
        y.re[m] = x.re[m] * r + x.im[m] * i;
        y.im[m] = x.im[m] * r - x.re[m] * i;
      }
      // `back` is free from here on: it takes the spectrum to transform.
      const { re, im } = back[q];
      if (shaped && max > 0) {
        for (let b = 0; b < N; b++) {
          const g = env[b <= half ? b : N - b];
          re[b] = y.re[b] * g;
          im[b] = y.im[b] * g;
        }
      } else {
        re.set(y.re);
        im.set(y.im);
      }
      fft.inverse(re, im);
      const first = out[2 * q];
      const second = out[2 * q + 1];
      const start = u - half;
      const end = Math.min(N, Lu - start);
      for (let i = Math.max(0, -start); i < end; i++) {
        first[start + i] += re[i] * w[i] * gain;
        if (second) second[start + i] += im[i] * w[i] * gain;
      }
    }
    [cur, last] = [last, cur];
    tLast = t;
  }
  return out;

  /** Leaves in `env` the gain that moves the envelope where it belongs once the result is read at the new pitch. */
  function shape(t: number): void {
    const ratio = warp.ratioAt(t);
    const s = (envelope.keep ? ratio : 1) / envelope.shift;
    if (s === 1) {
      env.fill(1);
      return;
    }
    for (let b = 0; b <= half; b++) logMag[b] = 0.5 * Math.log(power[b] + 1e-20);
    // The spacing of the partials, as the first strong peak of the cepstrum.
    for (let b = 0; b < N; b++) work.re[b] = logMag[b <= half ? b : N - b];
    work.im.fill(0);
    fft.inverse(work.re, work.im);
    const cepstrum = work.re;
    let peak = 0;
    for (let q = shortest; q <= longest; q++) peak = Math.max(peak, cepstrum[q]);
    let spacing = shortest;
    while (cepstrum[spacing] < 0.7 * peak) spacing++;
    while (spacing < longest && cepstrum[spacing + 1] > cepstrum[spacing]) spacing++;
    if (peak > TONAL) harmonicEnvelope(logMag, N, sampleRate, sampleRate / spacing, env);
    else cepstralEnvelope(logMag, N, shortest, 0, env, work);
    logMag.set(env);
    // A fixed envelope holds 1/ratio times as many partials; √ratio keeps the level.
    const level = envelope.keep ? 0.5 * Math.log(ratio) : 0;
    for (let b = 0; b <= half; b++) {
      const from = Math.min(half, b * s);
      const i = Math.min(half - 1, Math.floor(from));
      const target = logMag[i] + (from - i) * (logMag[i + 1] - logMag[i]);
      env[b] = Math.exp(level + Math.max(-MAX_GAIN, Math.min(MAX_GAIN, target - logMag[b])));
    }
  }
}
