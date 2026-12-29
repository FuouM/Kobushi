/**
 * mel.ts — log-mel spectrogram as neural vocoders and f0 models expect it.
 *
 * Filters: Slaney's mel scale (linear below 1 kHz, logarithmic above) and area
 * normalisation, the defaults of librosa.filters.mel:
 *   M. Slaney, "Auditory Toolbox," Interval Research Tech. Rep. 1998-010.
 * Frames: periodic Hann window, magnitude spectrum, natural log. Frame i
 * starts at i·hop − (fftSize − hop)/2 with the signal mirrored past its ends
 * (HiFi-GAN's framing), so it is centred on sample i·hop + hop/2. With
 * `centred` it is centred on sample i·hop (the framing of torch.stft).
 */

import { getFFT, hann, isPowerOfTwo, nextPowerOfTwo } from './fft.ts';

export interface MelConfig {
  sampleRate: number;
  /** FFT and window size, a power of two. */
  fftSize: number;
  hop: number;
  bands: number;
  fmin: number;
  fmax: number;
  /** Mel magnitudes are raised to this before the log. */
  floor: number;
  /** Added to each bin's power before the square root. Default 0. */
  powerFloor?: number;
  /** Centre frame i on sample i·hop instead of i·hop + hop/2, one frame more. Default false. */
  centred?: boolean;
}

const LOG_STEP = Math.log(6.4) / 27;
const hzToMel = (f: number) => (f < 1000 ? (3 * f) / 200 : 15 + Math.log(f / 1000) / LOG_STEP);
const melToHz = (m: number) => (m < 15 ? (200 * m) / 3 : 1000 * Math.exp(LOG_STEP * (m - 15)));

export interface MelFilter {
  /** First bin with a weight. */
  start: number;
  weights: Float64Array;
}

/** Triangular filters over the bins 0..fftSize/2. */
export function melFilterbank(cfg: Pick<MelConfig, 'sampleRate' | 'fftSize' | 'bands' | 'fmin' | 'fmax'>): MelFilter[] {
  const { sampleRate, fftSize, bands, fmin, fmax } = cfg;
  const lo = hzToMel(fmin);
  const hi = hzToMel(fmax);
  const edges = Array.from({ length: bands + 2 }, (_, i) => melToHz(lo + ((hi - lo) * i) / (bands + 1)));
  const binHz = sampleRate / fftSize;
  const half = fftSize / 2;
  return Array.from({ length: bands }, (_, m) => {
    const [a, b, c] = [edges[m], edges[m + 1], edges[m + 2]];
    const start = Math.min(half + 1, Math.ceil(a / binHz));
    const end = Math.max(start, Math.min(half + 1, Math.ceil(c / binHz)));
    const weights = new Float64Array(end - start);
    for (let k = start; k < end; k++) {
      const f = k * binHz;
      weights[k - start] = (Math.max(0, Math.min((f - a) / (b - a), (c - f) / (c - b))) * 2) / (c - a);
    }
    return { start, weights };
  });
}

export interface LogMel {
  /** frames × bands, one frame after another. */
  data: Float32Array;
  frames: number;
  bands: number;
}

/** DFT of any size: `run` transforms `re`, `im` in place (their first `size` values). */
interface Dft {
  re: Float64Array;
  im: Float64Array;
  run(): void;
}

/** The FFT for powers of two, Bluestein's chirp-z convolution for other sizes. */
function dft(size: number): Dft {
  if (isPowerOfTwo(size)) {
    const re = new Float64Array(size);
    const im = new Float64Array(size);
    const fft = getFFT(size);
    return { re, im, run: () => fft.forward(re, im) };
  }
  const m = nextPowerOfTwo(2 * size - 1);
  const fft = getFFT(m);
  const re = new Float64Array(m);
  const im = new Float64Array(m);
  // Chirp e^(−iπk²/size) and the spectrum of its conjugate.
  const cos = new Float64Array(size);
  const sin = new Float64Array(size);
  const bRe = new Float64Array(m);
  const bIm = new Float64Array(m);
  for (let k = 0; k < size; k++) {
    const angle = (Math.PI * ((k * k) % (2 * size))) / size;
    cos[k] = Math.cos(angle);
    sin[k] = Math.sin(angle);
    bRe[k] = bRe[(m - k) % m] = cos[k];
    bIm[k] = bIm[(m - k) % m] = sin[k];
  }
  fft.forward(bRe, bIm);
  const chirp = (): void => {
    for (let k = 0; k < size; k++) {
      const r = re[k];
      re[k] = r * cos[k] + im[k] * sin[k];
      im[k] = im[k] * cos[k] - r * sin[k];
    }
  };
  return {
    re,
    im,
    run() {
      chirp();
      re.fill(0, size);
      im.fill(0, size);
      fft.forward(re, im);
      // Multiply, then invert with a forward transform of the conjugate.
      for (let k = 0; k < m; k++) {
        const r = re[k] * bRe[k] - im[k] * bIm[k];
        im[k] = -(re[k] * bIm[k] + im[k] * bRe[k]);
        re[k] = r;
      }
      fft.forward(re, im);
      for (let k = 0; k < size; k++) {
        re[k] /= m;
        im[k] /= -m;
      }
      chirp();
    },
  };
}

/**
 * Log-mel spectrogram, ⌊length / hop⌋ frames (one more if `centred`). With `formantShift` φ the
 * window and transform are φ times as long and bin k still counts as bin k:
 * the spectrum is stretched by φ, formants and harmonics with it (the
 * "key shift" the pitch-controllable vocoders are trained with).
 */
export function logMel(x: Float32Array, cfg: MelConfig, formantShift = 1): LogMel {
  const { fftSize, hop, bands, floor } = cfg;
  const n = x.length;
  const frames = Math.floor(n / hop) + (cfg.centred ? 1 : 0);
  const data = new Float32Array(frames * bands);
  const filters = melFilterbank(cfg);
  const size = Math.round(fftSize * formantShift);
  const window = hann(size);
  const { re, im, run } = dft(size);
  const half = fftSize / 2;
  const used = Math.min(half, size >> 1);
  const gain = fftSize / size;
  const magnitude = new Float64Array(half + 1);
  const powerFloor = cfg.powerFloor ?? 0;
  const step = cfg.centred ? 0 : hop;
  const lead = Math.floor((size - step) / 2);
  // A signal shorter than the padding can't be mirrored; zeros then.
  const mirror = n > size - step - lead;
  for (let i = 0; i < frames; i++) {
    const start = i * hop - lead;
    for (let j = 0; j < size; j++) {
      let s = start + j;
      if (mirror) s = s < 0 ? -s : s >= n ? 2 * (n - 1) - s : s;
      re[j] = s >= 0 && s < n ? x[s] * window[j] : 0;
    }
    im.fill(0, 0, size);
    run();
    for (let k = 0; k <= used; k++) magnitude[k] = gain * Math.sqrt(re[k] * re[k] + im[k] * im[k] + powerFloor);
    for (let m = 0; m < bands; m++) {
      const { start: k0, weights } = filters[m];
      let sum = 0;
      for (let k = 0; k < weights.length; k++) sum += weights[k] * magnitude[k0 + k];
      data[i * bands + m] = Math.log(Math.max(floor, sum));
    }
  }
  return { data, frames, bands };
}
