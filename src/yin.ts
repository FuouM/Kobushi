/**
 * yin.ts — YIN fundamental-frequency (f0) estimator.
 *
 * Follows: A. de Cheveigné and H. Kawahara, "YIN, a fundamental frequency
 * estimator for speech and music," J. Acoust. Soc. Am. 111(4):1917–1930, 2002.
 *
 * Steps implemented (numbering as in the paper):
 *   2. difference function d(τ)                (computed via FFT cross-correlation)
 *   3. cumulative mean normalized difference d'(τ)
 *   4. absolute threshold (first dip below `threshold`, then walk to its minimum)
 *   5. parabolic interpolation around the chosen lag
 * Step 6 ("best local estimate") is approximated by an optional median filter
 * over the frame track (see `smoothF0`).
 *
 * Cost per frame: two FFTs of size nextPow2(W + τmax). Latency: one frame,
 * i.e. (W + τmax)/2 samples look-ahead around each frame centre.
 */

import { getFFT, nextPowerOfTwo } from './fft.ts';

export interface YinOptions {
  /** Lowest f0 to search, Hz (sets τmax). Default 60. */
  fmin?: number;
  /** Highest f0 to search, Hz (sets τmin). Default 800. */
  fmax?: number;
  /** Integration window W in samples. Default ≈ 25 ms rounded. */
  windowSize?: number;
  /** Hop between frame centres in samples. Default ≈ 5 ms. */
  hop?: number;
  /** Absolute threshold on d'(τ). Default 0.15. */
  threshold?: number;
  /** Frames whose RMS is below this are unvoiced. Default 1e-3 (≈ −60 dBFS). */
  rmsThreshold?: number;
}

export interface F0Track {
  /** f0 per frame in Hz (estimate is kept even when unvoiced; check `voiced`). */
  f0: Float32Array;
  /** 1 when the frame is judged voiced. */
  voiced: Uint8Array;
  /** d'(τ*) at the chosen lag: 0 = perfectly periodic, ~1 = noise. */
  aperiodicity: Float32Array;
  /** Frame-centre spacing in samples; frame i is centred on sample i*hop. */
  hop: number;
  sampleRate: number;
}

/** Run YIN over a whole signal. Frame i is centred on sample i*hop. */
export function yin(x: Float32Array, sampleRate: number, opts: YinOptions = {}): F0Track {
  const { tauMin, tauMax, window: W, hop, segment: segLen } = yinLayout(sampleRate, opts);
  const threshold = opts.threshold ?? 0.15;
  const rmsThreshold = opts.rmsThreshold ?? 1e-3;
  const pick: PeriodPick = { tau: 0, voiced: false, aperiodicity: 1 };
  const M = nextPowerOfTwo(segLen);
  const fft = getFFT(M);

  const nFrames = Math.max(1, Math.floor(x.length / hop) + 1);
  const f0 = new Float32Array(nFrames);
  const voiced = new Uint8Array(nFrames);
  const aper = new Float32Array(nFrames);

  const seg = new Float64Array(segLen);
  const zRe = new Float64Array(M);
  const zIm = new Float64Array(M);
  const d = new Float64Array(tauMax + 1);
  const dn = new Float64Array(tauMax + 1);
  const cumE = new Float64Array(segLen + 1);

  for (let fi = 0; fi < nFrames; fi++) {
    const centre = fi * hop;
    const start = centre - (segLen >> 1);
    for (let j = 0; j < segLen; j++) {
      const idx = start + j;
      seg[j] = idx >= 0 && idx < x.length ? x[idx] : 0;
    }
    // Energy of the W-window for silence gating.
    let e0 = 0;
    for (let j = 0; j < W; j++) e0 += seg[j] * seg[j];
    const rms = Math.sqrt(e0 / W);

    // Cross-correlation r(τ) = Σ_{j<W} s[j] s[j+τ] via FFT.
    // Both signals are real, so one transform of a + i·b holds both spectra:
    // A = (Z[k] + Z*[−k]) / 2, B = (Z[k] − Z*[−k]) / 2i.
    zRe.fill(0);
    zIm.fill(0);
    for (let j = 0; j < W; j++) zRe[j] = seg[j];
    for (let j = 0; j < segLen; j++) zIm[j] = seg[j];
    fft.forward(zRe, zIm);
    for (let k = 0; k <= M >> 1; k++) {
      const q = (M - k) & (M - 1);
      const aRe = (zRe[k] + zRe[q]) / 2;
      const aIm = (zIm[k] - zIm[q]) / 2;
      const bRe = (zIm[k] + zIm[q]) / 2;
      const bIm = (zRe[q] - zRe[k]) / 2;
      // conj(A)·B, Hermitian
      const r = aRe * bRe + aIm * bIm;
      const i = aRe * bIm - aIm * bRe;
      zRe[k] = r;
      zIm[k] = i;
      zRe[q] = r;
      zIm[q] = q === k ? i : -i;
    }
    fft.inverse(zRe, zIm);

    // Running energy of shifted windows: E(τ) = Σ_{j<W} s[j+τ]^2.
    cumE[0] = 0;
    for (let j = 0; j < segLen; j++) cumE[j + 1] = cumE[j] + seg[j] * seg[j];

    // Step 2: difference function; step 3: CMND.
    d[0] = 0;
    dn[0] = 1;
    let running = 0;
    for (let tau = 1; tau <= tauMax; tau++) {
      const eTau = cumE[tau + W] - cumE[tau];
      const v = e0 + eTau - 2 * zRe[tau];
      d[tau] = v > 0 ? v : 0;
      running += d[tau];
      dn[tau] = running > 0 ? (d[tau] * tau) / running : 1;
    }

    pickPeriod(dn, 0, tauMin, tauMax, threshold, pick);
    f0[fi] = sampleRate / pick.tau;
    voiced[fi] = pick.voiced && rms >= rmsThreshold ? 1 : 0;
    aper[fi] = pick.aperiodicity;
  }
  return { f0, voiced, aperiodicity: aper, hop, sampleRate };
}

/** YIN's lag range and frame layout for a sample rate and options; shared by `yin` and `yinFromPicks`. */
export function yinLayout(sampleRate: number, opts: YinOptions = {}): { tauMin: number; tauMax: number; window: number; hop: number; segment: number } {
  const window = opts.windowSize ?? Math.round(0.025 * sampleRate);
  const hop = opts.hop ?? Math.max(1, Math.round(0.005 * sampleRate));
  const tauMin = Math.max(2, Math.floor(sampleRate / (opts.fmax ?? 800)));
  const tauMax = Math.max(tauMin + 2, Math.ceil(sampleRate / (opts.fmin ?? 60)));
  return { tauMin, tauMax, window, hop, segment: window + tauMax };
}

/** What `pickPeriod` found in one frame. */
export interface PeriodPick {
  /** Period in samples, refined by parabolic interpolation. */
  tau: number;
  /** A dip under the threshold was found. */
  voiced: boolean;
  /** d'(τ) at the chosen integer lag. */
  aperiodicity: number;
}

/**
 * YIN steps 4 and 5 on one frame's cumulative-mean-normalised difference
 * d'(τ), read from `dn[offset + τ]` for τ = 0..tauMax: absolute threshold,
 * octave check, parabolic interpolation. Writes into `out`.
 */
export function pickPeriod(dn: ArrayLike<number>, offset: number, tauMin: number, tauMax: number, threshold: number, out: PeriodPick): void {
  // Step 4: absolute threshold.
  let best = -1;
  for (let tau = tauMin; tau <= tauMax; tau++) {
    if (dn[offset + tau] < threshold) {
      while (tau + 1 <= tauMax && dn[offset + tau + 1] < dn[offset + tau]) tau++;
      best = tau;
      break;
    }
  }
  // Octave check (added after benchmarking): a strong 2nd harmonic, e.g. a
  // 330 Hz voice with F1 near 660 Hz, can dip under the threshold at T/2.
  // If the dip near 2τ is much deeper, the true period is 2τ.
  if (best > 0 && dn[offset + best] > 0.02) {
    const lo = Math.max(tauMin, 2 * best - 3);
    const hi = Math.min(tauMax, 2 * best + 3);
    let t2 = -1;
    let v2 = Infinity;
    for (let tau = lo; tau <= hi; tau++) {
      if (dn[offset + tau] < v2) {
        v2 = dn[offset + tau];
        t2 = tau;
      }
    }
    if (t2 > 0 && v2 < 0.5 * dn[offset + best]) best = t2;
  }
  out.voiced = best > 0;
  if (best < 0) {
    // No dip under threshold: fall back to the global minimum (unvoiced).
    let minV = Infinity;
    for (let tau = tauMin; tau <= tauMax; tau++) {
      if (dn[offset + tau] < minV) {
        minV = dn[offset + tau];
        best = tau;
      }
    }
  }

  // Step 5: parabolic interpolation on d'.
  const inside = best > tauMin && best < tauMax;
  out.tau = inside ? refinePeriod(best, dn[offset + best - 1], dn[offset + best], dn[offset + best + 1]) : best;
  out.aperiodicity = dn[offset + best];
}

/** YIN step 5: the lag `best` moved to the vertex of the parabola through d' at best − 1, best, best + 1 (a, b, c). */
export function refinePeriod(best: number, a: number, b: number, c: number): number {
  const denom = a - 2 * b + c;
  if (denom > 1e-12) {
    const shift = (0.5 * (a - c)) / denom;
    if (Math.abs(shift) < 1) return best + shift;
  }
  return best;
}

/** Values per frame in the `picks` of `yinFromPicks`. */
export const YIN_PICK_WIDTH = 5;

/**
 * A YIN track from period picks made elsewhere (e.g. on a GPU, where reading
 * back the whole difference function costs more than computing it). Per
 * frame, `picks` holds what `pickPeriod` chooses before step 5: the integer
 * lag, whether a dip under the threshold was found (1 or 0), and d' at the
 * lag before it, at it and after it. `rms` is the frame's window RMS. Frame
 * i is centred on sample i·hop, as in `yin`.
 */
export function yinFromPicks(picks: ArrayLike<number>, rms: ArrayLike<number>, sampleRate: number, opts: YinOptions = {}): F0Track {
  const { tauMin, tauMax, hop } = yinLayout(sampleRate, opts);
  const rmsThreshold = opts.rmsThreshold ?? 1e-3;
  const nFrames = rms.length;
  const f0 = new Float32Array(nFrames);
  const voiced = new Uint8Array(nFrames);
  const aperiodicity = new Float32Array(nFrames);
  for (let fi = 0; fi < nFrames; fi++) {
    const at = fi * YIN_PICK_WIDTH;
    const best = picks[at];
    const inside = best > tauMin && best < tauMax;
    f0[fi] = sampleRate / (inside ? refinePeriod(best, picks[at + 2], picks[at + 3], picks[at + 4]) : best);
    voiced[fi] = picks[at + 1] > 0 && rms[fi] >= rmsThreshold ? 1 : 0;
    aperiodicity[fi] = picks[at + 3];
  }
  return { f0, voiced, aperiodicity, hop, sampleRate };
}

/**
 * Clean up a track: median-filter f0 over voiced neighbours (removes isolated
 * octave jumps) and drop voiced runs shorter than `minRun` frames.
 */
export function smoothF0(track: F0Track, medianWidth = 5, minRun = 3): F0Track {
  const n = track.f0.length;
  const voiced = new Uint8Array(track.voiced);
  // Remove very short voiced runs and fill very short unvoiced gaps.
  let i = 0;
  while (i < n) {
    const v = voiced[i];
    let j = i;
    while (j < n && voiced[j] === v) j++;
    const runLen = j - i;
    if (runLen < minRun && i > 0 && j < n) {
      for (let k = i; k < j; k++) voiced[k] = v ? 0 : 1;
    }
    i = j;
  }
  const f0 = new Float32Array(track.f0);
  const half = medianWidth >> 1;
  const buf: number[] = [];
  for (let k = 0; k < n; k++) {
    if (!voiced[k]) continue;
    buf.length = 0;
    for (let m = k - half; m <= k + half; m++) {
      if (m >= 0 && m < n && voiced[m]) buf.push(track.f0[m]);
    }
    buf.sort((a, b) => a - b);
    f0[k] = buf[buf.length >> 1];
  }
  // Unvoiced frames that were flipped to voiced may hold junk estimates:
  // replace them with the nearest voiced neighbour's value.
  for (let k = 0; k < n; k++) {
    if (voiced[k] && !track.voiced[k]) {
      let l = k - 1;
      while (l >= 0 && !(voiced[l] && track.voiced[l])) l--;
      if (l >= 0) f0[k] = f0[l];
    }
  }
  return { ...track, f0, voiced };
}

/**
 * Per-sample f0 (Hz) by linear interpolation between frame centres.
 * Unvoiced samples get 0.
 */
export function f0PerSample(track: F0Track, length: number): Float32Array {
  const out = new Float32Array(length);
  const n = track.f0.length;
  const hop = track.hop;
  for (let s = 0; s < length; s++) {
    const pos = s / hop;
    const i0 = Math.min(n - 1, Math.floor(pos));
    const i1 = Math.min(n - 1, i0 + 1);
    const frac = pos - i0;
    const v0 = track.voiced[i0];
    const v1 = track.voiced[i1];
    if (v0 && v1) out[s] = track.f0[i0] * (1 - frac) + track.f0[i1] * frac;
    else if (v0 && frac < 0.5) out[s] = track.f0[i0];
    else if (v1 && frac >= 0.5) out[s] = track.f0[i1];
    else out[s] = 0;
  }
  return out;
}

/** Median of voiced-frame f0 within [startSample, endSample). NaN if none. */
export function medianVoicedF0(track: F0Track, startSample = 0, endSample = Infinity): number {
  const vals: number[] = [];
  for (let i = 0; i < track.f0.length; i++) {
    const c = i * track.hop;
    if (c < startSample || c >= endSample) continue;
    if (track.voiced[i]) vals.push(track.f0[i]);
  }
  if (vals.length === 0) return NaN;
  vals.sort((a, b) => a - b);
  return vals[vals.length >> 1];
}
