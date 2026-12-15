/**
 * synth.ts — synthetic voice-like test signal (source–filter model).
 *
 * Source: Rosenberg glottal pulse, differentiated (lip radiation):
 *   A. E. Rosenberg, "Effect of glottal pulse shape on the quality of natural
 *   vowels," J. Acoust. Soc. Am. 49(2B):583–590, 1971.
 * Filter: cascade of two-pole formant resonators, as in
 *   D. H. Klatt, "Software for a cascade/parallel formant synthesizer,"
 *   J. Acoust. Soc. Am. 67(3):971–995, 1980.
 *
 * Optional vibrato (sinusoidal f0 modulation) and an unvoiced (high-passed
 * noise) segment to exercise voiced/unvoiced handling.
 */

export interface Formant {
  freq: number;
  bandwidth: number;
}

export interface SynthVoiceOptions {
  sampleRate?: number;
  /** Seconds. Default 2. */
  duration?: number;
  /** Mean f0 in Hz. Default 150. */
  f0?: number;
  /** Relative vibrato depth (0.03 = ±3 %). Default 0. */
  vibratoDepth?: number;
  /** Vibrato rate, Hz. Default 5.5. */
  vibratoRate?: number;
  /** Default /a/-like: 700, 1220, 2600 Hz. */
  formants?: Formant[];
  /** [start, end] seconds of an unvoiced noise segment, or null. Default [0.8, 1.1]. */
  noiseSegment?: [number, number] | null;
  /** Output peak level. Default 0.8. */
  peak?: number;
  /** PRNG seed for the noise. Default 1. */
  seed?: number;
}

export const DEFAULT_FORMANTS: Formant[] = [
  { freq: 700, bandwidth: 110 },
  { freq: 1220, bandwidth: 120 },
  { freq: 2600, bandwidth: 160 },
];

/** Rosenberg glottal flow over one period; phase in [0,1). */
function rosenberg(phase: number, openQ = 0.4, closeQ = 0.16): number {
  if (phase < openQ) return 0.5 * (1 - Math.cos((Math.PI * phase) / openQ));
  if (phase < openQ + closeQ) return Math.cos((Math.PI * (phase - openQ)) / (2 * closeQ));
  return 0;
}

/** Small deterministic PRNG (mulberry32). */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface SynthVoiceResult {
  signal: Float32Array;
  /** Per-sample true f0 (0 inside the noise segment). */
  f0: Float32Array;
  sampleRate: number;
}

export function synthVoice(opts: SynthVoiceOptions = {}): SynthVoiceResult {
  const sr = opts.sampleRate ?? 44100;
  const dur = opts.duration ?? 2;
  const f0m = opts.f0 ?? 150;
  const vd = opts.vibratoDepth ?? 0;
  const vr = opts.vibratoRate ?? 5.5;
  const formants = opts.formants ?? DEFAULT_FORMANTS;
  const noiseSeg = opts.noiseSegment === undefined ? [0.8, 1.1] : opts.noiseSegment;
  const peak = opts.peak ?? 0.8;
  const rand = mulberry32(opts.seed ?? 1);
  const L = Math.round(sr * dur);

  const src = new Float64Array(L);
  const f0 = new Float32Array(L);
  const ramp = Math.round(0.01 * sr);
  let phase = 0;
  let prevFlow = 0;
  let hpPrevIn = 0;
  let hpPrevOut = 0;
  for (let n = 0; n < L; n++) {
    const t = n / sr;
    // Voicing gain: 0 inside the noise segment, 10 ms ramps at the edges.
    let gV = 1;
    let gN = 0;
    if (noiseSeg) {
      const s0 = Math.round(noiseSeg[0] * sr);
      const s1 = Math.round(noiseSeg[1] * sr);
      if (n >= s0 && n < s1) {
        gV = Math.max(0, Math.min(1, Math.max(s0 + ramp - n, n - (s1 - ramp)) / ramp));
        gN = 1 - gV;
      }
    }
    const fInst = f0m * (1 + vd * Math.sin(2 * Math.PI * vr * t));
    phase += fInst / sr;
    phase -= Math.floor(phase);
    const flow = rosenberg(phase);
    const dflow = (flow - prevFlow) * sr / fInst; // derivative, roughly level-independent of f0
    prevFlow = flow;
    // High-passed white noise for the unvoiced part.
    const wn = rand() * 2 - 1;
    const hp = 0.95 * (hpPrevOut + wn - hpPrevIn);
    hpPrevIn = wn;
    hpPrevOut = hp;
    src[n] = gV * dflow * 0.1 + gN * hp * 0.25;
    f0[n] = gV > 0.5 ? fInst : 0;
  }

  // Cascade formant resonators (unity DC gain each).
  let sig = src;
  for (const fm of formants) {
    const r = Math.exp((-Math.PI * fm.bandwidth) / sr);
    const theta = (2 * Math.PI * fm.freq) / sr;
    const c1 = 2 * r * Math.cos(theta);
    const c2 = -r * r;
    const g = 1 - c1 - c2;
    const out = new Float64Array(L);
    let y1 = 0;
    let y2 = 0;
    for (let n = 0; n < L; n++) {
      const y = g * sig[n] + c1 * y1 + c2 * y2;
      out[n] = y;
      y2 = y1;
      y1 = y;
    }
    sig = out;
  }

  let mx = 0;
  for (let n = 0; n < L; n++) mx = Math.max(mx, Math.abs(sig[n]));
  const signal = new Float32Array(L);
  const s = mx > 0 ? peak / mx : 1;
  for (let n = 0; n < L; n++) signal[n] = sig[n] * s;
  return { signal, f0, sampleRate: sr };
}
