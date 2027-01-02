/**
 * astraf0-light.ts — AstraF0_Light neural pitch tracker (1.08 M parameters,
 * 8-bit), built in: needs no model file and no ONNX runtime, only WebAssembly
 * SIMD.
 *
 * https://github.com/KdaiP/AstraF0_light (MIT), commit 9da4e74.
 *
 * This is the package's own C++, compiled to WebAssembly by
 * scripts/astraf0-light/build.py. Around the network it has nearly 2,000
 * lines of tuned rules (level, echo, steady tones, voicing, period refinement) that
 * its accuracy rests on. Compiled, they give what the Python package gives;
 * see test/astraf0-light.test.ts.
 *
 * The module is 0.5 MB, so this tracker is its own function and not one of
 * trackF0's methods: bundlers leave it out unless it is used.
 */

import { ASTRAF0_LIGHT_WASM_BASE64 } from './astraf0-light-wasm.ts';
import type { PitchBinTrack } from './pitch-bins.ts';
import { resampleRate } from './resample.ts';
import { instantiateStandalone, type WasmMemory } from './wasm/runtime.ts';

const RATE = 16000;
const HOP = 160;
const FMIN = 32.7;
const FMAX = 1975.5;

interface Module {
  readonly memory: WasmMemory;
  _initialize(): void;
  alloc(bytes: number): number;
  release(pointer: number): void;
  /** 0, or −1 when a sample is not finite. A threshold below 0 keeps every frame's pitch. */
  predict(audio: number, samples: number, threshold: number, hz: number, confidence: number): number;
}

let loaded: Module | undefined;

/** The module, compiled and its weights unpacked (about 0.1 s) on first use. */
function load(): Module {
  if (!loaded) {
    const bytes = Uint8Array.from(atob(ASTRAF0_LIGHT_WASM_BASE64), (c) => c.charCodeAt(0));
    const module = instantiateStandalone<Module>(bytes);
    module._initialize();
    loaded = module;
  }
  return loaded;
}

export interface AstraF0LightOptions {
  /** Lowest pitch reported, Hz: frames that sound lower are unvoiced. Default 32.7. */
  fmin?: number;
  /** Highest pitch reported, Hz: frames that sound higher are unvoiced. Default 1975.5. */
  fmax?: number;
  /** A frame is voiced when its confidence exceeds this. Default 0.3, as in the package. */
  threshold?: number;
}

/**
 * AstraF0_Light over a whole signal. Frame i is centred on input sample i·hop,
 * hop = sampleRate / 100. Throws where WebAssembly SIMD is missing.
 */
export function astraF0Light(x: Float32Array, sampleRate: number, opts: AstraF0LightOptions = {}): PitchBinTrack {
  const fmin = opts.fmin ?? FMIN;
  const fmax = opts.fmax ?? FMAX;
  if (!(fmin < fmax)) throw new RangeError('astraf0-light: need fmin < fmax');
  const threshold = Math.fround(opts.threshold ?? 0.3);
  const signal = resampleRate(x, sampleRate, RATE);
  const n = signal.length;
  const frames = Math.floor(n / HOP) + 1;

  const { alloc, release, predict, memory } = load();
  const audio = alloc(4 * (n + 2 * frames));
  if (audio === 0) throw new RangeError('astraf0-light: the signal does not fit in memory');
  let f0: Float32Array;
  let confidence: Float32Array;
  try {
    const hz = audio + 4 * n;
    new Float32Array(memory.buffer, audio, n).set(signal);
    if (predict(audio, n, -1, hz, hz + 4 * frames) !== 0) throw new RangeError('astraf0-light: the signal has NaN or infinite samples');
    // Copies, and made only now: predict may have replaced the buffer.
    f0 = new Float32Array(memory.buffer, hz, frames).slice();
    confidence = new Float32Array(memory.buffer, hz + 4 * frames, frames).slice();
  } finally {
    release(audio);
  }
  return {
    f0,
    voiced: Uint8Array.from(f0, (f, i) => (confidence[i] > threshold && f >= fmin && f <= fmax ? 1 : 0)),
    aperiodicity: confidence.map((c) => 1 - c),
    confidence,
    hop: (HOP * sampleRate) / RATE,
    sampleRate,
  };
}
