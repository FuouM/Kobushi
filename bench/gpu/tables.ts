/**
 * tables.ts — the library's own constants for the GPU graphs.
 *
 *   node --experimental-strip-types --no-warnings bench/gpu/tables.ts [--out .scratch/models/gpu-dsp] [--rates 44100,48000]
 *
 * Writes tables_<sr>.json, which bench/gpu/graphs.py and bench/gpu/dsp.ts
 * read: the graphs' fixed shape (rows per batch, samples per row: the
 * bench's longest clip), and the SHS tables. Those come out of the library's
 * code (its grid and linear map, the resampler's coefficients measured from
 * impulses), so the graphs use the numbers the CPU path uses instead of a
 * second derivation of them, where a last-digit difference in a logarithm
 * could move a `ceil`.
 */

import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { hann, resampleByStep } from '../../src/index.ts';
import { MAX_SECONDS } from '../corpora/prepare.ts';
import { F0_RANGE } from '../metrics.ts';
import { frameSizes, PGHI_TOLERANCE } from '../../src/phaseVocoder.ts';
import { lpcLayout } from '../../src/lpc.ts';
import { PghiIntegrator } from '../../src/pghi.ts';
import { GRAIN_PHASES, GRAIN_TAPS, sincTable } from '../../src/psola.ts';
import { getKernel, TABLE_RES } from '../../src/resample.ts';
import { wsolaLayout } from '../../src/wsola.ts';
import { shsGrid, shsSumMatrix } from '../../src/shs.ts';
import { signalsmithLayout } from '../../src/signalsmith.ts';
import { makeWindow } from '../../src/windows.ts';
import { getFFTSizeForCheapTrick } from '../../src/world/cheaptrick.ts';
import { d4cLayout } from '../../src/world/d4c.ts';
import { getDCRemover } from '../../src/world/synthesis.ts';
import { kCeilF0, kFloorF0, kLog2, matlabRound, Randn } from '../../src/world/common.ts';
import { WORLD_CLASSES, WORLD_F0_CAP, WORLD_FRAME_MS, WORLD_PULSES, WORLD_PULSES_SMALL } from './world-shape.ts';

/**
 * Rows per GPU run. The analysis graph holds about 0.4 GB of GPU memory per
 * row at 6 s (measured: 2.2 GB at 6 rows), and there is one such session per
 * sample rate, beside the SHS graph's. One row: every part of the bench's
 * device side together has to fit a 12 GB card beside the desktop.
 */
const BATCH = 1;

const gcd = (a: number, b: number): number => (b === 0 ? a : gcd(b, a % b));

/**
 * `resampleByStep` from `from` to `to` Hz as a strided convolution: output
 * m·phases + p is Σ_j kernel[p][j] · input[m·stride + j − pad]. The
 * coefficients are read off the resampler's response to unit impulses.
 */
function resampleKernel(from: number, to: number): { step: number; phases: number; stride: number; pad: number; taps: number; kernel: number[][] } {
  const step = from / to;
  const g = gcd(from, to);
  const stride = from / g;
  const phases = to / g;
  // resampleByStep's defaults: 16 zero crossings, rolloff 0.94.
  const reach = 16 / (Math.min(1, 1 / step) * 0.94);
  const lo = Math.ceil(-reach);
  const hi = Math.floor((phases - 1) * step + reach);
  const taps = hi - lo + 1;
  // Far enough in for the first tap to exist, with room for the last.
  const m0 = Math.ceil(-lo / stride) + 1;
  const length = m0 * stride + hi + Math.ceil(reach) + stride;
  const kernel = Array.from({ length: phases }, () => new Array<number>(taps).fill(0));
  const impulse = new Float32Array(length);
  for (let j = 0; j < taps; j++) {
    const at = m0 * stride + lo + j;
    impulse[at] = 1;
    const out = resampleByStep(impulse, step, (m0 + 1) * phases);
    impulse[at] = 0;
    for (let p = 0; p < phases; p++) kernel[p][j] = out[m0 * phases + p];
  }
  return { step, phases, stride, pad: -lo, taps, kernel };
}

function shsTables(sampleRate: number, maxSamples: number) {
  const grid = shsGrid(sampleRate);
  const frames = Math.floor(maxSamples / grid.hop) + 1;
  return {
    grid,
    /** Frame f's centre in the band-limited signal, as shsPitch rounds it. */
    centres: Array.from({ length: frames }, (_, fi) => Math.round(((fi * grid.hop) / sampleRate) * grid.rate)),
    window: Array.from(hann(grid.frameLen, false)),
    /** [kMax − kMin + 1][nfft/2 + 1], row-major. */
    sumMatrix: Array.from(shsSumMatrix(sampleRate)),
    resample: resampleKernel(sampleRate, grid.rate),
  };
}

function worldTables(sampleRate: number, maxSamples: number) {
  const fftSize = getFFTSizeForCheapTrick(sampleRate);
  const d4c = d4cLayout(sampleRate);
  if (d4c.loveTrainFftSize !== d4c.fftSize) throw new Error(`the WORLD graphs share one FFT size between D4C and its love train; ${sampleRate} Hz has ${d4c.fftSize} and ${d4c.loveTrainFftSize}`);
  const frames = Math.trunc((1000 * maxSamples) / sampleRate / WORLD_FRAME_MS) + 1;
  const positions = Array.from({ length: frames }, (_, i) => (i * WORLD_FRAME_MS) / 1000);
  const randn = new Randn();
  // Bins a rectangle of `hz` can reach either side, and bins that can lie below f0.
  const reach = (hz: number, size: number) => Math.ceil((hz * size) / sampleRate / 2 + 0.5);
  const below = (size: number) => Math.trunc((WORLD_F0_CAP * size) / sampleRate) + 2;
  return {
    frames,
    pulses: WORLD_PULSES,
    pulsesSmall: WORLD_PULSES_SMALL,
    classes: WORLD_CLASSES,
    fftSize,
    positions,
    /** matlabRound(position · fs + 0.001): the sample a frame's window is centred on. */
    origins: positions.map((p) => matlabRound(p * sampleRate + 0.001)),
    dcReach: below(fftSize),
    smoothReach: reach((WORLD_F0_CAP * 2) / 3, fftSize),
    d4cFftSize: d4c.fftSize,
    d4cDcReach: below(d4c.fftSize),
    d4cSmoothReach: reach(WORLD_F0_CAP, d4c.fftSize),
    bands: d4c.bands,
    bandWindow: Array.from(d4c.window),
    /** Safeguard noise for D4C's four windows, from the library's generator. */
    dither: Array.from({ length: 4 * d4c.fftSize }, () => randn.next()),
    dcRemover: Array.from(getDCRemover(fftSize)),
  };
}

/** Candidate evaluations per run of the Harvest refinement graph (bench/gpu/harvest.ts makes as many runs as a signal needs). */
const HARVEST_SLOTS = 8192;
/** Window widths the Harvest refinement graphs split the widest one into: a graph for windows up to width / part, with part times the rows. */
const HARVEST_PARTS = [2, 1];
/** Runs of the Harvest bank graph per signal, each over as many of the channels: the graph's GPU memory goes with its channel count. */
const HARVEST_GROUPS = 2;

/**
 * Harvest's layout (src/world/harvest.ts harvestGeneralBody with harvestRaw's
 * defaults) at 1 ms frames: the decimation, the band-pass channels and the
 * frame positions, in the library's own arithmetic.
 */
function harvestTables(sampleRate: number, maxSamples: number) {
  const decimation = Math.max(Math.min(matlabRound(sampleRate / 8000), 12), 1);
  const fs = sampleRate / decimation;
  const adjFloor = kFloorF0 * 0.9;
  const channels = 1 + Math.trunc((Math.log((kCeilF0 * 1.1) / adjFloor) / kLog2) * 40);
  const boundaries = Array.from({ length: channels }, (_, i) => adjFloor * Math.pow(2, (i + 1) / 40));
  const frames = Math.trunc((1000 * maxSamples) / sampleRate) + 1;
  // refinedF0's window is 2 * halfLen + 1 samples; candidates lie at or above the floor (0.1 % of slack for float32).
  const halfLen = Math.trunc((1.5 * fs) / (kFloorF0 * 0.999) + 1);
  const window = 2 * halfLen + 1;
  return {
    decimation,
    fs,
    samples: Math.ceil(maxSamples / decimation),
    frames,
    f0Floor: kFloorF0,
    f0Ceil: kCeilF0,
    boundaries,
    /** The band-pass filter of a channel has 2 * half + 1 taps. */
    halves: boundaries.map((b) => matlabRound((fs / b) * 2)),
    /** Frame positions in decimated samples. */
    positions: Array.from({ length: frames }, (_, i) => (i / 1000) * fs),
    /** The refinement graphs, narrowest first: the longest window (samples) and the rows of each. */
    refine: HARVEST_PARTS.map((part) => ({ window: Math.ceil(window / part), slots: HARVEST_SLOTS * part })),
    groups: HARVEST_GROUPS,
    window,
    /** refinedF0's largest DFT size: its twiddles for every size come from one table of this many points. */
    circle: Math.trunc(Math.pow(2, 2 + Math.trunc(Math.log(window) / kLog2))),
  };
}

/**
 * The largest pitch ratio of each size of the phase-vocoder graphs: a shift
 * runs on the smallest that holds its ratio (1 / the last is the smallest
 * ratio of all). A graph's cost goes with its frames, and a ratio up to 1
 * stretches no further than the signal.
 */
const PV_MAX_SEMITONES = [0, 7, 12];
/** The highest f0 the harmonic envelope's peak search reaches (the SHS tracker's ceiling is 1000 Hz). */
const PV_F0_CAP = 1200;

/**
 * The phase vocoder's layout (src/phaseVocoder.ts pvShift at its defaults)
 * for each size of PV_MAX_SEMITONES, and the resampler's kernel table.
 */
function pvTables(sampleRate: number, maxSamples: number) {
  const { N, Hs } = frameSizes(sampleRate, {});
  const half = N >> 1;
  // resampleByStep's defaults.
  const sinc = { halfWidth: 16, beta: 8.6, rolloff: 0.94 };
  // harmonicEnvelope's search at the f0 cap: +/- w bins around each predicted harmonic.
  const capBins = (PV_F0_CAP * N) / sampleRate;
  const w = Math.max(1, Math.round(0.3 * capBins));
  return {
    fftSize: N,
    hop: Hs,
    // A graph's work grows with the stretch it holds, so the bench's upward shifts each get the smallest that fits.
    sizes: PV_MAX_SEMITONES.map((semitones) => {
      const maxRatio = Math.pow(2, semitones / 12);
      const stretched = Math.round(maxSamples * maxRatio);
      // Input samples the kernel spans either side at the size's lowest cutoff, rolloff / maxRatio.
      const reach = Math.floor(sinc.halfWidth / (sinc.rolloff / maxRatio));
      return {
        /** The graphs' names end in it: `pv_<name>_<sr>.onnx`. */
        name: `s${semitones}`,
        maxRatio,
        /** Frames of the longest stretch: pvStretchMapped's K. */
        frames: Math.ceil((stretched + 2 * half) / Hs) + 1,
        /** Samples of the longest stretch. */
        stretched,
        /** The resampler reads `taps` stretched samples from floor(t) + tapLo on. */
        tapLo: -reach,
        taps: 2 * reach + 2,
      };
    }),
    window: Array.from(makeWindow('hann', N, true)),
    kernel: Array.from(getKernel(sinc.halfWidth, sinc.beta).table),
    kernelRes: TABLE_RES,
    rolloff: sinc.rolloff,
    /** cepstralEnvelope's order for unvoiced frames. */
    cepstralOrder: Math.max(1, Math.min(Math.round(sampleRate / 1000), half - 1)),
    /** The envelope gain's upper clamp, natural log (maxEnvelopeGainDb's default, 40 dB). */
    maxLogGain: (40 / 20) * Math.LN10,
    f0Cap: PV_F0_CAP,
    /** Bins past a harmonic the search for the next one can reach. */
    harmonicReach: Math.round(capBins + w),
    /** Window sizes 2^0 .. 2^(levels - 1) cover the widest search (2 w + 1 bins) in two. */
    harmonicLevels: 32 - Math.clz32(2 * w + 1),
    /** PghiIntegrator's relative magnitude tolerance. */
    pghiTolerance: PGHI_TOLERANCE,
  };
}

/**
 * PSOLA's overlap-add (src/psola.ts psolaRender, Hann grains, formants
 * kept): grains go to classes in turn, the grains of a class must not
 * overlap. Voiced grains reach about two periods and follow each other at a
 * period / ratio or more (ratios up to 2), unvoiced ones a hop apart.
 */
const PSOLA_LAYOUT = { voicedClasses: 8, voicedGrains: 2048, unvoicedClasses: 4, unvoicedGrains: 512 };

function psolaTables() {
  return { ...PSOLA_LAYOUT, taps: GRAIN_TAPS, phases: GRAIN_PHASES, interpolator: Array.from(sincTable()) };
}

/**
 * Signalsmith Stretch's layout (src/signalsmith.ts at the bench's options)
 * for the longest clip: the blocks from the library's first, -ceil(B / H),
 * to its last, ceil((n + B) / H).
 */
function signalsmithTables(sampleRate: number, maxSamples: number) {
  const { block, interval, fftSize, window, peak, longStep, slew } = signalsmithLayout(sampleRate);
  const firstBlock = -Math.ceil(block / interval);
  const lastBlock = Math.ceil((maxSamples + block) / interval);
  return { blockSize: block, interval, fftSize, window: Array.from(window), peak, longStep, slew, firstBlock, blocks: lastBlock - firstBlock + 1 };
}

/**
 * WSOLA's layout (src/wsola.ts wsolaShift at its defaults): per size of
 * PV_MAX_SEMITONES the frames of the longest stretch and the resampler (the
 * phase vocoder's).
 */
function wsolaTables(sampleRate: number, maxSamples: number, pvSizes: { name: string; maxRatio: number; tapLo: number; taps: number }[]) {
  const { N, Hs, delta } = wsolaLayout(sampleRate);
  return {
    frameSize: N,
    hop: Hs,
    delta,
    /** The padded input (wsolaPadded) of the longest clip. */
    padded: maxSamples + 2 * N + 2 * delta,
    sizes: pvSizes.map(({ name, maxRatio, tapLo, taps }) => {
      const stretched = Math.round(maxSamples * maxRatio);
      return { name, maxRatio, stretched, frames: Math.ceil((stretched + N / 2) / Hs) + 1, tapLo, taps };
    }),
    window: Array.from(makeWindow('hann', N, true)),
  };
}

/**
 * The random phases PghiIntegrator gives the bins below its tolerance, in
 * the order it draws them, `count` of them: an integrator run on frames of
 * zeros draws one per bin.
 */
function pghiRandomPhases(N: number, Hs: number, count: number): Float32Array {
  const bins = (N >> 1) + 1;
  const integrator = new PghiIntegrator(N, PGHI_TOLERANCE);
  const zeros = new Float64Array(bins);
  const frame = new Float64Array(bins);
  const out = new Float32Array(count);
  for (let i = 0; i < count; i += bins) {
    integrator.frame(zeros, zeros, zeros, zeros, Hs, frame);
    out.set(frame.subarray(0, Math.min(bins, count - i)), i);
  }
  return out;
}

/** Samples either side of the signal the harmonic graphs can read (zeros): past the widest whisp frame at its steepest chirp. */
const HARMONIC_PAD = 8192;
/** Points (DFT size times frames) per run of a harmonic analysis graph. */
const HARMONIC_POINTS = 1 << 18;
/** The oscillator bank: blocks per run, harmonics per block. */
const BANK_BLOCKS = 2048;
const BANK_HARMONICS = 16;
/** hnm's residual re-timing: grains per signal, and the grains one sample can take in each of its graphs (a signal runs on the smallest that holds it). */
const RETIME_MARKS = 16384;
const RETIME_SLOTS = [4, 16];

/**
 * The layout of the whisp and hnm graphs (src/whisp.ts, src/hnm.ts at their
 * defaults): frames are grouped in classes by their DFT size, each class a
 * graph of `rows` frames per run.
 */
function harmonicTables(sampleRate: number, maxSamples: number) {
  // Both methods' hopSeconds default.
  const hop = Math.max(1, Math.round(0.005 * sampleRate));
  // whisp.ts analyseFrame: resampleAt(..., { halfWidth: 8 }) with resampleAt's other defaults; `periods` = 8.
  const sinc = { halfWidth: 8, beta: 8.6, rolloff: 0.94 };
  const periods = 8;
  // clampSlope keeps the chirp's f0 above sqrt(1 - 0.6) of its centre value, so a step is at most 1 / that.
  const reach = sinc.halfWidth / (sinc.rolloff * Math.sqrt(0.4));
  // hnm.ts analyse: `periods` = 4, the DFT is nextPowerOfTwo(2 len), the band of a harmonic is under 16 bins wide.
  const hnmSizes = [1024, 2048, 4096, 8192];
  return {
    hop,
    /** Stretches of `hop` samples between frame centres. */
    segments: Math.ceil(maxSamples / hop),
    pad: HARMONIC_PAD,
    whisp: {
      periods,
      /** whisp.ts analyse's frame count at the longest signal. */
      frames: Math.floor((maxSamples - 1) / hop) + 2,
      /** Samples per period of the f0 refinement pass (frames above sampleRate / 64 Hz use half of it). */
      coarse: 128,
      /** Samples per period S of the final pass; a frame is periods * S points. The first class also takes S / 2. */
      classes: [128, 256, 512, 1024].map((size) => ({ size, rows: HARMONIC_POINTS / (periods * size) })),
      kernel: Array.from(getKernel(sinc.halfWidth, sinc.beta).table),
      kernelRes: TABLE_RES,
      rolloff: sinc.rolloff,
      /** Input samples one output sample reads at the lowest cutoff, rounded up to groups of 7. */
      taps: 7 * Math.ceil((Math.floor(2 * reach) + 1) / 7),
    },
    hnm: {
      /** DFT size N; the first class also takes the smaller sizes. `harmonics`: the most a frame of the class can have. */
      classes: hnmSizes.map((size) => ({ size, rows: HARMONIC_POINTS / size, harmonics: Math.floor((0.45 * (size / 2 - 0.5)) / 4 - 0.5) })),
      bandBins: 16,
    },
    bank: { blocks: BANK_BLOCKS, harmonics: BANK_HARMONICS },
    retime: { marks: RETIME_MARKS, slots: RETIME_SLOTS },
  };
}

const args = process.argv.slice(2);
const opt = (name: string, def: string): string => {
  const i = args.indexOf(name);
  return i >= 0 ? args[i + 1] : def;
};
const out = opt('--out', fileURLToPath(new URL('../../.scratch/models/gpu-dsp/', import.meta.url)));
mkdirSync(out, { recursive: true });
for (const sampleRate of opt('--rates', '44100,48000').split(',').map(Number)) {
  const file = join(out, `tables_${sampleRate}.json`);
  const maxSamples = Math.round(MAX_SECONDS * sampleRate);
  const pvLayout = pvTables(sampleRate, maxSamples);
  const tables = {
    sampleRate,
    maxSamples,
    batch: BATCH,
    yin: F0_RANGE,
    shs: shsTables(sampleRate, maxSamples),
    world: worldTables(sampleRate, maxSamples),
    harvest: harvestTables(sampleRate, maxSamples),
    pv: pvLayout,
    wsola: wsolaTables(sampleRate, maxSamples, pvLayout.sizes),
    psola: psolaTables(),
    signalsmith: signalsmithTables(sampleRate, maxSamples),
    /** LPC's layout (src/lpc.ts lpcShift at its defaults) for the longest clip: the inverse filter's coefficient blocks. */
    lpc: lpcLayout(maxSamples, sampleRate),
    harmonic: harmonicTables(sampleRate, maxSamples),
  };
  writeFileSync(file, JSON.stringify(tables));
  // Every bin of every frame of the largest phase-vocoder graph may draw one.
  const pv = tables.pv;
  const draws = pv.sizes[pv.sizes.length - 1].frames * (pv.fftSize / 2 + 1);
  const phases = pghiRandomPhases(pv.fftSize, pv.hop, draws);
  writeFileSync(join(out, `pghi_random_${sampleRate}.f32`), new Uint8Array(phases.buffer));
  const r = tables.shs.resample;
  console.log(`wrote ${file}: SHS at ${tables.shs.grid.rate} Hz, resample ${r.phases} phases x ${r.taps} taps, stride ${r.stride}`);
}
