/**
 * variants.ts — the tunable options of every pitch-shift method, as data:
 * what each option does, its range and default (`METHOD_OPTIONS`), named
 * variants built from them (`METHOD_PRESETS`), and validation
 * (`validateMethodOptions`). `pitchShift()` applies presets and
 * validates; the demo builds its controls from the same tables.
 *
 * Every preset only sets options; `'default'` sets none, so it gives exactly
 * the output of the method without options. Every option keeps the output
 * length equal to the input length.
 */

import type { PsolaOptions } from './psola.ts';
import type { WsolaOptions } from './wsola.ts';
import type { PhaseVocoderOptions } from './phaseVocoder.ts';
import type { LpcOptions } from './lpc.ts';
import type { SignalsmithOptions } from './signalsmith.ts';
import type { HnmOptions } from './hnm.ts';
import type { WorldOptions } from './world/shift.ts';
import type { WhispOptions } from './whisp.ts';
import type { MixOptions } from './mix.ts';
import type { DrumsOptions } from './drums.ts';
import { WINDOW_SHAPES } from './windows.ts';

/** Methods for a voice, one channel at a time. */
export type VoiceMethod = 'psola' | 'wsola' | 'pv' | 'pv-formant' | 'lpc' | 'pghi' | 'signalsmith' | 'hnm' | 'world' | 'whisp';
/** Methods for everything else, in any number of channels; `timePitch` also gives them a time ratio. */
export type MaterialMethod = 'mix' | 'drums';
export type PitchShiftMethod = VoiceMethod | MaterialMethod;

/** The option group each method reads (`PitchShiftOptions[group]`). */
export type OptionGroup = 'psola' | 'wsola' | 'pv' | 'lpc' | 'signalsmith' | 'hnm' | 'world' | 'whisp' | 'mix' | 'drums';

export const OPTION_GROUP: Record<PitchShiftMethod, OptionGroup> = {
  psola: 'psola',
  wsola: 'wsola',
  pv: 'pv',
  'pv-formant': 'pv',
  lpc: 'lpc',
  pghi: 'pv',
  signalsmith: 'signalsmith',
  hnm: 'hnm',
  world: 'world',
  whisp: 'whisp',
  mix: 'mix',
  drums: 'drums',
};

/** Methods whose formants can be moved independently of the pitch (`formantShift`). */
export const FORMANT_SHIFT_METHODS: readonly PitchShiftMethod[] = ['psola', 'pv-formant', 'lpc', 'pghi', 'signalsmith', 'hnm', 'world', 'whisp', 'mix'];

/** The per-method option objects, as accepted by `pitchShift`. */
export interface MethodOptionGroups {
  psola?: PsolaOptions;
  wsola?: WsolaOptions;
  pv?: PhaseVocoderOptions;
  lpc?: LpcOptions;
  signalsmith?: SignalsmithOptions;
  hnm?: HnmOptions;
  world?: WorldOptions;
  whisp?: WhispOptions;
  mix?: MixOptions;
  drums?: DrumsOptions;
}

interface OptionSpecBase {
  /** Option name inside the method's group (e.g. `fftSize` in `pv`). */
  key: string;
  label: string;
  description: string;
}

/** A numeric option. `default` undefined: computed from the sample rate or the f0 (see the description). */
export interface NumberOptionSpec extends OptionSpecBase {
  kind: 'number';
  min: number;
  max: number;
  /** Suggested UI step. */
  step: number;
  default?: number;
  unit?: string;
  /** Must be a power of two. */
  powerOfTwo?: boolean;
  /** Must be an integer. */
  integer?: boolean;
}

export interface ChoiceOptionSpec extends OptionSpecBase {
  kind: 'choice';
  choices: readonly string[];
  default: string;
}

export interface BooleanOptionSpec extends OptionSpecBase {
  kind: 'boolean';
  default: boolean;
}

export type OptionSpec = NumberOptionSpec | ChoiceOptionSpec | BooleanOptionSpec;

const windowSpec = (description: string): ChoiceOptionSpec => ({
  key: 'window',
  label: 'Window',
  kind: 'choice',
  choices: WINDOW_SHAPES,
  default: 'hann',
  description,
});

const formantSpec: NumberOptionSpec = {
  key: 'formantShift',
  label: 'Formant shift',
  kind: 'number',
  min: 0.5,
  max: 2,
  step: 0.01,
  default: 1,
  unit: '×',
  description: 'Moves the formants by this frequency ratio, independently of the pitch (above 1: smaller / younger vocal tract; below 1: larger). 1 keeps them.',
};

const PSOLA_OPTIONS: OptionSpec[] = [
  windowSpec('Grain window; each half is stretched to reach its neighbouring mark.'),
  {
    key: 'maxGrainPeriods',
    label: 'Max half-grain',
    kind: 'number',
    min: 0.5,
    max: 3,
    step: 0.05,
    default: 1.5,
    unit: 'periods',
    description: 'Longest half-grain in local periods. About 1 gives drier, separated pulses; more keeps the ringing at large downward shifts.',
  },
  {
    key: 'grainSelection',
    label: 'Grain selection',
    kind: 'choice',
    choices: ['nearest', 'interpolate'],
    default: 'nearest',
    description: "'nearest' repeats or skips the nearest analysis grain; 'interpolate' cross-fades the two grains around each synthesis mark.",
  },
  {
    key: 'subSample',
    label: 'Sub-sample grains',
    kind: 'boolean',
    default: true,
    description: 'Place grains between samples; off: whole samples, rougher on high notes.',
  },
  {
    key: 'regularizeMarks',
    label: 'Regularise marks',
    kind: 'boolean',
    default: true,
    description: 'Removes period-to-period jitter of the peak picks and aligns each mark with the previous period. Off gives raw peak picks (textbook PSOLA, rougher on real voice).',
  },
  {
    key: 'markSearch',
    label: 'Mark search',
    kind: 'number',
    min: 0.05,
    max: 0.5,
    step: 0.01,
    default: 0.3,
    unit: 'periods',
    description: 'Peak search and mark alignment window around each predicted epoch, ± this fraction of a period.',
  },
  {
    key: 'markPolarity',
    label: 'Mark polarity',
    kind: 'choice',
    choices: ['auto', 'positive', 'negative'],
    default: 'auto',
    description: 'Waveform polarity whose peaks become pitch marks; auto picks the stronger one in voiced parts.',
  },
  {
    key: 'unvoicedHop',
    label: 'Unvoiced hop',
    kind: 'number',
    min: 0.001,
    max: 0.02,
    step: 0.0005,
    default: 0.005,
    unit: 's',
    description: 'Grain spacing in unvoiced parts (copied in place).',
  },
  formantSpec,
];

const WSOLA_OPTIONS: OptionSpec[] = [
  {
    key: 'frameSeconds',
    label: 'Frame',
    kind: 'number',
    min: 0.01,
    max: 0.1,
    step: 0.001,
    default: 0.03,
    unit: 's',
    description: 'Frame length. Should span at least two periods of the lowest pitch.',
  },
  {
    key: 'toleranceSeconds',
    label: 'Search tolerance',
    kind: 'number',
    min: 0.001,
    max: 0.03,
    step: 0.001,
    default: 0.012,
    unit: 's',
    description: 'How far (±) each segment may move to match the previous one. Should exceed one period of the lowest pitch.',
  },
  {
    key: 'overlap',
    label: 'Overlap',
    kind: 'number',
    min: 2,
    max: 8,
    step: 1,
    default: 2,
    integer: true,
    description: 'Frames per frame length (synthesis hop = frame / overlap).',
  },
  windowSpec('Frame window. Anything but Hann at overlap 2 is normalised by the summed window.'),
  {
    key: 'similarity',
    label: 'Similarity',
    kind: 'choice',
    choices: ['ncc', 'xcorr', 'amdf'],
    default: 'ncc',
    description: "Match measure: normalised cross-correlation, plain cross-correlation, or smallest average magnitude difference.",
  },
  {
    key: 'search',
    label: 'Search',
    kind: 'choice',
    choices: ['coarse-fine', 'full'],
    default: 'coarse-fine',
    description: "'coarse-fine' tests every 4th lag then refines; 'full' tests every lag (slower).",
  },
];

const PV_COMMON: OptionSpec[] = [
  {
    key: 'fftSize',
    label: 'FFT size',
    kind: 'number',
    min: 256,
    max: 16384,
    step: 1,
    powerOfTwo: true,
    integer: true,
    unit: 'samples',
    description: 'Frame length, a power of two. Default ≈ 46 ms (2048 at 44.1 and 48 kHz). Larger: cleaner pitch, more smearing in time. Should span at least three periods of the lowest pitch.',
  },
  {
    key: 'overlap',
    label: 'Overlap',
    kind: 'number',
    min: 2,
    max: 16,
    step: 1,
    default: 4,
    integer: true,
    description: 'Frames per FFT size (synthesis hop = fftSize / overlap).',
  },
  windowSpec('Analysis and synthesis window.'),
  {
    key: 'transients',
    label: 'Transients',
    kind: 'choice',
    choices: ['none', 'reset'],
    default: 'none',
    description: "'reset' restarts the phases from the analysis at sudden onsets, keeping attacks sharp.",
  },
  {
    key: 'transientThreshold',
    label: 'Transient threshold',
    kind: 'number',
    min: 0.05,
    max: 1,
    step: 0.05,
    default: 0.35,
    description: 'Share of significant bins that must rise by 6 dB in one frame to count as an onset.',
  },
];

const PV_LOCKING: OptionSpec[] = [
  {
    key: 'phaseLocking',
    label: 'Phase locking',
    kind: 'choice',
    choices: ['identity', 'scaled', 'none'],
    default: 'identity',
    description: "Laroche & Dolson: 'identity' locks bins to their peak, 'scaled' scales the locked offsets by the stretch, 'none' is the plain per-bin vocoder.",
  },
  {
    key: 'peakNeighbours',
    label: 'Peak width',
    kind: 'number',
    min: 1,
    max: 6,
    step: 1,
    default: 2,
    integer: true,
    unit: 'bins',
    description: 'A spectral peak must exceed this many bins on each side.',
  },
  {
    key: 'peakThreshold',
    label: 'Peak floor',
    kind: 'number',
    min: 1e-8,
    max: 0.1,
    step: 1e-5,
    default: 1e-5,
    description: "Peaks below this fraction of the frame's largest magnitude are ignored.",
  },
];

const PV_FORMANT: OptionSpec[] = [
  {
    key: 'envelope',
    label: 'Envelope',
    kind: 'choice',
    choices: ['harmonic', 'true-envelope', 'cepstral'],
    default: 'harmonic',
    description: "Envelope estimator: harmonic peaks joined linearly, iterative cepstral 'true envelope', or plain cepstral smoothing.",
  },
  {
    key: 'envelopeOrder',
    label: 'Cepstral order',
    kind: 'number',
    min: 8,
    max: 400,
    step: 1,
    integer: true,
    description: "Lifter order for 'true-envelope' and 'cepstral'. Default adapts to f0 (≈ 0.5·sampleRate/f0).",
  },
  {
    key: 'envelopeIterations',
    label: 'True-envelope iterations',
    kind: 'number',
    min: 1,
    max: 40,
    step: 1,
    default: 8,
    integer: true,
    description: "Iterations of the 'true-envelope' estimator.",
  },
  {
    key: 'maxEnvelopeGainDb',
    label: 'Max envelope gain',
    kind: 'number',
    min: 0,
    max: 80,
    step: 1,
    default: 40,
    unit: 'dB',
    description: 'Clamp on the formant correction gain (limits noise boosting at large downward shifts).',
  },
  {
    key: 'loudnessCompensation',
    label: 'Loudness compensation',
    kind: 'boolean',
    default: true,
    description: 'Scale by √ratio so the output is as loud as the input.',
  },
  formantSpec,
];

const LPC_OPTIONS: OptionSpec[] = [
  {
    key: 'order',
    label: 'Order',
    kind: 'number',
    min: 4,
    max: 80,
    step: 1,
    integer: true,
    default: 16,
    description: 'Predictor order. More keeps the envelope closer but follows single harmonics of high voices.',
  },
  {
    key: 'frameSeconds',
    label: 'Frame',
    kind: 'number',
    min: 0.01,
    max: 0.06,
    step: 0.001,
    default: 0.025,
    unit: 's',
    description: 'LPC analysis window length. Should span at least two periods of the lowest pitch.',
  },
  {
    key: 'hopSeconds',
    label: 'Hop',
    kind: 'number',
    min: 0.001,
    max: 0.02,
    step: 0.001,
    default: 0.005,
    unit: 's',
    description: 'Hop between LPC frames.',
  },
  windowSpec('LPC analysis window.'),
  {
    key: 'preEmphasis',
    label: 'Pre-emphasis',
    kind: 'number',
    min: 0,
    max: 0.99,
    step: 0.01,
    default: 0.97,
    description: 'First-order pre-emphasis coefficient (0 disables).',
  },
  {
    key: 'residualShifter',
    label: 'Residual shifter',
    kind: 'choice',
    choices: ['psola', 'pv', 'pghi', 'wsola'],
    default: 'psola',
    description: 'How the (nearly white) residual is shifted.',
  },
  {
    key: 'marks',
    label: 'PSOLA marks',
    kind: 'choice',
    choices: ['signal', 'residual'],
    default: 'signal',
    description: "With the PSOLA residual shifter: marks found on the input and moved onto the residual, or found on the residual (textbook LP-PSOLA).",
  },
  {
    key: 'bandwidthExpansion',
    label: 'Bandwidth expansion',
    kind: 'number',
    min: 0.9,
    max: 1,
    step: 0.001,
    default: 1,
    description: 'γ in a_k ← γ^k·a_k: below 1 widens every formant (softer resonances).',
  },
  {
    key: 'lagWindowHz',
    label: 'Lag window',
    kind: 'number',
    min: 0,
    max: 200,
    step: 5,
    default: 0,
    unit: 'Hz',
    description: 'Gaussian lag window bandwidth on the autocorrelation (0 = off); smooths very sharp resonances.',
  },
  {
    key: 'noiseFloor',
    label: 'Noise floor',
    kind: 'number',
    min: 0,
    max: 0.01,
    step: 1e-6,
    default: 1e-6,
    description: 'White-noise correction added to r[0] (relative), for numerical conditioning.',
  },
  {
    key: 'subBlock',
    label: 'Coefficient update',
    kind: 'number',
    min: 1,
    max: 256,
    step: 1,
    default: 32,
    integer: true,
    unit: 'samples',
    description: 'How often the interpolated filter coefficients are updated.',
  },
  formantSpec,
];

const SIGNALSMITH_OPTIONS: OptionSpec[] = [
  {
    key: 'blockSeconds',
    label: 'Block',
    kind: 'number',
    min: 0.02,
    max: 0.3,
    step: 0.005,
    default: 0.12,
    unit: 's',
    description: 'Block (window) length. The library presets use 0.12 (default) and 0.1 (cheaper).',
  },
  {
    key: 'intervalSeconds',
    label: 'Interval',
    kind: 'number',
    min: 0.005,
    max: 0.1,
    step: 0.005,
    default: 0.03,
    unit: 's',
    description: 'Interval between blocks; must be shorter than the block.',
  },
  {
    key: 'tonalityLimit',
    label: 'Tonality limit',
    kind: 'number',
    min: 0,
    max: 20000,
    step: 100,
    default: 8000,
    unit: 'Hz',
    description: 'Partials above this are offset rather than scaled (keeps breath and sibilance in place); 0 scales everything.',
  },
  {
    key: 'formantCompensation',
    label: 'Formant compensation',
    kind: 'boolean',
    default: true,
    description: 'Keep the spectral envelope in place.',
  },
  {
    key: 'loudnessCompensation',
    label: 'Loudness compensation',
    kind: 'boolean',
    default: true,
    description: 'With formant compensation, scale energy so the output is as loud as the input.',
  },
  {
    key: 'formantBaseHz',
    label: 'Formant base',
    kind: 'number',
    min: 0,
    max: 1000,
    step: 5,
    default: 0,
    unit: 'Hz',
    description: 'Fixed base frequency for the formant analysis (its smoothing); 0 follows the f0 track.',
  },
  formantSpec,
];

const HNM_OPTIONS: OptionSpec[] = [
  {
    key: 'hopSeconds',
    label: 'Hop',
    kind: 'number',
    min: 0.001,
    max: 0.02,
    step: 0.001,
    default: 0.005,
    unit: 's',
    description: 'Analysis frame hop.',
  },
  {
    key: 'periods',
    label: 'Window',
    kind: 'number',
    min: 2,
    max: 8,
    step: 0.5,
    default: 4,
    unit: 'periods',
    description: 'Analysis window length in pitch periods (longer: cleaner harmonics, less time detail).',
  },
  {
    key: 'voicingRatio',
    label: 'Voicing ratio',
    kind: 'number',
    min: 0.1,
    max: 0.95,
    step: 0.05,
    default: 0.6,
    description: "Share of a harmonic band's energy near the harmonic needed to call it voiced (sets the maximum voiced frequency).",
  },
  {
    key: 'voicingMisses',
    label: 'Voicing misses',
    kind: 'number',
    min: 1,
    max: 6,
    step: 1,
    default: 2,
    integer: true,
    description: 'Unvoiced harmonics in a row that end the voiced band.',
  },
  {
    key: 'maxVoicedFrequency',
    label: 'Max voiced frequency',
    kind: 'number',
    min: 1000,
    max: 24000,
    step: 100,
    unit: 'Hz',
    description: 'Upper limit of the harmonic part (above it everything is noise). Default 0.45·sampleRate.',
  },
  {
    key: 'harmonicGain',
    label: 'Harmonic gain',
    kind: 'number',
    min: 0,
    max: 2,
    step: 0.05,
    default: 1,
    description: 'Level of the shifted harmonic part.',
  },
  {
    key: 'noiseGain',
    label: 'Noise gain',
    kind: 'number',
    min: 0,
    max: 2,
    step: 0.05,
    default: 1,
    description: 'Level of the noise part (breath, consonants); 0 gives a purely harmonic voice.',
  },
  {
    key: 'phase',
    label: 'Harmonic phases',
    kind: 'choice',
    choices: ['measured', 'zero'],
    default: 'measured',
    description: "'measured' keeps the pulse shape; 'zero' puts all harmonics in phase (sharper, buzzier).",
  },
  {
    key: 'residual',
    label: 'Noise timing',
    kind: 'choice',
    choices: ['pitch-sync', 'keep'],
    default: 'pitch-sync',
    description: "'pitch-sync': the noise part follows the new periods in voiced stretches; 'keep': added back unchanged (its pulse bursts stay at the old pitch and crackle).",
  },
  {
    key: 'loudnessCompensation',
    label: 'Loudness compensation',
    kind: 'boolean',
    default: true,
    description: 'Scale harmonic amplitudes by √ratio so the output is as loud as the input.',
  },
  {
    key: 'sourceTilt',
    label: 'Voice-like fundamental',
    kind: 'boolean',
    default: true,
    description: "Weaken the fundamental on upward shifts as singers' voices do; off: take it from the spectral envelope alone.",
  },
  formantSpec,
];

const WHISP_OPTIONS: OptionSpec[] = [
  {
    key: 'hopSeconds',
    label: 'Hop',
    kind: 'number',
    min: 0.001,
    max: 0.02,
    step: 0.001,
    default: 0.005,
    unit: 's',
    description: 'Analysis frame hop.',
  },
  {
    key: 'periods',
    label: 'Window',
    kind: 'number',
    min: 4,
    max: 8,
    step: 4,
    default: 8,
    unit: 'periods',
    integer: true,
    description: 'Analysis window in pitch periods on the warped time axis, 4 or 8 (8: cleaner harmonics; 4: more time detail).',
  },
  {
    key: 'detailPeriods',
    label: 'Detail window',
    kind: 'number',
    min: 2,
    max: 8,
    step: 1,
    powerOfTwo: true,
    default: 8,
    unit: 'periods',
    integer: true,
    description: "Window, in pitch periods, for the harmonics' amplitudes and phases only: 2, 4 or 8, never longer than the analysis window. Shorter follows fast changes of level and timbre.",
  },
  {
    key: 'phase',
    label: 'Harmonic phases',
    kind: 'choice',
    choices: ['source', 'source-filter', 'nearest'],
    default: 'source',
    description: "'source': harmonic k keeps the phase of analysed harmonic k; 'source-filter': also moves the vocal tract's phase to the new frequencies (slower); 'nearest': phase of the nearest harmonic in frequency, as hnm.",
  },
  {
    key: 'warp',
    label: 'Chirp warping',
    kind: 'boolean',
    default: true,
    description: 'Analyse on a time axis that follows the pitch glide, so harmonics stay sharp under vibrato.',
  },
  {
    key: 'refineF0',
    label: 'Refine f0',
    kind: 'boolean',
    default: true,
    description: "Correct the f0 track per frame from the harmonics' positions.",
  },
  {
    key: 'residual',
    label: 'Residual',
    kind: 'choice',
    choices: ['keep', 'pitch-sync', 'remodulate'],
    default: 'keep',
    description: "'keep': breath and noise added back unchanged; 'pitch-sync': re-timed with the new periods, as hnm; 'remodulate': left in place, but pulsing at the new pitch.",
  },
  {
    key: 'maxHarmonicHz',
    label: 'Max harmonic frequency',
    kind: 'number',
    min: 1000,
    max: 24000,
    step: 100,
    unit: 'Hz',
    description: 'Harmonics are modelled up to this frequency. Default 0.45·sampleRate.',
  },
  {
    key: 'loudnessCompensation',
    label: 'Loudness compensation',
    kind: 'boolean',
    default: true,
    description: 'Scale harmonic amplitudes by √ratio so the output is as loud as the input.',
  },
  {
    key: 'sourceTilt',
    label: 'Voice-like fundamental',
    kind: 'boolean',
    default: true,
    description: "Weaken the fundamental on upward shifts as singers' voices do; off: take it from the spectral envelope alone.",
  },
  formantSpec,
];

const WORLD_OPTIONS: OptionSpec[] = [
  {
    key: 'framePeriod',
    label: 'Frame period',
    kind: 'number',
    min: 1,
    max: 20,
    step: 0.5,
    default: 5,
    unit: 'ms',
    description: 'Analysis frame period.',
  },
  {
    key: 'q1',
    label: 'CheapTrick q1',
    kind: 'number',
    min: -0.5,
    max: 0,
    step: 0.01,
    default: -0.15,
    description: 'Spectral recovery parameter of CheapTrick (0 = plain smoothing, sharper formants below 0).',
  },
  {
    key: 'd4cThreshold',
    label: 'D4C threshold',
    kind: 'number',
    min: 0,
    max: 1,
    step: 0.01,
    default: 0.85,
    description: 'D4C voicing threshold: frames scoring below it are treated as unvoiced (fully aperiodic).',
  },
  {
    key: 'aperiodicityScale',
    label: 'Aperiodicity',
    kind: 'number',
    min: 0,
    max: 3,
    step: 0.05,
    default: 1,
    unit: '×',
    description: 'Multiplies the aperiodicity: above 1 breathier, below 1 cleaner and buzzier.',
  },
  formantSpec,
];

const onsetSpec: NumberOptionSpec = {
  key: 'onsetThreshold',
  label: 'Attack threshold',
  kind: 'number',
  min: 1,
  max: 20,
  step: 0.5,
  default: 3,
  unit: 'dB',
  description: 'Mean rise over the spectrum that counts as an attack. Lower finds softer attacks.',
};

const MIX_OPTIONS: OptionSpec[] = [
  {
    key: 'frameSeconds',
    label: 'Frame',
    kind: 'number',
    min: 0.02,
    max: 0.4,
    step: 0.005,
    default: 0.085,
    unit: 's',
    description: 'Frame of the phase vocoder, rounded to a power of two in samples. Longer tells apart low notes and close partials; shorter follows fast changes.',
  },
  {
    key: 'attacks',
    label: 'Keep attacks',
    kind: 'boolean',
    default: true,
    description: 'Attacks are moved, not stretched, and stay sharp.',
  },
  onsetSpec,
  {
    key: 'separation',
    label: 'Split percussion',
    kind: 'boolean',
    default: true,
    description: 'Stretch the percussive part on its own, as waveform. Off: one phase vocoder for everything.',
  },
  {
    key: 'formants',
    label: 'Keep formants',
    kind: 'boolean',
    default: false,
    description: "Keep the spectral envelope, an instrument's body, in place instead of moving it with the pitch.",
  },
  formantSpec,
];

const DRUMS_OPTIONS: OptionSpec[] = [
  {
    key: 'attackSeconds',
    label: 'Attack',
    kind: 'number',
    min: 0.005,
    max: 0.2,
    step: 0.005,
    default: 0.04,
    unit: 's',
    description: 'How much of each hit is copied unstretched; less where hits follow closely.',
  },
  {
    key: 'frameSeconds',
    label: 'Piece',
    kind: 'number',
    min: 0.01,
    max: 0.1,
    step: 0.002,
    default: 0.024,
    unit: 's',
    description: 'Length of the pieces of waveform between attacks. Longer is smoother on ringing drums.',
  },
  {
    key: 'toleranceSeconds',
    label: 'Search tolerance',
    kind: 'number',
    min: 0.002,
    max: 0.03,
    step: 0.001,
    default: 0.012,
    unit: 's',
    description: 'How far (±) a piece may move to match the one before.',
  },
  onsetSpec,
];

export const METHOD_OPTIONS: Record<PitchShiftMethod, readonly OptionSpec[]> = {
  psola: PSOLA_OPTIONS,
  wsola: WSOLA_OPTIONS,
  pv: [...PV_COMMON, ...PV_LOCKING],
  'pv-formant': [...PV_COMMON, ...PV_LOCKING, ...PV_FORMANT],
  lpc: LPC_OPTIONS,
  pghi: [
    ...PV_COMMON,
    ...PV_FORMANT,
    {
      key: 'pghiTolerance',
      label: 'PGHI tolerance',
      kind: 'number',
      min: 1e-10,
      max: 0.1,
      step: 1e-6,
      default: 1e-6,
      description: 'Bins below this fraction of the frame maximum get a random phase.',
    },
  ],
  signalsmith: SIGNALSMITH_OPTIONS,
  hnm: HNM_OPTIONS,
  world: WORLD_OPTIONS,
  whisp: WHISP_OPTIONS,
  mix: MIX_OPTIONS,
  drums: DRUMS_OPTIONS,
};

export interface Preset {
  name: string;
  label: string;
  description: string;
  /** Options merged under the caller's own (the caller's win). */
  options: MethodOptionGroups;
}

const DEFAULT_PRESET: Preset = { name: 'default', label: 'Default', description: 'The method as benchmarked: no options set.', options: {} };

const PV_HIRES = (group: 'pv'): MethodOptionGroups => ({ [group]: { fftSize: 4096, overlap: 8 } });

export const METHOD_PRESETS: Record<PitchShiftMethod, readonly Preset[]> = {
  psola: [
    DEFAULT_PRESET,
    {
      name: 'smooth',
      label: 'Interpolated grains',
      description: 'Each synthesis grain cross-fades the two analysis grains around it: smoother timbre changes.',
      options: { psola: { grainSelection: 'interpolate' } },
    },
    {
      name: 'textbook',
      label: 'Textbook TD-PSOLA',
      description: 'Raw peak-picked marks on whole samples, no regularisation (Moulines & Charpentier as published).',
      options: { psola: { regularizeMarks: false, subSample: false } },
    },
    {
      name: 'dry',
      label: 'Short grains',
      description: 'Half-grains capped at one period: drier, more separated pulses.',
      options: { psola: { maxGrainPeriods: 1 } },
    },
  ],
  wsola: [
    DEFAULT_PRESET,
    {
      name: 'precise',
      label: 'Full search, overlap 4',
      description: 'Every lag tested and four frames per frame length: fewer phasing artefacts, slower.',
      options: { wsola: { search: 'full', overlap: 4 } },
    },
    {
      name: 'low-voice',
      label: 'Low voices',
      description: '40 ms frames and ±20 ms search, for voices down to about 50 Hz.',
      options: { wsola: { frameSeconds: 0.04, toleranceSeconds: 0.02 } },
    },
    {
      name: 'amdf',
      label: 'AMDF matching',
      description: 'Average magnitude difference instead of correlation (the classic cheap matcher).',
      options: { wsola: { similarity: 'amdf' } },
    },
  ],
  pv: [
    DEFAULT_PRESET,
    { name: 'hi-res', label: '4096 / overlap 8', description: 'Longer frames, finer hop: cleaner sustained notes, more time smearing.', options: PV_HIRES('pv') },
    { name: 'short', label: '1024 / overlap 4', description: 'Shorter frames: sharper in time, coarser in frequency.', options: { pv: { fftSize: 1024 } } },
    { name: 'transients', label: 'Phase reset at onsets', description: 'Restarts the phases at onsets so attacks stay sharp.', options: { pv: { transients: 'reset' } } },
    { name: 'scaled', label: 'Scaled phase locking', description: "Laroche & Dolson's scaled phase locking.", options: { pv: { phaseLocking: 'scaled' } } },
    { name: 'unlocked', label: 'No phase locking', description: 'The plain per-bin phase vocoder (Flanagan & Golden, Dolson).', options: { pv: { phaseLocking: 'none' } } },
  ],
  'pv-formant': [
    DEFAULT_PRESET,
    { name: 'true-envelope', label: 'True envelope', description: 'Iterative cepstral envelope (Röbel & Rodet 2005).', options: { pv: { envelope: 'true-envelope' } } },
    { name: 'cepstral', label: 'Cepstral envelope', description: 'Plain cepstral smoothing (follows the mean, not the peaks).', options: { pv: { envelope: 'cepstral' } } },
    { name: 'hi-res', label: '4096 / overlap 8', description: 'Longer frames, finer hop.', options: PV_HIRES('pv') },
    { name: 'transients', label: 'Phase reset at onsets', description: 'Restarts the phases at onsets so attacks stay sharp.', options: { pv: { transients: 'reset' } } },
    { name: 'scaled', label: 'Scaled phase locking', description: "Laroche & Dolson's scaled phase locking.", options: { pv: { phaseLocking: 'scaled' } } },
  ],
  pghi: [
    DEFAULT_PRESET,
    { name: 'hi-res', label: '4096 / overlap 8', description: 'Longer frames, finer hop (PGHI improves with redundancy).', options: PV_HIRES('pv') },
    { name: 'true-envelope', label: 'True envelope', description: 'Iterative cepstral envelope (Röbel & Rodet 2005).', options: { pv: { envelope: 'true-envelope' } } },
    { name: 'transients', label: 'Phase reset at onsets', description: 'Restarts the integration at onsets.', options: { pv: { transients: 'reset' } } },
  ],
  lpc: [
    DEFAULT_PRESET,
    { name: 'lp-psola', label: 'Textbook LP-PSOLA', description: 'Pitch marks found on the residual itself.', options: { lpc: { marks: 'residual' } } },
    { name: 'pv-residual', label: 'Phase-vocoder residual', description: 'The residual is shifted by the phase vocoder.', options: { lpc: { residualShifter: 'pv' } } },
    { name: 'pghi-residual', label: 'PGHI residual', description: 'The residual is shifted by the PGHI phase vocoder.', options: { lpc: { residualShifter: 'pghi' } } },
    { name: 'wsola-residual', label: 'WSOLA residual', description: 'The residual is shifted by WSOLA + resampling.', options: { lpc: { residualShifter: 'wsola' } } },
    { name: 'soft', label: 'Soft formants', description: 'Bandwidth expansion 0.985 and a 60 Hz lag window: wider, less ringing resonances.', options: { lpc: { bandwidthExpansion: 0.985, lagWindowHz: 60 } } },
  ],
  signalsmith: [
    DEFAULT_PRESET,
    { name: 'cheaper', label: 'Cheaper', description: "The library's presetCheaper: 100 ms blocks every 40 ms.", options: { signalsmith: { blockSeconds: 0.1, intervalSeconds: 0.04 } } },
    { name: 'no-formants', label: 'No formant compensation', description: 'Formants move with the pitch.', options: { signalsmith: { formantCompensation: false } } },
    { name: 'all-tonal', label: 'Scale everything', description: 'Tonality limit off: every partial is scaled, breath included.', options: { signalsmith: { tonalityLimit: 0 } } },
  ],
  hnm: [
    DEFAULT_PRESET,
    { name: 'harmonic-only', label: 'Harmonics only', description: 'Noise part removed: a clean, synthetic-sounding voice.', options: { hnm: { noiseGain: 0 } } },
    { name: 'breathy', label: 'Breathy', description: 'Noise part raised by 50 %.', options: { hnm: { noiseGain: 1.5 } } },
    { name: 'zero-phase', label: 'Zero phase', description: 'All harmonics in phase: sharper, buzzier pulses.', options: { hnm: { phase: 'zero' } } },
    { name: 'long-window', label: '6-period window', description: 'Longer analysis window: cleaner harmonics, less time detail.', options: { hnm: { periods: 6 } } },
  ],
  world: [
    DEFAULT_PRESET,
    { name: 'breathy', label: 'Breathy', description: 'Aperiodicity × 1.5.', options: { world: { aperiodicityScale: 1.5 } } },
    { name: 'clean', label: 'Clean', description: 'Aperiodicity × 0.5: buzzier, less breath.', options: { world: { aperiodicityScale: 0.5 } } },
    { name: 'smooth-envelope', label: 'Smooth envelope', description: 'CheapTrick q1 = 0 (no spectral recovery).', options: { world: { q1: 0 } } },
  ],
  whisp: [
    DEFAULT_PRESET,
    { name: 'pitch-sync-residual', label: 'Moving breath', description: 'Breath and noise re-timed with the new periods.', options: { whisp: { residual: 'pitch-sync' } } },
    { name: 'pulsing-breath', label: 'Pulsing breath', description: 'Breath stays in place but pulses at the new pitch.', options: { whisp: { residual: 'remodulate' } } },
    { name: 'short-window', label: '4-period window', description: 'Shorter analysis window: more time detail, less clean harmonics.', options: { whisp: { periods: 4 } } },
    { name: 'short-detail', label: '4-period detail', description: 'Amplitudes and phases from a 4-period window, voicing from 8: faster level and timbre changes.', options: { whisp: { detailPeriods: 4 } } },
    { name: 'hnm-phase', label: 'Nearest-harmonic phase', description: "hnm's phase rule, for comparison.", options: { whisp: { phase: 'nearest' } } },
  ],
  mix: [
    DEFAULT_PRESET,
    { name: 'plucked', label: 'Piano, guitar, bass', description: 'Struck and plucked strings: 170 ms frames keep low notes and chords apart, attacks stay sharp.', options: { mix: { frameSeconds: 0.17 } } },
    { name: 'sustained', label: 'Strings, pads, organ', description: 'Held sounds without attacks: 170 ms frames and one phase vocoder for everything, so bow and breath noise stay with the tone.', options: { mix: { frameSeconds: 0.17, attacks: false, separation: false } } },
    { name: 'lead', label: 'Winds, brass, solo strings', description: 'A single melody line: 45 ms frames follow vibrato and slides, and the body of the instrument stays in place.', options: { mix: { frameSeconds: 0.045, separation: false, formants: true } } },
  ],
  drums: [DEFAULT_PRESET],
};

/** What a sound is made of, and the method and preset for it. */
export interface Material {
  id: string;
  label: string;
  method: MaterialMethod;
  preset: string;
}

/** Suggestions for material other than a voice, most general first. */
export const MATERIALS: readonly Material[] = [
  { id: 'mix', label: 'Full mix or anything', method: 'mix', preset: 'default' },
  { id: 'drums', label: 'Drums and percussion', method: 'drums', preset: 'default' },
  { id: 'piano', label: 'Piano and keys', method: 'mix', preset: 'plucked' },
  { id: 'guitar', label: 'Guitar and plucked strings', method: 'mix', preset: 'plucked' },
  { id: 'bass', label: 'Bass', method: 'mix', preset: 'plucked' },
  { id: 'sustained', label: 'String section, pads, organ', method: 'mix', preset: 'sustained' },
  { id: 'lead', label: 'Winds, brass and solo strings', method: 'mix', preset: 'lead' },
];

/** Find a preset by name; throws for an unknown name. */
export function getPreset(method: PitchShiftMethod, name: string): Preset {
  const p = METHOD_PRESETS[method].find((q) => q.name === name);
  if (!p) {
    const names = METHOD_PRESETS[method].map((q) => q.name).join(', ');
    throw new RangeError(`${method}: unknown preset '${name}' (have: ${names})`);
  }
  return p;
}

/** The method's option group with the preset's options under the caller's (one level deep). */
export function mergePreset<T extends MethodOptionGroups>(method: PitchShiftMethod, preset: string | undefined, opts: T): T {
  if (!preset || preset === 'default') return opts;
  const group = OPTION_GROUP[method];
  const p = getPreset(method, preset).options[group];
  if (!p) return opts;
  return { ...opts, [group]: { ...p, ...(opts[group] as object | undefined) } };
}

function isPowerOfTwo(n: number): boolean {
  return Number.isInteger(n) && n > 0 && (n & (n - 1)) === 0;
}

/**
 * Check the method's option group against `METHOD_OPTIONS`: numbers finite,
 * in range (and integer / power of two where required), choices known,
 * booleans boolean, plus a few cross-checks. Throws a RangeError naming the
 * option. Options not in the table (f0 tracks, resampler, nested groups) are
 * left alone.
 */
export function validateMethodOptions(method: PitchShiftMethod, opts: MethodOptionGroups): void {
  const group = OPTION_GROUP[method];
  const g = opts[group] as Record<string, unknown> | undefined;
  if (!g) return;
  for (const spec of METHOD_OPTIONS[method]) {
    const v = g[spec.key];
    if (v === undefined) continue;
    const name = `${group}.${spec.key}`;
    if (spec.kind === 'number') {
      if (typeof v !== 'number' || !Number.isFinite(v)) throw new RangeError(`${name} must be a finite number`);
      if (v < spec.min || v > spec.max) throw new RangeError(`${name} = ${v} is outside [${spec.min}, ${spec.max}]`);
      if (spec.integer && !Number.isInteger(v)) throw new RangeError(`${name} must be an integer`);
      if (spec.powerOfTwo && !isPowerOfTwo(v)) throw new RangeError(`${name} must be a power of two`);
    } else if (spec.kind === 'choice') {
      if (typeof v !== 'string' || !spec.choices.includes(v)) {
        throw new RangeError(`${name} must be one of ${spec.choices.join(', ')}`);
      }
    } else if (typeof v !== 'boolean') {
      throw new RangeError(`${name} must be true or false`);
    }
  }
  if (group === 'signalsmith') {
    const s = opts.signalsmith!;
    if ((s.intervalSeconds ?? 0.03) >= (s.blockSeconds ?? 0.12)) throw new RangeError('signalsmith.intervalSeconds must be shorter than blockSeconds');
  }
  if (group === 'whisp') {
    const p = opts.whisp!.periods;
    if (p !== undefined && p !== 4 && p !== 8) throw new RangeError('whisp.periods must be 4 or 8');
  }
  if (group === 'wsola') {
    const w = opts.wsola!;
    if ((w.overlap ?? 2) < 2) throw new RangeError('wsola.overlap must be at least 2');
  }
}
