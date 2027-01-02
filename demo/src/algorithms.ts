/**
 * Notes shown for each pitch shifter and f0 tracker in the demo. Figures come
 * from the repo's benchmarks (README): `npm run bench:retune` (Teto flat take
 * retuned onto the MIDI notes, native curve mode) and `bench/f0.ts` on
 * Vocadito (40 solo vocal tracks, 60–800 Hz search range for every tracker).
 */

import type { F0Method, PitchShiftMethod } from '../../src/index.ts';

export interface AlgorithmInfo {
  label: string;
  /** Short tag shown in the list. */
  tag: string;
  summary: string;
  pros: string;
  cons: string;
  stats: [string, string][];
  source: string;
}

export const METHOD_INFO: Record<PitchShiftMethod, AlgorithmInfo> = {
  psola: {
    label: 'TD-PSOLA',
    tag: 'keeps formants',
    summary: 'Cuts the voice into two-period grains at pitch marks and overlap-adds them at the new period.',
    pros: 'Most accurate pitch on the MIDI target; cheap; natural timbre on clean voice.',
    cons: 'Depends on the pitch marks; noisy or breathy voices turn rough; voicing errors at note edges.',
    stats: [
      ['Retune error', '1.3 cents, 4.1 % gross'],
      ['Speed', '≈ 150 ms per s'],
    ],
    source: 'Moulines & Charpentier 1990',
  },
  wsola: {
    label: 'WSOLA + resample',
    tag: 'formants move',
    summary: 'Time-stretches with waveform-similarity overlap-add, then resamples back to the original length.',
    pros: 'Fastest; robust to noise and polyphony.',
    cons: 'Formants move with the pitch (chipmunk / giant voice); least accurate on the MIDI target.',
    stats: [
      ['Retune error', '5.1 cents, 7.7 % gross'],
      ['Speed', '≈ 120 ms per s'],
    ],
    source: 'Verhelst & Roelands 1993',
  },
  pv: {
    label: 'Phase vocoder + resample',
    tag: 'formants move',
    summary: 'STFT time stretch with identity phase locking, then resampling.',
    pros: 'Smooth on sustained notes; handles any signal.',
    cons: 'Formants move; some phasiness and transient smearing.',
    stats: [
      ['Retune error', '1.6 cents, 4.1 % gross'],
      ['Speed', '≈ 140 ms per s'],
    ],
    source: 'Flanagan & Golden 1966; Laroche & Dolson 1999',
  },
  'pv-formant': {
    label: 'Phase vocoder + envelope',
    tag: 'keeps formants',
    summary: 'The phase vocoder, with each frame re-weighted by its own spectral envelope so formants stay put.',
    pros: 'Keeps formants; handles noisy parts better than PSOLA.',
    cons: 'Phasiness of the phase vocoder; envelope errors on high voices.',
    stats: [
      ['Retune error', '2.0 cents, 4.3 % gross'],
      ['Speed', '≈ 190 ms per s'],
    ],
    source: 'Laroche & Dolson 1999; Röbel & Rodet 2005',
  },
  lpc: {
    label: 'LPC source–filter',
    tag: 'keeps formants',
    summary: 'Removes the vocal-tract filter by linear prediction, shifts the residual with PSOLA, re-applies the filter.',
    pros: 'Formant envelope kept exactly; clean on vowels.',
    cons: 'More voicing errors than psola; buzzy on consonants.',
    stats: [
      ['Retune error', '1.6 cents, 4.4 % gross'],
      ['Speed', '≈ 175 ms per s'],
    ],
    source: 'Makhoul 1975; Moulines & Laroche 1995',
  },
  pghi: {
    label: 'Phase vocoder, PGHI phases',
    tag: 'keeps formants',
    summary: 'As the envelope phase vocoder, but phases come from Phase Gradient Heap Integration over time and frequency.',
    pros: 'Less phasiness than phase locking; closest envelope to the sung take among the vocoders.',
    cons: 'Pitch slightly less accurate than PSOLA on steps.',
    stats: [
      ['Retune error', '2.0 cents, 4.4 % gross'],
      ['Speed', '≈ 200 ms per s'],
    ],
    source: 'Průša & Holighaus 2017',
  },
  signalsmith: {
    label: 'Signalsmith Stretch',
    tag: 'keeps formants',
    summary: 'Port of the MIT Signalsmith Stretch library: peak-mapped spectrum with phases predicted from neighbouring bins.',
    pros: 'Most accurate on the sung (glide and vibrato) target; good on mixed material.',
    cons: '120 ms blocks smear fast pitch changes; formant correction is coarser.',
    stats: [
      ['Retune error', '4.7 cents, 5.5 % gross'],
      ['Speed', '≈ 220 ms per s'],
    ],
    source: 'Signalsmith Audio (MIT)',
  },
  hnm: {
    label: 'Harmonic + noise model',
    tag: 'keeps formants',
    summary: 'Measures each harmonic below a maximum voiced frequency, resynthesises them at the new pitch, adds the noise residual back in step with the new periods.',
    pros: 'Few gross pitch errors on the MIDI target; consonants untouched.',
    cons: 'Relies on the f0 track; slower.',
    stats: [
      ['Retune error', '2.8 cents, 4.0 % gross'],
      ['Speed', '≈ 270 ms per s'],
    ],
    source: 'Stylianou 2001; McAulay & Quatieri 1986',
  },
  whisp: {
    label: 'WHiSP (new)',
    tag: 'keeps formants',
    summary: 'Measures the harmonics on a time axis warped to follow the pitch glide, then rebuilds them at the new pitch with each harmonic keeping its own phase; the breath and noise are added back.',
    pros: 'Fewest gross pitch errors on both retune targets; closest to the right answer on synthetic tests.',
    cons: 'Relies on the f0 track; slower.',
    stats: [
      ['Retune error', '2.1 cents, 3.4 % gross'],
      ['Speed', 'about the same as hnm'],
    ],
    source: 'New here; builds on Weruaga & Képesi 2007, Saratxaga et al. 2009, Stylianou 2001',
  },
  world: {
    label: 'WORLD vocoder',
    tag: 'keeps formants',
    summary: 'Port of WORLD (BSD-3): Harvest f0, CheapTrick envelope, D4C aperiodicity, resynthesis at the new f0.',
    pros: 'Full source–filter model; aperiodicity kept; Harvest tracks low and breathy voices.',
    cons: 'Slowest by far; vocoder colour on some voices.',
    stats: [
      ['Retune error', '2.5 cents, 7.0 % gross'],
      ['Speed', '≈ 1.1 s per s'],
    ],
    source: 'Morise, Yokomori & Ozawa 2016',
  },
  mix: {
    label: 'Mix',
    tag: 'mixes and instruments',
    summary: 'Splits off the percussion and moves it as waveform; the rest goes through a phase vocoder with long frames. Attacks are not stretched. Presets for plucked, held and solo instruments.',
    pros: 'Chords and full mixes; sharp attacks; keeps the stereo image (in the library: the demo is mono).',
    cons: 'Not made for a solo voice: formants move unless “Keep formants” is on.',
    stats: [],
    source: 'Driedger, Müller & Ewert 2014; Laroche & Dolson 1999; Röbel 2003',
  },
  drums: {
    label: 'Drums',
    tag: 'percussion',
    summary: 'Copies every attack sample for sample and fits the sound between attacks with waveform-similarity overlap-add, then resamples.',
    pros: 'Attacks as sharp as in the input; no pre-echo; fast.',
    cons: 'Rough on chords and held notes.',
    stats: [],
    source: 'Verhelst & Roelands 1993; Fink, Holters & Zölzer 2016',
  },
};

export const F0_INFO: Record<F0Method | 'default', AlgorithmInfo> = {
  default: {
    label: "Method's default",
    tag: 'SHS; Harvest for WORLD',
    summary:
      'Each shifter uses the library default, subharmonic summation, except WORLD which uses Harvest. The pitch lines, the notes and the melody retune curve use SHS too.',
    pros: 'Nearly SwiftF0’s accuracy on singing at YIN’s speed.',
    cons: 'Coarser than autocorrelation within a note.',
    stats: [],
    source: '—',
  },
  yin: {
    label: 'YIN',
    tag: 'fast',
    summary: 'Cumulative-mean-normalised difference function with a threshold, plus median smoothing.',
    pros: 'Fast and simple.',
    cons: 'Least accurate on real singing.',
    stats: [
      ['Vocadito RPA', '94.7 %'],
      ['Median error', '5.8 cents'],
      ['Voicing error', '7.4 %'],
      ['Speed', '≈ 50 ms per s'],
    ],
    source: 'de Cheveigné & Kawahara 2002',
  },
  swiftf0: {
    label: 'SwiftF0',
    tag: 'neural, most accurate',
    summary: 'Small convolutional network on a 16 kHz spectrogram, run by the built-in ONNX interpreter.',
    pros: 'Highest raw pitch accuracy and lowest voicing error.',
    cons: 'About ten times slower than YIN; adds the 135 kB model to the bundle.',
    stats: [
      ['Vocadito RPA', '98.1 %'],
      ['Median error', '3.9 cents'],
      ['Voicing error', '5.2 %'],
      ['Speed', '≈ 525 ms per s'],
    ],
    source: 'Nieradzik 2025 (MIT)',
  },
  ac: {
    label: 'Autocorrelation (Praat-style)',
    tag: 'precise',
    summary: 'Window-corrected autocorrelation candidates joined by a Viterbi path, as in Praat.',
    pros: 'Smallest median error; fast.',
    cons: 'Some octave errors; formant-resonant noise can look voiced above the default 600 Hz ceiling.',
    stats: [
      ['Vocadito RPA', '96.7 %'],
      ['Median error', '1.9 cents'],
      ['Voicing error', '8.7 %'],
      ['Speed', '≈ 70 ms per s'],
    ],
    source: 'Boersma 1993',
  },
  shs: {
    label: 'Subharmonic summation',
    tag: 'fastest',
    summary: 'Sums compressed subharmonics of a log-frequency spectrum; candidates are checked for periodicity and joined by a Viterbi path.',
    pros: 'Nearly as accurate as SwiftF0 at a fraction of the cost.',
    cons: 'Coarser than autocorrelation within a note.',
    stats: [
      ['Vocadito RPA', '97.8 %'],
      ['Median error', '3.1 cents'],
      ['Voicing error', '5.8 %'],
      ['Speed', '≈ 20 ms per s'],
    ],
    source: 'Hermes 1988',
  },
  contrast: {
    label: 'Warped harmonic contrast',
    tag: 'new here',
    summary:
      'Takes the candidates of subharmonic summation and compares the energy on their harmonics with the energy between them, along the pitch glide; joined by a Viterbi path.',
    pros: 'Fewer voicing errors than subharmonic summation, on singing and speech.',
    cons: 'About four times slower than subharmonic summation.',
    stats: [
      ['Vocadito RPA (24 tracks)', '97.8 %'],
      ['Median error', '3.1 cents'],
      ['Voicing error', '5.3 %'],
      ['Speed', '≈ 4 × SHS'],
    ],
    source: 'Made for Kobushi',
  },
  harvest: {
    label: 'Harvest',
    tag: 'WORLD',
    summary: 'WORLD’s tracker: band-wise zero-crossing f0 candidates refined by instantaneous frequency.',
    pros: 'Accurate and smooth pitch; never drops weak voiced frames.',
    cons: 'Marks a lot of breath as voiced (highest voicing error); slow.',
    stats: [
      ['Vocadito RPA', '97.5 %'],
      ['Median error', '2.4 cents'],
      ['Voicing error', '18.2 %'],
      ['Speed', '≈ 860 ms per s'],
    ],
    source: 'Morise 2017',
  },
};
