/**
 * voice-source.ts — how the fundamental's level changes when a voice goes up.
 *
 * Shifters that keep the formants read the new harmonics' amplitudes from the
 * old spectral envelope at the new frequencies. That is right for the vocal
 * tract, but the first harmonic also carries the glottal source, which
 * follows the harmonic number: read by frequency alone, the fundamental of an
 * upward shift comes out too strong.
 *
 * The rule here was fitted on VocalSet (Wilkins et al. 2018): 292 arpeggios on
 * one vowel, 20 singers, 6,600 upward pairs of notes 2 to 13 semitones apart,
 * each predicting one note's harmonics from the other's, with the level of the
 * upper harmonics (4 to 12) aligned. Left-out singers: mean error of the
 * fundamental 6.6 dB by frequency, 6.7 dB by number, 5.6 dB with this mix.
 * Going down, the same fit gained nothing for the fundamental, so it is left
 * to the envelope.
 *
 *   J. Wilkins, P. Seetharaman, A. Wahl, B. Pardo, "VocalSet: A singing voice
 *     dataset," ISMIR 2018.
 */

/** Share of the fundamental's level that follows the harmonic number. */
const BY_NUMBER = 0.67;
/** Further change, dB per semitone up (the fundamental weakens against the upper harmonics). */
const DB_PER_SEMITONE = -0.6;
/** Largest shift the rule was fitted on, about; it stays constant above. */
const MAX_SEMITONES = 12;
const NEPER_PER_DB = Math.LN10 / 20;

/**
 * Log-amplitude (natural) to add to the envelope's value for the fundamental
 * at pitch ratio `ratio`. `logA1`: the analysed fundamental's log-amplitude;
 * `logEnv`: the envelope's at the new fundamental. 0 for ratio ≤ 1, and
 * continuous there.
 */
export function fundamentalTilt(logA1: number, logEnv: number, ratio: number): number {
  if (!(ratio > 1)) return 0;
  const st = Math.min(MAX_SEMITONES, 12 * Math.log2(ratio));
  return BY_NUMBER * (logA1 - logEnv) + DB_PER_SEMITONE * NEPER_PER_DB * st;
}
