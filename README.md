# Kobushi

Voice pitch shifting with the classic (non-neural) algorithms, in dependency-free
TypeScript: TD-PSOLA, WSOLA, phase vocoder, formant-preserving phase vocoder and
LPC, plus YIN pitch tracking and WAV I/O.

The core uses no Web Audio and no Node APIs: mono `Float32Array` in, mono
`Float32Array` of the same length out. It runs in Node and in browsers.

**[Live demo](https://fuoum.github.io/Kobushi/)**: opens with a flat-sung take retuned onto its melody. Drag notes
in the pitch view to rewrite the melody, switch methods, compare the f0 curves and waveforms, or load your own recording.

## Install

Not published to npm; install from GitHub (npm builds `dist/` on install):

```sh
npm install github:FuouM/Kobushi
```

```ts
import { pitchShift } from 'kobushi';

const out = pitchShift(input, 44100, +5, { method: 'psola' }); // 'psola' | 'wsola' | 'pv' | 'pv-formant' | 'lpc'
```

`semitones` may also be a per-sample `Float32Array` (a pitch curve), for every method.

Also exported: `yin`, `decodeWav` / `encodeWav` / `toMono`, `synthVoice`,
`resampleRate`, the per-method functions (`psolaShift`, `wsolaShift`, `pvShift`,
`lpcShift`) with their option types, and the FFT / LPC building blocks.

## CLI

```sh
npx kobushi in.wav out.wav <semitones> [psola|wsola|pv|pv-formant|lpc]
```

Multichannel input is mixed to mono; output is 16-bit PCM (normalised to 0.999
if it would clip).

## Development

Node ≥ 22.6 (tests and the bench run the `.ts` sources with `--experimental-strip-types`).

```sh
npm install
npm run typecheck
npm test                  # node:test, every method × shift on synthetic voices
npm run build             # tsc → dist/ (.js, .d.ts, source maps)
npm run check             # all three
npm run bench -- --data synthetic
npm run bench:retune      # real-voice retune benchmark (all methods, fixture below)
npm run demo              # Vite dev server for demo/ (run `npm install` in demo/ first)
```

`KOBUSHI_AUDIO_DIR=<dir> npm test` writes every test input and output as WAV for listening.

```text
src/       the library (src/cli.ts is the CLI)
test/      node:test suites + shared signals and measurements; fixtures/ holds the real-voice sample
bench/     benchmark harnesses (synthetic / WAV folders, real-voice retune) and scoring
scripts/   bake-midi.ts: MIDI melody → note list JSON, aligned to a sung take
demo/      browser demo (Vite + SoulWindow), deployed to GitHub Pages
```

## Algorithms

| File | What it implements | Follows |
|---|---|---|
| `fft.ts` | Radix-2 complex FFT/IFFT (in place, precomputed twiddles, cached per size), real-FFT helpers, Hann and Kaiser windows | Cooley & Tukey 1965 |
| `yin.ts` | YIN f0 estimator: difference function (via FFT), cumulative-mean-normalised difference, absolute threshold, parabolic interpolation; frame track + voicing; median smoothing; sub-octave check | de Cheveigné & Kawahara 2002 |
| `psola.ts` | TD-PSOLA: pitch marks on dominant-polarity peaks guided by the YIN track, asymmetric Hann grains to neighbouring marks (≈ 2 periods), synthesis marks at T/ratio, unvoiced grains on a fixed 5 ms hop (cross-faded by voiced coverage) | Moulines & Charpentier 1990 |
| `wsola.ts` | WSOLA time stretch (30 ms frames, ±12 ms similarity search) + resampling → pitch shift (formants move) | Verhelst & Roelands 1993 |
| `resample.ts` | Kaiser-windowed-sinc resampler (tabulated kernel, anti-aliasing when decimating), plus linear | Smith & Gossett 1984; Kaiser 1974 |
| `phaseVocoder.ts` | STFT phase vocoder time stretch with identity phase locking, then resampling. `preserveFormants`: per-frame envelope E(f), magnitudes × E(r·f)/E(f) before resampling, × √r for equal loudness | Flanagan & Golden 1966; Dolson 1986; Laroche & Dolson 1999; Röbel & Rodet 2005 |
| `lpc.ts` | LPC source–filter shift: pre-emphasis, autocorrelation + Levinson–Durbin, PARCOR-domain coefficient interpolation, inverse filter → residual, PSOLA (or PV) on the residual, re-filter, de-emphasis. Exact reconstruction at ratio 1 | Atal & Hanauer 1971; Makhoul 1975; Moulines & Laroche 1995 |
| `synth.ts` | Voice-like test signal: Rosenberg glottal pulses (differentiated), 3 cascade formant resonators, optional vibrato and an unvoiced noise segment | Rosenberg 1971; Klatt 1980 |
| `wav.ts` | WAV read (PCM 8/16/24/32, float 32/64, EXTENSIBLE) and write (PCM16 / float32) | RIFF/WAVE spec |
| `index.ts` | Uniform `pitchShift()` API, `semitonesToRatio()`, re-exports | — |

### Which variant of each method

* **psola**: classic TD-PSOLA. Pitch marks are peak-picked near the period predicted
  from the f0 track (an epoch proxy, not a glottal-closure-instant detector such
  as DYPSA/SEDREAMS). Grain repetition/skipping follows the nearest analysis mark.
* **wsola / pv**: "time-stretch by r, then resample by 1/r". Both move the formants
  by r (the chipmunk / giant effect). This is the standard textbook construction.
  A pitch curve r(n) uses the time map τ(n) = Σ r(m): synthesis frames analyse
  the input at τ⁻¹(frame time), and the stretched signal is read back at τ(n)
  with the cutoff following the local read speed. A constant r gives τ(n) = r·n.
* **pv-formant**: the same phase vocoder, plus formant correction inside the STFT
  loop. Envelope estimator, option `pv.envelope`:
  * `'harmonic'` (default): harmonic peaks found from the YIN f0, joined by linear
    interpolation in log magnitude; unvoiced frames use plain cepstral smoothing
    (order sr/1000). In the spirit of the peak-based "discrete cepstrum"
    (Galas & Rodet 1990) without the cepstral fit.
  * `'true-envelope'`: iterative cepstral smoothing (Imai & Abe 1979; Röbel & Rodet
    2005) with order ≈ 0.5·sr/f0. On the synthetic test signal it rings between
    harmonics (several dB of overshoot), which is why it is not the default.

  The correction gain is clamped at +40 dB (`maxEnvelopeGainDb`).
* **lpc**: residual-excited LPC (LP-PSOLA style). Default residual shifter is PSOLA
  with f0 from the original signal. Its pitch marks are found on the original
  signal (stable from period to period) and moved onto the residual's excitation
  pulses by a locally median-smoothed offset. `lpc.marks: 'residual'` finds them
  on the residual instead (textbook LP-PSOLA); the residual's peaks jitter, which
  makes large shifts of real voice rough (see the retune benchmark).
  `lpc.residualShifter: 'pv'` uses the phase vocoder instead.

## Latency and cost (44.1 kHz, default parameters)

All functions are offline (whole buffer). The algorithmic latency a streaming
port would need:

| Method | Frame / look-ahead | Algorithmic latency |
|---|---|---|
| YIN (used by psola, pv-formant, lpc) | W = 25 ms + τmax (60 Hz → 16.7 ms), centred | ≈ 21 ms |
| psola | YIN look-ahead + up to 1.5 periods of grain | ≈ 35–40 ms (f0 ≥ 100 Hz) |
| wsola | N = 30 ms + Δ = 12 ms; resampler 16 zero crossings | ≈ 42 ms |
| pv | N = 2048 (46.4 ms), hop 512 | ≈ 46–58 ms |
| pv-formant | as pv (YIN look-ahead fits inside the frame) | ≈ 46–58 ms |
| lpc | 25 ms LPC frame (12.5 ms look-ahead) + psola | ≈ 50 ms |

Wall-clock cost, Node 22, single thread: mean ms per second of 44.1 kHz audio —
psola 92, wsola 40, pv 72, pv-formant 140, lpc 121 (all ≥ 7× faster than real time).

## Tests

Signals: synthetic /a/ (F1–F3 = 700, 1220, 2600 Hz), 2 s at 44.1 kHz, unvoiced
noise 0.8–1.1 s; f0 = 150 Hz steady and 220 Hz ± 3 % vibrato (5.5 Hz). Shifts
−12, −5, +4, +7, +12 st. Checks: same length, finite, peak < 1.5, YIN median f0
over the voiced regions within ±3 % of target; F1 within ±15 % of 700 Hz for
formant-preserving methods while the target f0 ≤ 250 Hz (above that the
harmonics are too sparse around 700 Hz for any envelope estimator, so F1 is
reported as a test diagnostic next to the same estimator run on a signal
synthesised at the target f0). Also: WAV round trips, LPC identity at ratio 1,
a 0 → +7 st pitch curve through every method, a constant curve matching the
constant shift, and the real-voice retune below (every method within 10 cents
median and 20 % gross pitch error of the melody).

## Real-voice retune benchmark

`test/fixtures/teto-apple/` holds the same performance twice, time-aligned:
`flat-c4.wav` (Kasane Teto singing the lyric on C4) and `sung.wav` (sung to the
melody), 7.5 s, 44.1 kHz, plus `melody.mid` and its baked, aligned note list
`melody.json` (`scripts/bake-midi.ts melody.mid melody.json --align sung.wav`).

`bench/retune.ts` pitches the flat take back onto the melody with every method at
its defaults, through the same code path, and scores the result:

* **native**: one `pitchShift` call with a per-sample semitone curve that moves
  the flat take's measured f0 onto the target. Targets: `midi` (the notes) and
  `sung` (the sung take's f0, with its glides and vibrato).
* **segments** (control): one constant shift per note, 100 ms of context on each
  side, 20 ms cross-fades at the note starts; `midi` target only.

Scores: median |cents| and gross pitch error (> 50 cents) against the target;
voicing mismatch, cepstral-envelope distance and log-spectral distance against
the sung take; ms per second of audio. Latest run:

| shifter | mode | target | cents | GPE % | V/UV vs sung % | env LSD dB | LSD dB |
|---|---|---|---|---|---|---|---|
| flat (unshifted) | - | midi | 203.8 | 95.7 | 5.3 | 4.43 | 12.14 |
| psola | native | midi | 3.4 | 4.1 | 15.4 | 5.73 | 10.21 |
| wsola | native | midi | 7.7 | 15.9 | 9.2 | 7.90 | 12.48 |
| pv | native | midi | 5.9 | 8.8 | 8.3 | 7.93 | 12.65 |
| pv-formant | native | midi | 6.2 | 11.9 | 8.0 | 6.86 | 11.64 |
| lpc | native | midi | 4.4 | 6.2 | 20.5 | 6.37 | 10.48 |
| lpc-residual-marks | native | midi | 4.6 | 10.8 | 30.2 | 6.70 | 10.69 |
| psola | native | sung | 6.5 | 7.5 | 16.2 | 5.69 | 9.72 |
| wsola | native | sung | 6.2 | 8.2 | 10.7 | 7.68 | 11.55 |
| pv | native | sung | 4.9 | 4.5 | 9.5 | 7.51 | 11.48 |
| pv-formant | native | sung | 4.9 | 5.1 | 9.3 | 6.25 | 10.27 |
| lpc | native | sung | 6.9 | 7.4 | 21.4 | 6.31 | 9.99 |
| lpc-residual-marks | native | sung | 6.6 | 10.7 | 31.0 | 6.60 | 10.13 |
| psola | segments | midi | 14.3 | 21.7 | 12.6 | 5.75 | 10.10 |
| wsola | segments | midi | 14.0 | 23.2 | 8.2 | 7.66 | 12.15 |
| pv | segments | midi | 13.8 | 22.3 | 7.7 | 7.61 | 12.31 |
| pv-formant | segments | midi | 14.2 | 22.9 | 7.6 | 6.60 | 11.28 |
| lpc | segments | midi | 15.2 | 22.1 | 17.6 | 6.26 | 10.31 |
| lpc-residual-marks | segments | midi | 13.0 | 21.4 | 31.4 | 6.67 | 10.58 |

The formant-preserving methods (psola, lpc, pv-formant) stay closest to the sung
take's envelope; wsola and pv move the formants, as expected. psola and lpc lose
voicing more often than the frame-based methods. Segment mode can't follow pitch
drift inside a note, so every method lands around 14 cents there.

```sh
npm run bench:retune -- --out <dir>   # also writes every retuned take as WAV
```

## Benchmark

`bench/run.ts` runs every shifter on every clip at every shift and scores the
output: exact length, F0 accuracy (median |cents|, gross pitch error > 50 cents,
V/UV error), cepstral-envelope distance (formant preservation), round-trip
log-spectral distance and SI-SDR, and ms per second of audio.

```sh
npm run bench -- --data synthetic
npm run bench -- --data <folder of .wav> --limit 50 --max-seconds 8 --shifts -12,-5,-2,2,5,12 --out results/run1
npm run bench -- --data <folder> --external external.json
```

`external.json` adds any command-line shifter that reads and writes WAV, with
placeholders `{in}`, `{out}`, `{st}`, `{ratio}`, `{sr}`:

```json
[{"id": "rubberband-r3", "command": ["rubberband", "-3", "-F", "-p", "{st}", "{in}", "{out}"],
  "license": "GPL-2.0+", "preservesFormants": true}]
```

`bench/sample-results-synthetic.csv` holds a run on the four synthetic voices.

## Known limitations

* Offline API only; no streaming/real-time class yet (latencies above are what a port would need).
* Mono only; stereo input is mixed down.
* PSOLA/LPC depend on YIN: octave errors or voicing mistakes become audible
  glitches; pitch marks are peak-picked, not true glottal-closure instants.
  Large downward shifts leave gaps between grains (formant ringing truncated),
  the classic PSOLA "buzzy" sound at −12 st.
* WSOLA and plain PV move formants by design. The PV smears transients
  (46 ms frames) and can sound phasey on breathy voice despite phase locking.
* All resampling-based methods lose the band above Nyquist·r when shifting down.
* pv-formant: the harmonic envelope needs a reliable f0; breathy or
  inharmonic voiced frames get a rougher envelope. The +40 dB gain clamp
  limits how much weak high harmonics can be lifted on large downward shifts.
* LPC uses order sr/1000 + 4 and pre-emphasis 0.97, a reasonable but untuned
  choice; strongly nasal or high-pitched voices are modelled less well.
* Tested on synthetic vowels and one real (synthesised-singer) voice; no listening tests yet.

## References

* J. W. Cooley, J. W. Tukey, "An algorithm for the machine calculation of complex Fourier series," *Math. Comp.* 19(90):297–301, 1965.
* A. de Cheveigné, H. Kawahara, "YIN, a fundamental frequency estimator for speech and music," *J. Acoust. Soc. Am.* 111(4):1917–1930, 2002.
* E. Moulines, F. Charpentier, "Pitch-synchronous waveform processing techniques for text-to-speech synthesis using diphones," *Speech Communication* 9(5–6):453–467, 1990.
* E. Moulines, J. Laroche, "Non-parametric techniques for pitch-scale and time-scale modification of speech," *Speech Communication* 16(2):175–205, 1995.
* W. Verhelst, M. Roelands, "An overlap-add technique based on waveform similarity (WSOLA) for high quality time-scale modification of speech," *Proc. IEEE ICASSP* 1993, vol. 2, pp. 554–557.
* J. L. Flanagan, R. M. Golden, "Phase vocoder," *Bell Syst. Tech. J.* 45(9):1493–1509, 1966.
* M. Dolson, "The phase vocoder: a tutorial," *Computer Music Journal* 10(4):14–27, 1986.
* J. Laroche, M. Dolson, "Improved phase vocoder time-scale modification of audio," *IEEE Trans. Speech Audio Process.* 7(3):323–332, 1999.
* S. Imai, Y. Abe, "Spectral envelope extraction by improved cepstral method," *Trans. IECE Japan* J62-A(4):217–223, 1979 (in Japanese).
* T. Galas, X. Rodet, "An improved cepstral method for deconvolution of source-filter systems with discrete spectra: application to musical sound signals," *Proc. ICMC* 1990.
* A. Röbel, X. Rodet, "Efficient spectral envelope estimation and its application to pitch shifting and envelope preservation," *Proc. DAFx* 2005.
* B. S. Atal, S. L. Hanauer, "Speech analysis and synthesis by linear prediction of the speech wave," *J. Acoust. Soc. Am.* 50(2B):637–655, 1971.
* J. Makhoul, "Linear prediction: a tutorial review," *Proc. IEEE* 63(4):561–580, 1975.
* J. O. Smith, P. Gossett, "A flexible sampling-rate conversion method," *Proc. IEEE ICASSP* 1984, pp. 112–115.
* J. F. Kaiser, "Nonrecursive digital filter design using the I0-sinh window function," *Proc. IEEE ISCAS* 1974, pp. 20–23.
* A. E. Rosenberg, "Effect of glottal pulse shape on the quality of natural vowels," *J. Acoust. Soc. Am.* 49(2B):583–590, 1971.
* D. H. Klatt, "Software for a cascade/parallel formant synthesizer," *J. Acoust. Soc. Am.* 67(3):971–995, 1980.

## License

MIT. The algorithms are from the published papers above; this is an independent implementation.
