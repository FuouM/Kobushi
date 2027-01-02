# Kobushi

Voice pitch shifting with the classic (non-neural) algorithms, in dependency-free
TypeScript (and neural ones, if you [bring the model](#nsf-hifigan-a-neural-singing-vocoder)): TD-PSOLA, WSOLA, phase vocoder (identity-locked or PGHI phases, with
or without formant correction), LPC, harmonic + noise model, ports of the
Signalsmith Stretch and WORLD vocoders, and WHiSP, a harmonic method designed
for this library (see [WHiSP](#whisp-a-new-method)). For everything that is not a
voice, two methods change pitch and time in stereo: `mix` for full mixes and
instruments, `drums` for percussion (see [Mixes, drums and instruments](#mixes-drums-and-instruments)). Six f0 trackers: YIN, SwiftF0 (neural,
run by a built-in ONNX interpreter), Praat-style autocorrelation, subharmonic
summation and Harvest. Plus WAV I/O.

The core uses no Web Audio and no Node APIs: mono `Float32Array` in, mono
`Float32Array` of the same length out (`timePitch`: any number of channels, any length). It runs in Node and in browsers.

**[Live demo](https://fuoum.github.io/Kobushi/)**: opens with a flat-sung take retuned onto its melody. Drag notes
in the pitch view to rewrite the melody, switch methods, compare the f0 curves and waveforms, or load your own recording.

## Install

Not published to npm; install from GitHub (npm builds `dist/` on install):

```sh
npm install github:FuouM/Kobushi
```

```ts
import { pitchShift } from 'kobushi';

const out = pitchShift(input, 44100, +5, { method: 'psola' });
// method: 'psola' | 'wsola' | 'pv' | 'pv-formant' | 'lpc' | 'pghi' | 'signalsmith' | 'hnm' | 'world' | 'whisp' | 'mix' | 'drums'

const out2 = pitchShift(input, 44100, +5, { method: 'hnm', f0: 'swiftf0' });
// f0: 'yin' | 'swiftf0' | 'ac' | 'shs' | 'contrast' | 'harvest', or a precomputed F0Track
```

`semitones` may also be a per-sample `Float32Array` (a pitch curve), for every method.
`f0` picks the tracker for every method that uses one (all but wsola, pv, mix and drums); by
default they use subharmonic summation (`DEFAULT_F0 = 'shs'`, also `trackF0`'s
default), and WORLD uses Harvest. SHS replaced YIN as the default: on
vocadito's 40 sung tracks it reaches 98.0 % raw pitch accuracy and 5.9 %
voicing error against YIN's 94.2 % and 8.0 %, at about the same speed
(`bench/f0.ts --vocadito`). `f0: 'yin'` still selects YIN. For WORLD, `f0: 'swiftf0'` (or
`worldShift(x, sr, ratio, { f0Method: 'swiftf0' })`) takes f0 from SwiftF0
instead; any F0Track is put on WORLD's 5 ms grid by `f0TrackToWorld`
(interpolated inside voiced stretches, 0 where unvoiced). Harvest stays the
default: on the fixtures it is now both faster and slightly more accurate
(`npm run bench:world-f0`).

[AstraF0_Light](#astraf0_light-built-in) is built in too, as a function of its
own because it adds 0.7 MB to a bundle. Three more,
[AstraF0](#astraf0-with-your-own-onnx-runtime),
[HSPE](#hspe-with-your-own-onnx-runtime) and
[FCPE](#fcpe-with-your-own-onnx-runtime), run in an ONNX runtime you bring.
On sung voice AstraF0 is the most accurate in pitch, and HSPE makes the fewest
voicing errors.

Also exported: `trackF0` and the trackers (`yin`, `swiftF0`, `acPitch`,
`shsPitch`, `harvest`), `decodeWav` / `encodeWav` / `toMono`, `synthVoice`,
`resampleRate`, the per-method functions (`psolaShift`, `wsolaShift`, `pvShift`,
`lpcShift`, `signalsmithShift`, `hnmShift`, `worldShift`, `whispShift`, plus `f0TrackToWorld`) with their option
types, WORLD's `cheapTrick` / `d4c` / `worldSynthesis`, and the FFT / LPC
building blocks.

### Options, presets and formant shift

Every method has a tunable option group (`psola`, `wsola`, `pv` for pv /
pv-formant / pghi, `lpc`, `signalsmith`, `hnm`, `world`, `whisp`) and named presets.
With no options, or `preset: 'default'`, every method runs at its defaults,
the settings the benchmarks below use. Every option keeps the output length
equal to the input length.

```ts
// A named variant, with your own options merged on top of it.
pitchShift(input, 44100, -5, { method: 'pv-formant', preset: 'transients', pv: { fftSize: 4096 } });

// Formants moved independently of the pitch (1.2 ≈ formants up 3 st).
pitchShift(input, 44100, +5, { method: 'hnm', formantShift: 0.9 });

// f0 search range for the tracker (and WORLD's Harvest).
pitchShift(input, 44100, -12, { method: 'psola', f0Range: { fmin: 50, fmax: 400 } });
```

`METHOD_OPTIONS[method]` lists each option with its label, description,
range and default, `METHOD_PRESETS[method]` the presets; the demo builds its
controls from the same tables. Out-of-range values throw a `RangeError`.

| Method | Options | Presets |
|---|---|---|
| psola | grain window shape, grain length (periods), grain selection (nearest / interpolate), mark regularisation, mark search window, mark polarity, sub-sample grains, unvoiced hop, formant shift | smooth, textbook, dry |
| wsola | frame, search tolerance, overlap, window shape, similarity (NCC / cross-correlation / AMDF), search (coarse-fine / full) | precise, low-voice, amdf |
| pv, pv-formant, pghi | FFT size, overlap, window shape, transients (phase reset) and their threshold; pv and pv-formant: phase locking (identity / scaled / none), peak neighbours and threshold; pv-formant and pghi: envelope (harmonic / true envelope / cepstral), its order, iterations and gain limit, loudness compensation, formant shift; pghi: tolerance | pv: hi-res, short, transients, scaled, unlocked; pv-formant: true-envelope, cepstral, hi-res, transients, scaled; pghi: hi-res, true-envelope, transients |
| lpc | order, frame, hop, window shape, pre-emphasis, residual shifter (psola / pv / pghi / wsola), marks, bandwidth expansion, lag window, noise floor, coefficient sub-block, formant shift | lp-psola, pv-residual, pghi-residual, wsola-residual, soft |
| signalsmith | block, interval, tonality limit, formant compensation, loudness compensation, formant base frequency, formant shift | cheaper, no-formants, all-tonal |
| hnm | hop, window (periods), voicing ratio, voicing misses, max voiced frequency, harmonic and noise gains, phase (measured / zero), noise timing (pitch-sync / keep), loudness compensation, voice-like fundamental, formant shift | harmonic-only, breathy, zero-phase, long-window |
| whisp | hop, window (4 or 8 periods), detail window (`detailPeriods`: 2, 4 or 8 periods), harmonic phases (source / source-filter / nearest), chirp warping, f0 refinement, residual (keep / pitch-sync / remodulate), max harmonic frequency, loudness compensation, voice-like fundamental, formant shift | pitch-sync-residual, pulsing-breath, short-window, short-detail, hnm-phase |
| world | frame period, CheapTrick q1, D4C threshold, aperiodicity scale, formant shift (plus `fftSize` and the Harvest range in code) | breathy, clean, smooth-envelope |
| mix | frame, keep attacks and their threshold, split percussion, keep formants, formant shift | plucked, sustained, lead |
| drums | attack length, piece length, search tolerance, attack threshold | |

`formantShift` works for every method except wsola, pv and drums, which move the
formants with the pitch by construction. How each method does it: psola
resamples each grain; pv-formant / pghi read the envelope at f/φ; lpc fits a
new all-pole model to the model spectrum read at f/φ; signalsmith uses the
library's formant factor; hnm, world and whisp read their envelopes at f/φ; so does mix, on top of moving
the formants with the pitch unless `mix.formants` is on.

### Mixes, drums and instruments

```ts
import { timePitch } from 'kobushi';

// Three semitones up and a quarter longer, in stereo.
const [left, right] = timePitch([l, r], 48000, { method: 'mix', semitones: 3, timeRatio: 1.25 });
const loop = timePitch([l, r], 48000, { method: 'drums', timeRatio: 0.8 });
const piano = timePitch([l, r], 48000, { preset: 'plucked', semitones: -2 });
```

Pitch and time are independent. `semitones` may be a curve with one value per
input sample; `timeRatio` is one number (2 = twice as long), and every channel
comes out `round(length · timeRatio)` samples long. Sample rates from 8 to
192 kHz. `pitchShift` takes both methods too, for one channel at its own length.

| Material | method | preset | what differs |
|---|---|---|---|
| Full mix, or anything | `mix` | | 85 ms frames, percussion split off, attacks kept |
| Drums, percussion, loops | `drums` | | no spectra at all: attacks copied, the rest cut and joined as waveform |
| Piano, guitar, bass | `mix` | `plucked` | 170 ms frames, for low notes and close chords |
| String section, pads, organ | `mix` | `sustained` | 170 ms frames, no search for attacks, no split |
| Winds, brass, solo strings | `mix` | `lead` | 45 ms frames, formants kept, no split; for one note at a time |

`MATERIALS` is this table as data. A solo voice is better off with the methods
above.

**Stereo.** All channels share every decision: the attacks, the split, the turn
of each spectral peak, the cuts and the cross-fades. Level and phase between
the channels stay as they were.

**Measured** on synthetic signals at 48 kHz, 1.5 times longer. *Attack*: how
well the first 15 ms of 14 drum hits match the input's (1 = the same waveform).
*Pre-echo*: level of the 30 ms before a hit against the 30 ms after. *Error*:
what is left of a seven-note chord, and of a low E with five partials, when the
right tones are taken out.

| | attack | pre-echo | chord error | low E error |
|---|---:|---:|---:|---:|
| mix | 0.99 | −33 dB | −19 dB | −26 dB |
| mix, plucked | 0.99 | −33 dB | −47 dB | −57 dB |
| mix, sustained | 0.25 | 1 dB | −47 dB | −57 dB |
| drums | 0.99 | −68 dB | −6 dB | −12 dB |
| pv (`pvStretch`) | 0.29 | −16 dB | −4 dB | 0 dB |
| wsola (`wsolaStretch`) | 0.30 | −14 dB | −5 dB | −27 dB |

One minute of stereo at 48 kHz takes 2.3 to 2.8 s with `mix` (`sustained` and
`lead`: 1.0 to 2.2 s) and 0.5 to 1.1 s with `drums`, one thread, Node 22.
**Not checked:** real recordings, and how any of it sounds. Nobody has listened yet.

### AstraF0_Light, built in

[AstraF0_Light](https://github.com/KdaiP/AstraF0_light) is AstraF0 retrained
and quantised to 8 bits by its author, with new processing around the network.
It needs no model file and no ONNX runtime, only WebAssembly SIMD:

```ts
import { astraF0Light, pitchShift } from 'kobushi';

const f0 = astraF0Light(input, 44100); // options: fmin, fmax, threshold (0.3)
const out = pitchShift(input, 44100, +5, { method: 'whisp', f0 });
```

It takes about 5 ms per second of audio on one CPU thread, and 0.1 s once to
start. In a browser, call it in a worker.

**How it runs.** It is the package's own C++, unchanged, compiled to
WebAssembly (`scripts/astraf0-light/build.py`, needed only to take over a new
version). Its accuracy rests on nearly 2,000 lines of tuned rules around the
network, which a port to TypeScript would have to follow line by line.

**Checked** against the package's library on 35 signals (sung, synthetic, noisy,
reversed, very quiet, very short, 53 s long): with the package's `sse2` backend
the pitch is within 0.0003 cents, with the same voicing in all 16,373 frames.
The package picks a backend for the processor, and those differ among
themselves: `avx2` and `avx512` are 0.1 cents from `sse2` in the median, about
1.5 cents at the 99th percentile, and decide the voicing of about 1 frame in
800 differently.

**Accuracy.** Its author reports an F1 of 83.0 % on
[pitch-benchmark](https://github.com/lars76/pitch-benchmark), ten datasets
mostly with added noise, room echo or a poor microphone, against 78.5 % for
AstraF0 and 83.0 % for HSPE. On clean Vocadito it is 95.2, 94.7 and 95.0 %.
**Not measured here yet** on Vocadito or any other recording with a known
pitch; to do so, next to AstraF0:

```sh
node --experimental-strip-types --no-warnings bench/f0.ts --vocadito <dir> --trackers astraf0-light,shs --astraf0 .scratch/models/astraf0.onnx
```

On the bench's synthetic voices it makes half of AstraF0's voicing errors (1.1
against 2.1 %) at the same pitch accuracy. Like AstraF0's, its training
recordings are not listed. Code and weights are MIT.

### AstraF0, with your own ONNX runtime

[AstraF0](https://github.com/KdaiP/AstraF0) is a small neural f0 tracker
(1.08 M parameters, 4.4 MB). Neither the model nor a runtime for it is part of
the package. Export it once from the MIT-licensed `astraf0` package, load it
with onnxruntime-node or onnxruntime-web, and pass the track on:

```sh
pip install astraf0 onnx onnxruntime
python scripts/export-astraf0.py .scratch/models/astraf0.onnx
```

```ts
import * as ort from 'onnxruntime-node';
import { astraF0, ortRunner, pitchShift } from 'kobushi';

const session = await ort.InferenceSession.create('astraf0.onnx');
const f0 = await astraF0(input, 44100, ortRunner(ort, session));
const out = pitchShift(input, 44100, +5, { method: 'whisp', f0 });
```

Vocadito's 40 sung tracks, 60–800 Hz, one CPU thread
(`bench/f0.ts --vocadito <dir> --astraf0 <file> --hspe <file> --hspe-fast <file> --fcpe <file>`):

| tracker | within 50 cents % | median cents | voicing error % | ms per second of audio |
|---|---|---|---|---|
| AstraF0 | 99.2 | 2.8 | 6.4 | 3 |
| FCPE | 98.9 | 3.4 | 10.7 | 22 |
| HSPE-Fast | 98.4 | 3.0 | 4.5 | 8 |
| HSPE | 98.1 | 2.8 | 4.6 | 23 |
| SwiftF0 | 98.1 | 3.9 | 5.2 | 82 |
| SHS (default) | 97.8 | 3.1 | 5.8 | 4 |

`threshold` defaults to 0.06, as in the package, which marks many unvoiced
frames voiced. For clean or moderately noisy recordings try
`astraF0(input, 44100, run, { threshold: 0.2 })`: the voicing error falls from
6.4 to 5.5 % on Vocadito and from 5.5 to 4.9 % on 24 spoken PTDB-TUG clips,
with 0.2 points more voiced frames missed on each. Keep 0.06 for singing under
loud backing or other voices: at 0 dB, 0.2 raises the error from 12.7 to 14.2 %
(synthetic music) and from 28 to 35 % (eight talkers). The 0.2 was picked on
these same recordings.

AstraF0's authors do not list their training recordings, so Vocadito may be
among them. Given the same 16 kHz audio, the pitch is within 0.002 cents of the
Python package's with the same voicing in every frame (four clips); from
44.1 kHz the two resamplers differ, by 0.1–0.6 cents in the median.
The package's optional period refinement is not included.

### HSPE, with your own ONNX runtime

[HSPE](https://github.com/IAHispano/HSPE) (Aznar 2026) is a neural f0 tracker
in two sizes: HSPE (1.1 M parameters, 6.6 MB) and HSPE-Fast (0.12 M, 1 MB),
which looks only 40 ms ahead. Its authors publish both as ONNX, so there is
nothing to export:

```sh
curl -L --create-dirs -o .scratch/models/hspe_offline.onnx https://huggingface.co/IAHispano/HSPE/resolve/main/v2.0.0/hspe_offline.onnx
curl -L --create-dirs -o .scratch/models/hspe_fast.onnx https://huggingface.co/IAHispano/HSPE/resolve/main/v2.0.0/hspe_fast.onnx
```

```ts
import * as ort from 'onnxruntime-node';
import { hspe, ortRunner, pitchShift } from 'kobushi';

const session = await ort.InferenceSession.create('hspe_offline.onnx');
const f0 = await hspe(input, 44100, ortRunner(ort, session));
// HSPE-Fast: hspe(input, 44100, runner, { model: 'fast' })
const out = pitchShift(input, 44100, +5, { method: 'whisp', f0 });
```

**Licence.** The code is MIT. The weights are released for research and
non-commercial evaluation: part of their training data (GTSinger) is
non-commercial. Kobushi neither contains nor downloads them.

Its scores on Vocadito are in [AstraF0's table](#astraf0-with-your-own-onnx-runtime).
On four of those tracks, given the same 16 kHz audio, the pitch is within
0.0001 cents of the `hspe` package's in every voiced frame, with the same
voicing. To run the benchmark:

```sh
node --experimental-strip-types --no-warnings bench/f0.ts --vocadito <dir> --trackers shs \
  --astraf0 .scratch/models/astraf0.onnx --hspe .scratch/models/hspe_offline.onnx --hspe-fast .scratch/models/hspe_fast.onnx
```

Its authors score pitch and voicing together (F1 at 50 cents). On Vocadito,
averaged over eight versions of the clips, most with added noise, room echo or
a poor microphone, they give HSPE 0.890, HSPE-Fast 0.872 and AstraF0 0.867. On
MIR-1K, karaoke singing with four levels of backing, AstraF0 leads: 0.949
against 0.923 and 0.893. They list their training recordings, and Vocadito is
not among them.

The model does its own spectra and pitch decoding. `hspe` resamples, runs
signals over 2.5 s (HSPE-Fast: 2 s) in cross-faded windows, and applies the
voicing threshold (0.5), as the `hspe` package 2.0.1 does.

### FCPE, with your own ONNX runtime

FCPE (Luo et al. 2025) is a neural f0 tracker of 43 MB, too big to embed, so
neither the model nor a runtime for it is part of the package. Export it once
from the MIT-licensed `torchfcpe` package, load it with onnxruntime-node or
onnxruntime-web, and pass the track on:

```sh
pip install torchfcpe torch onnx onnxruntime
python scripts/export-fcpe.py .scratch/models/fcpe.onnx
```

```ts
import * as ort from 'onnxruntime-node';
import { fcpe, ortRunner, pitchShift } from 'kobushi';

const session = await ort.InferenceSession.create('fcpe.onnx');
const f0 = await fcpe(input, 44100, ortRunner(ort, session));
const out = pitchShift(input, 44100, +5, { method: 'whisp', f0 });
```

`ortRunner` wraps an ONNX Runtime session; any function that maps named
float32 tensors to named float32 tensors (`ModelRunner`) will do. On the
fixture's sung take the pitch is within 0.002 cents of the Python package's,
with the same voicing in every frame. It takes 10 ms frames (SwiftF0: 16 ms)
and about 32 ms per second of audio on one CPU thread (SwiftF0 in the built-in
interpreter: 140). It is not more accurate than SwiftF0 on the synthetic
clips, and [SwiftF0's author's benchmark](https://github.com/lars76/pitch-benchmark)
ranks it lower (F1 0.728 against 0.781). `bench/f0.ts --fcpe <file>` adds it
to the tracker benchmark.

### NSF-HiFiGAN, a neural singing vocoder

`nsfHifiganShift` regenerates the voice with OpenVPI's NSF-HiFiGAN: the
input's log-mel spectrogram, its f0 times the ratio, and the model makes a new
waveform. Like FCPE it runs in the ONNX runtime you bring:

```ts
const session = await ort.InferenceSession.create('pc_nsf_hifigan.onnx');
const out = await nsfHifiganShift(input, 44100, 2 ** (5 / 12), ortRunner(ort, session));
// options: f0Track, formantShift (0.5–2), maxFrames (piece length), mel (other spectrogram settings)
```

**Licence.** The code here is MIT, and so is the
[model's code](https://github.com/openvpi/SingingVocoders). OpenVPI's trained
weights are [CC BY-NC-SA 4.0](https://openvpi.github.io/vocoders/#license):
Kobushi neither contains nor downloads them. Their page allows integration
into applications and commercial music made with them, but asks for
attribution and, in commercial products, for a notice before purchase. Models
you train yourself are yours.

**Model.** An ONNX file as DiffSinger's exporter writes it: `mel`
[1, frames, 128] (natural log, 44.1 kHz, FFT 2048, hop 512, 40–16000 Hz) and
`f0` [1, frames] in, `waveform` out. Use a *pitch-controllable* one
(PC-NSF-HiFiGAN, 2025.02 or later); the earlier ones expect the spectrogram
and the f0 to agree.

**Checked:** spectrogram, f0 timing and output against OpenVPI's own code with
the published architecture and random weights: 120 dB signal-to-difference
ratio, and spectrograms within 0.0003 with and without formant shift. The
trained PC-NSF-HiFiGAN 2025.02 is scored against four built-in methods in the
[repair test](#repair-experimental-a-network-that-cleans-up-a-shift). **Not
checked:** its place in the full benchmark below. To score it, see
`bench/neural.ts`.

Signals over 12 s are cut at quiet unvoiced frames and the pieces cross-faded.
In a passage with no such frame within 6 s, a cut lands in a voiced sound,
where the harmonics' phases jump. On two CPU cores the network takes 0.6–1.1 s
per second of audio.

### SiFi-GAN, WORLD with a neural synthesis

`sifiGanShift` is the WORLD shift with SiFi-GAN (Yoneyama et al. 2023) in
place of WORLD's synthesis: Harvest f0 × ratio, CheapTrick envelope, D4C
aperiodicity, network. It works at 24 kHz, so nothing above 12 kHz survives.

```sh
git clone --depth 1 https://github.com/chomeyama/SiFiGAN .scratch/SiFiGAN
pip install torch torchaudio h5py joblib scikit-learn onnx onnxruntime
python scripts/export-sifigan.py --checkpoint <…steps.pkl> --stats <….joblib> --out sifigan.onnx
```

```ts
const session = await ort.InferenceSession.create('sifigan.onnx');
const out = await sifiGanShift(input, 44100, 2 ** (5 / 12), ortRunner(ort, session));
// options: f0Track, harvest (search range), formantShift (0.5–2), maxFrames (piece length)
```

**Licence.** The [model's code](https://github.com/chomeyama/SiFiGAN) is MIT.
Its README links a model trained on speech and singing (LibriTTS-R and
NUS-48E) without saying what licence the weights have; ask its author before
shipping them. Kobushi neither contains nor downloads them. The checkpoint and
its statistics are Python pickles: loading one can run code, so only export
files you trust.

**Checked:** on 5 s of the fixture's sung take, the features against pyworld
and pysptk (largest difference 1e-6) and the output against the original
network with random weights (129 dB signal-to-difference ratio). **Not
checked:** the sound of the trained weights. On two CPU cores the shift takes
0.8 s per second of audio.

### Repair (experimental), a network that cleans up a shift

**Use `nsfHifiganShift` instead for quality:** in the test below it beats every
repair. `repairShift` is here to experiment with.

**Weights:** [`repair.onnx`](https://github.com/FuouM/Kobushi/releases/download/repair-v1/repair.onnx)
(29 MB, CC BY 4.0), the network tested below, from the
[`repair-v1` release](https://github.com/FuouM/Kobushi/releases/tag/repair-v1).
The vocoder comes from OpenVPI, see
[NSF-HiFiGAN](#nsf-hifigan-a-neural-singing-vocoder).

`repairShift` shifts with a built-in method, cleans the spectrogram with a
network trained on that kind of damage, and renders it with NSF-HiFiGAN. The
training needs only clean recordings: `roundTrip` shifts them away and back,
so the pitch and the length stay and only the artefacts are new. The idea is
from [arXiv:2601.10345](https://arxiv.org/abs/2601.10345); that paper uses a
diffusion model, this is a small convolutional network. To train your own:

```sh
# one folder per voice inside each; speech is optional
node --experimental-strip-types --no-warnings scripts/make-repair-pairs.ts <dry singing WAVs> .scratch/pairs-singing
node --experimental-strip-types --no-warnings scripts/make-repair-pairs.ts <dry speech WAVs> .scratch/pairs-speech
pip install torch numpy onnx onnxruntime
python scripts/train-repair.py .scratch/pairs-singing .scratch/pairs-speech --out .scratch/models/repair.onnx
```

The trainer draws from its folders equally often, holds out whole voices, and
weights the loss towards what is audible. It uses CUDA when there is one.

```ts
const load = async (file: string) => ortRunner(ort, await ort.InferenceSession.create(file));
const models = { repair: await load('repair.onnx'), vocoder: await load('pc_nsf_hifigan.onnx') };
const out = await repairShift(input, 44100, +5, models, { shift: { method: 'world' } });
```

To score it, give `bench/neural.ts` the name `repair` and both files,
`repair.onnx,pc_nsf_hifigan.onnx`.

**Results.** Trained on 7,236 pairs from VocalSet (15 singers) and VCTK (76
speakers), about 15 minutes on an RTX 3060. The error on 9 held-out voices fell
by 15 %. Tested on 36 clips of voices that were in neither set (8 VocalSet, 16
vocadito, 12 VCTK), at ±4, ±7 and ±12 semitones. The numbers are the mean change
in UTMOS, a network's estimate of how natural a voice sounds, against the
unshifted clip; closer to 0 is better. "+ vocoder" is the shift rendered by
PC-NSF-HiFiGAN with no repair.

| Shift | alone | + vocoder | + repair + vocoder |
|---|---|---|---|
| `psola` | −0.45 | −0.39 | −0.38 |
| `whisp` | −0.67 | −0.42 | −0.40 |
| `hnm` | −0.47 | −0.47 | −0.41 |
| `world` | −0.75 | −0.51 | −0.44 |
| **PC-NSF-HiFiGAN** (`nsfHifiganShift`) | **−0.26** | | |
| [PitchUNet](https://huggingface.co/AlexAlexBabarika/SelfSupervised-Pitch-Shifter), pretrained | −0.43 | | |

* The vocoder does most of the repair. The network adds 0.02 to 0.07, nearly
  all of it on speech (0.06 to 0.25 on VCTK); on the songs of vocadito it adds
  nothing and makes `world` slightly worse (−0.04).
* `nsfHifiganShift` leads the best repair by 0.12 (95 % interval 0.08 to 0.17).
* PitchUNet repairs WORLD shifts and was trained up to ±6 semitones. 11 % of
  its voiced frames are more than 50 cents off, against 2.5 to 4 % for
  everything else in the table.

**Limits.** UTMOS is made for speech and gives even the unshifted VocalSet clips
1.4 of 5, so small differences on singing mean little; nobody has compared the
outputs by ear. A pair holds the damage of two shifts, a real shift that of one:
training on 40 to 100 % of the damage only approximates it. The L1 loss smooths
the spectrogram a little.

## CLI

```sh
npx kobushi in.wav out.wav <semitones> [psola|wsola|pv|pv-formant|lpc|pghi|signalsmith|hnm|world|whisp|mix|drums]
npx kobushi in.wav out.wav <semitones> mix|drums [time ratio]
```

`mix` and `drums` keep the channels; for the others multichannel input is mixed
to mono. Output is 16-bit PCM (normalised to 0.999
if it would clip).

## Development

Node ≥ 22.6 (tests and the bench run the `.ts` sources with `--experimental-strip-types`).

```sh
npm install
npm run typecheck
npm test                  # node:test, every method × shift on synthetic voices
npm run build             # tsc → dist/ (.js, .d.ts, source maps)
npm run check             # all three
npm run bench:fetch -- all  # download + prepare the public corpora (≈ 180 MB in .scratch/datasets)
npm run bench:suite       # every voice method × corpus × shift → .scratch/bench/report.md (see Benchmark)
npm run bench             # the same harness on synthetic + fixture clips only, no download
npm run bench:retune      # real-voice retune benchmark (all methods, fixture below)
npm run bench:speed       # ms per second of audio for every method (-- --js for the JavaScript path)
npm run bench:truth       # synthetic ground-truth benchmark (-- --variants adds WHiSP's options)
npm run bench:world-f0    # WORLD with Harvest vs SwiftF0 f0: accuracy, output quality, speed
node --experimental-strip-types --no-warnings bench/f0.ts [--vocadito <dir>]   # f0 tracker benchmark
npm run demo              # Vite dev server for demo/ (run `npm install` in demo/ first)
```

`KOBUSHI_AUDIO_DIR=<dir> npm test` writes every test input and output as WAV for listening.

```text
src/       the library (src/cli.ts is the CLI; src/wasm/ holds the WebAssembly SIMD kernels)
test/      node:test suites + shared signals and measurements; fixtures/ holds the real-voice sample
bench/     benchmark harnesses (corpus suite, real-voice retune, ground truth, f0) and scoring;
           corpora/ fetches and prepares the public corpora, baselines/ holds saved suite medians
scripts/   bake-midi.ts: MIDI melody → note list JSON, aligned to a sung take;
           embed-model.ts: ONNX model → base64 module (src/swiftf0-model.ts);
           export-astraf0.py, export-fcpe.py, export-sifigan.py: these models as ONNX;
           astraf0-light/: AstraF0_Light's C++ as WebAssembly (src/astraf0-light-wasm.ts);
           make-repair-pairs.ts, train-repair.py: training pairs and network of `repairShift`
demo/      browser demo (Vite + SoulWindow), deployed to GitHub Pages
```

## Algorithms

| File | What it implements | Follows |
|---|---|---|
| `fft.ts` | Radix-2 complex FFT/IFFT (in place, precomputed twiddles, cached per size), real-FFT helpers, Hann and Kaiser windows | Cooley & Tukey 1965 |
| `yin.ts` | YIN f0 estimator: difference function (via FFT), cumulative-mean-normalised difference, absolute threshold, parabolic interpolation; frame track + voicing; median smoothing; sub-octave check | de Cheveigné & Kawahara 2002 |
| `psola.ts` | TD-PSOLA: pitch marks on dominant-polarity peaks guided by the f0 track, asymmetric Hann grains to neighbouring marks (≈ 2 periods), synthesis marks at T/ratio, unvoiced grains on a fixed 5 ms hop (cross-faded by voiced coverage) | Moulines & Charpentier 1990 |
| `windows.ts` | Window shapes (Hann, Hamming, Blackman, Blackman–Harris, triangular) for the options below | Harris 1978 |
| `variants.ts` | Option tables, presets and validation for every method | — |
| `wsola.ts` | WSOLA time stretch (30 ms frames, ±12 ms similarity search) + resampling → pitch shift (formants move) | Verhelst & Roelands 1993 |
| `oscillators.ts` | Sums a frame's harmonics as rotating phasors, shared by hnm and whisp | — |
| `wasm/` | `signal.ts`: dot product, sinc, oscillator, single-bin and row-sum kernels with their JavaScript counterparts; `runtime.ts`: loading and the FFT; `kernels.ts`, `emit.ts`: the kernels and their encoder | — |
| `resample.ts` | Kaiser-windowed-sinc resampler (tabulated kernel, anti-aliasing when decimating), plus linear | Smith & Gossett 1984; Kaiser 1974 |
| `phaseVocoder.ts` | STFT phase vocoder time stretch with identity phase locking, then resampling. `preserveFormants`: per-frame envelope E(f), magnitudes × E(r·f)/E(f) before resampling, × √r for equal loudness | Flanagan & Golden 1966; Dolson 1986; Laroche & Dolson 1999; Röbel & Rodet 2005 |
| `lpc.ts` | LPC source–filter shift: pre-emphasis, autocorrelation + Levinson–Durbin, PARCOR-domain coefficient interpolation, inverse filter → residual, PSOLA (or PV) on the residual, re-filter, de-emphasis. Exact reconstruction at ratio 1 | Atal & Hanauer 1971; Makhoul 1975; Moulines & Laroche 1995 |
| `pghi.ts` | Phase Gradient Heap Integration for one frame (Algorithm 1 of the paper); used by `phaseVocoder.ts` with `phase: 'pghi'` (method `pghi`) | Průša & Holighaus 2017; Průša, Balazs & Søndergaard 2017 |
| `signalsmith.ts` | Port of Signalsmith Stretch 1.3.2 (MIT): Kaiser STFT with half-bin spectrum, peak-mapped frequency map, phase prediction from the previous block and from neighbouring bins, formant compensation | Signalsmith Audio |
| `hnm.ts` | Harmonic + noise model: per-frame harmonic amplitudes/phases below a maximum voiced frequency, noise = residual; resynthesis at the new f0 from the harmonic envelope, cubic phase interpolation; the noise re-timed with the new periods (`retime.ts`) | Stylianou 2001; McAulay & Quatieri 1986 |
| `whisp.ts` | WHiSP: harmonics measured on a chirp-warped, pitch-synchronous grid with soft per-harmonic voicing; resynthesis at the new f0 with each harmonic keeping its own relative phase; the residual re-timed pitch-synchronously with the new periods. Exact reconstruction at ratio 1 | New here; see [WHiSP](#whisp-a-new-method) |
| `mix.ts` | Mixes and instruments: percussive part through `drums.ts`, the rest through a phase vocoder whose turn per peak is shared by all channels; rising peaks at an attack are not turned; resampling | Driedger et al. 2014; Laroche & Dolson 1999; Puckette 1995; Röbel 2003; Bonada 2000 |
| `drums.ts` | Attacks copied, WSOLA between them on all channels together, cross-fades that keep the power level; resampling | Verhelst & Roelands 1993; Fink et al. 2016 |
| `onsets.ts` | Attacks to the sample: spectral flux on third-octave bands, then the steepest rise of energy | Dixon 2006; Böck & Widmer 2013 |
| `separate.ts` | Tonal and percussive part by running medians and one soft mask for all channels | FitzGerald 2010 |
| `time-warp.ts` | Time map for a pitch ratio and a time ratio together, with unstretched attacks | Duxbury et al. 2002 |
| `world/` | Port of WORLD (BSD-3): Harvest f0, CheapTrick envelope, D4C aperiodicity, synthesis; `shift.ts` multiplies f0 by the ratio and resynthesises | Morise 2015, 2016, 2017; Morise et al. 2016 |
| `f0.ts` | `trackF0(x, sr, method)`: one entry point for all trackers; `DEFAULT_F0` (SHS) | — |
| `swiftf0.ts`, `onnx-*.ts`, `swiftf0-model.ts` | SwiftF0 (MIT model, embedded): 16 kHz resampling, windowed inference, reference post-processing; a minimal ONNX protobuf reader and interpreter that runs it (matches onnxruntime within 0.02 cents) | Nieradzik 2025 |
| `astraf0.ts`, `fcpe.ts`, `pitch-bins.ts`, `mel.ts`, `neural.ts` | AstraF0 and FCPE (MIT) in the caller's ONNX runtime: log-mel spectrogram (librosa's Slaney filters), decoding, and the interface to the runtime | Luo et al. 2025; Slaney 1998 |
| `astraf0-light.ts`, `astraf0-light-wasm.ts` | AstraF0_Light (MIT, embedded): the package's C++ and 8-bit weights, compiled to WebAssembly | KdaiP 2027 |
| `hspe.ts` | HSPE and HSPE-Fast (code MIT, weights non-commercial) in the caller's ONNX runtime: cross-faded windows over the signal, voicing | Aznar 2026 |
| `nsf-hifigan.ts`, `vocode.ts` | Neural vocoder shift in the caller's ONNX runtime: spectrogram, continuous f0 × ratio, NSF-HiFiGAN, pieces cross-faded | Kong et al. 2020; OpenVPI |
| `repair.ts` | Shift, spectrogram repair network, NSF-HiFiGAN, all in the caller's ONNX runtime; `roundTrip` makes its training pairs | arXiv:2601.10345 (the self-supervised pairs) |
| `sifigan.ts` | WORLD analysis, mel-cepstrum (SPTK's `freqt`), SiFi-GAN in the caller's ONNX runtime | Yoneyama et al. 2023; Tokuda et al. 1994 |
| `ac-pitch.ts`, `f0-path.ts` | Autocorrelation pitch: window-corrected normalised autocorrelation, candidate strengths, Viterbi path with octave-jump and voicing costs (Praat's "To Pitch (ac)" design; default ceiling 600 Hz as in Praat) | Boersma 1993 |
| `shs.ts` | Subharmonic summation on a 48-points-per-octave log spectrum (15 subharmonics, h = 0.84), candidates weighted by a time-domain periodicity check (not in Hermes; SHS alone calls noise voiced), Viterbi path | Hermes 1988 |
| `contrast.ts` | Warped harmonic contrast: SHS's candidates re-scored by the energy on the harmonics against the energy between them, on frames warped along the glide; Viterbi path | New here; see [below](#other-new-algorithms) |
| `voice-source.ts` | The fundamental's level on upward shifts (whisp, hnm), fitted on singers | New here; data: Wilkins et al. 2018 |
| `breath.ts` | Breath remodulation: the noise stays, its pulsing moves to the new pitch (whisp option) | New here; cf. Mehta & Quatieri 2005 |
| `synth.ts` | Voice-like test signal: Rosenberg glottal pulses (differentiated), 3 cascade formant resonators, optional vibrato and an unvoiced noise segment | Rosenberg 1971; Klatt 1980 |
| `wav.ts` | WAV read (PCM 8/16/24/32, float 32/64, EXTENSIBLE) and write (PCM16 / float32) | RIFF/WAVE spec |
| `index.ts` | Uniform `pitchShift()` API, `semitonesToRatio()`, re-exports | — |

### Which variant of each method

* **psola**: classic TD-PSOLA. Pitch marks are peak-picked near the period predicted
  from the f0 track (an epoch proxy, not a glottal-closure-instant detector such
  as DYPSA/SEDREAMS), then regularised: within a voiced run each mark sits on a
  grid stepped by the median of the surrounding peak-to-peak intervals, offset
  by the median of its 9 neighbours' peak-to-grid offsets. Without this the pick
  flips between two similar peaks of a period, grains are overlap-added up to a
  third of a period off and the output sounds rough or crackly (4–6 dB lower
  harmonics-to-noise ratio on the real take). Each regularised mark is then
  aligned on the waveform: it moves (within the ±0.3-period search window) to
  where the period around it best matches the period around the previous mark
  (normalised cross-correlation), so every mark sits at the same point of its
  period. Peak picks, even regularised, wander by the input's own jitter; on the
  melody retune of the real take that doubled the output's period jitter (Praat
  jitter 1.7 % against the input's 0.85 %; aligned: 0.9 %) and was heard as
  crackling. Grain repetition/skipping follows the nearest analysis mark.
  Marks and grains sit between samples (the peak of the alignment's
  correlation, grains read by a 16-tap windowed sinc). Rounded to whole
  samples, as before (`subSample: false`), each pulse is up to half a sample
  off. That fills the gaps between the high harmonics with noise: on the
  ground truth, going up, LSD 9.8 against 8.0 dB and envelope 5.2 against 3.2;
  on 12 VocalSet clips a +7 st round trip comes back at 9.3 instead of
  11.2 dB LSD. On read speech it makes no difference, and on the real take
  below the envelope distance is 0.2 dB worse.
* **wsola / pv**: "time-stretch by r, then resample by 1/r". Both move the formants
  by r (the chipmunk / giant effect). This is the standard textbook construction.
  A pitch curve r(n) uses the time map τ(n) = Σ r(m): synthesis frames analyse
  the input at τ⁻¹(frame time), and the stretched signal is read back at τ(n)
  with the cutoff following the local read speed. A constant r gives τ(n) = r·n.
* **pv-formant**: the same phase vocoder, plus formant correction inside the STFT
  loop. Envelope estimator, option `pv.envelope`:
  * `'harmonic'` (default): harmonic peaks found from the f0 track, joined by linear
    interpolation in log magnitude; unvoiced frames use plain cepstral smoothing
    (order sr/1000). In the spirit of the peak-based "discrete cepstrum"
    (Galas & Rodet 1990) without the cepstral fit.
  * `'true-envelope'`: iterative cepstral smoothing (Imai & Abe 1979; Röbel & Rodet
    2005) with order ≈ 0.5·sr/f0. On the synthetic test signal it rings between
    harmonics (several dB of overshoot), which is why it is not the default.

  The correction gain is clamped at +40 dB (`maxEnvelopeGainDb`).
* **lpc**: residual-excited LPC (LP-PSOLA style). Default residual shifter is PSOLA
  with f0 from the original signal. Its pitch marks are found on the original
  signal and moved onto the residual's excitation pulses: the offset is the peak
  of the residual's energy summed over the mark and its 8 neighbours, then the
  median over ±40 marks (a single noisy residual peak used to pull marks off by
  up to half a period, and a short median switched offsets every few periods).
  `lpc.marks: 'residual'` finds them on the residual instead (textbook
  LP-PSOLA; more voicing and gross pitch errors, see the retune benchmark).
  `lpc.residualShifter: 'pv'` uses the phase vocoder instead.
* **pghi**: pv-formant with the synthesis phases from PGHI instead of phase
  locking. Both phase derivatives come from the analysis phases (centred
  differences, eqs. 13–18 of "Phase vocoder done right"); the frequency
  derivative is scaled by the local stretch Hs/Ha. Tolerance 1e-6 as in the paper.
* **signalsmith**: the library's algorithm run offline: blocks centred on
  multiples of the interval (no streaming latency), FFT size the next power of
  two (the library picks 2^a·3^b·5^c), the transpose factor and the formant
  base frequency set per block from the pitch curve and the f0 track. Tonality
  limit 8 kHz (the library's command-line default). Added: loudness
  compensation (√ratio, as pv-formant), option `loudnessCompensation`.
* **hnm**: simplified from Stylianou: harmonic amplitudes are per-harmonic
  projections over a 4-period Hann window rather than a joint least-squares
  fit. A harmonic counts as voiced when at least 60 % of its band's energy is
  within ±1 window bin of it (the maximum voiced frequency of the real take:
  1.5–7 kHz, median 4.7 kHz); an earlier ±2-bin test spanned the whole band,
  so every harmonic up to 0.45·sr passed and breath was resynthesised as
  harmonics with random phases. The noise part is the analysis residual kept as a waveform (not
  re-modelled), re-timed in voiced stretches by pitch-synchronous overlap-add
  with the new periods (in place of Stylianou's pitch-synchronous noise
  envelope; `residual: 'keep'` adds it back unchanged, and its pulse bursts
  then crackle between the new pulses). Amplitudes at the new harmonics come
  from the analysed harmonic envelope, phase offsets from the nearest analysed
  harmonic, ×√ratio loudness.
* **world**: Harvest → CheapTrick → D4C on a 5 ms grid, f0 × ratio, WORLD
  synthesis. Faithful port (including WORLD's quirks), without StoneMask.
* **mix**: "stretch, then resample", like pv, with three differences. The phase
  turn of a peak comes from a second frame one synthesis hop earlier, so there
  is no phase unwrapping. Around an attack time runs at speed 1 and peaks that
  rise by 6 dB keep their own phase, so the attack keeps its waveform while
  older notes go on. The percussive part gets only what stands out from the
  tonal estimate by a factor of 4 in power: an even split raised the error of a close
  chord from −19 to −15 dB.
* **drums**: WSOLA that never moves a piece across an attack. At least a quarter
  of the time between two attacks is left to stretch, so very dense hits get
  shorter copies.
* **whisp**: designed here, see below. Options (`whisp: {...}`): `phase`
  (`'source'` default, `'source-filter'`, `'nearest'` = hnm's rule), `warp`
  (chirp-warped analysis, default on), `refineF0` (default on), `residual`
  (`'keep'` default, `'pitch-sync'` = hnm's rule,   `'remodulate'`), `sourceTilt` (default on, see
  [below](#other-new-algorithms)), `periods` (8 default, or 4),
  `detailPeriods` (8 default, 4 or 2: the window for the harmonics' amplitudes
  and phases only, never longer than `periods`), `hopSeconds`,
  `maxHarmonicHz`, `loudnessCompensation`, `formantShift`.

### WHiSP, a new method

WHiSP (Warped Harmonics with Source Phase) is a harmonic + residual shifter
like hnm, with three changes (and a fourth as an option) aimed at where the
other methods go wrong on singing. Each piece has prior art; the combination,
as far as I found, does not.

1. **Chirp-warped, pitch-synchronous analysis.** Each 5 ms frame is resampled
   onto a time axis that is uniform in the phase of the fundamental, following
   the local pitch glide (θ(t) = 2π(f0·t + α·t²/2), the fan-chirp idea of
   Weruaga & Képesi 2007, also tracked by the adaptive quasi-harmonic model of
   Pantazis et al. 2011). On that axis every harmonic of a vibrato or glide is
   an exact FFT bin, so high harmonics don't smear the way they do in hnm's
   plain windows. The f0 is refined from the harmonics' bin offsets, then the
   glide rate is re-measured from the refined track.
2. **Soft voicing per harmonic.** The bins between harmonics hold only noise
   on the warped axis, so each harmonic gets its own periodic share,
   g = √max(0, 1 − 3·noise/energy), instead of hnm's single maximum voiced
   frequency.
3. **Each harmonic keeps its own phase.** A harmonic's phase relative to the
   fundamental sets the shape of each period. hnm gives new harmonic k the
   relative phase of the analysed harmonic nearest in frequency, which
   re-indexes and smears the pulse shape when the pitch moves; WHiSP gives it
   the relative phase of analysed harmonic k (the "relative phase shift" view
   of Saratxaga et al. 2009 and Degottex & Erro 2014). An option also moves the
   vocal tract's minimum phase to the new frequencies (`phase:
   'source-filter'`); it measured the same and is slower, so it is off.
4. **Optionally, the residual moves with the pitch** (`residual:
   'pitch-sync'`). What the harmonic model doesn't explain (breath, and any
   harmonic energy the analysis missed) is re-timed by pitch-synchronous
   overlap-add, with marks where the model's own fundamental phase crosses a
   whole period (no peak picking, so no mark jitter). Kept in place, missed
   harmonic energy stays behind as a faint second voice at the old pitch. It
   gives a cleaner harmonics-to-noise ratio on big upward shifts of the real
   take (20.6 vs 18.5 dB at +12 st), but scored slightly worse on both
   benchmarks below, so the default keeps the residual in place. (hnm, whose
   residual also holds everything above its maximum voiced frequency, re-times
   it by default.)

Between harmonics the envelope is interpolated in log amplitude. Below the
first one there is nothing to interpolate, and a shift down puts the new
fundamental exactly there. Holding the first harmonic's level made it too weak,
so the envelope rises by 6 dB per octave towards 0 Hz instead (at most 20 dB).
On the ground truth that brings the downward envelope error from 2.14 to
2.09 dB, and on the real take a −6 st shift has its fundamental 9.7 dB below the
sung one instead of 12.7. It only matters when the envelope is read below the
first harmonic: shifts down, or formants moved up further than the pitch.

The new fundamental phase is the analysed one scaled by the ratio, so jitter
is kept, and at ratio 1 WHiSP rebuilds its input exactly (max error ≈ 1e-11).
Output length equals input length by construction.

On the [ground-truth benchmark](#ground-truth-benchmark) WHiSP is closest to
the right answer of all methods, up and down; on the
[real-voice retune](#real-voice-retune-benchmark) it has the fewest gross pitch
errors on both targets and, with psola, is closest to the sung take on the sung
target. The ablation table
in the ground-truth section shows which parts earn their keep: phase by harmonic number, the f0
refinement, and the warping (which is what makes the long 8-period window
safe on vibrato). The defaults were chosen from those numbers. Nobody has
listened to it critically yet; these are metrics only.

### Other new algorithms

**Voice-like fundamental** (`voice-source.ts`; whisp and hnm, option
`sourceTilt`, default on). Shifters that keep the formants read each new
harmonic's level from the old envelope. The first harmonic also follows the
glottal source, which goes with the harmonic number, so after an upward shift
it is too strong. Fitted on 292 VocalSet arpeggios (one vowel each, 20 singers),
predicting each note from another: the fundamental's level is two thirds by
number and one third by frequency, minus 0.6 dB per semitone. On singers left
out of the fit that lowers its error from 6.6 to 5.6 dB. On vocadito, which was
not used, the average error at 6 to 13 semitones up goes from −4.6 dB to 0, but the
error per pair of notes stays at 10.6 dB because the vowels differ. On the
ground truth the harmonics' distance going up falls from 2.33 to 2.06 dB
(whisp) and from 2.38 to 2.13 (hnm). Going down the fit found nothing to gain
for the fundamental.

**Warped harmonic contrast** (`contrast.ts`; f0 tracker `'contrast'`). SHS's
candidates, scored by a different question: along its own glide, is the energy
on the candidate's harmonics or between them? Threshold and path costs were
chosen on half of the clips; on the other half:

| | vocadito: RPA / voicing error | PTDB-TUG: RPA / voicing error | ms/s |
|---|---|---|---:|
| shs | 97.7 / 6.5 % | 78.4 / 7.1 % | 5 |
| contrast | 97.9 / 5.6 % | 81.1 / 6.0 % | 23 |

(RPA within 50 cents. PTDB scored with its reference 6 ms earlier than
`bench/corpora/ptdb.ts` places it: four of five trackers agree best there, YIN
at the current place.) On all 24 vocadito clips its voicing error equals
SwiftF0's (5.3 %) at a quarter of the time, with slightly lower RPA (97.8 against 98.1). SHS
stays the default.

**Breath remodulation** (`breath.ts`; `whisp: { residual: 'remodulate' }`).
Breath pulses once per glottal period: in the residual above 1.5 kHz of human
voices the pulsing at f0 has a median depth of 0.34 in speech and 0.2 in
singing, against 0.20 and 0.07–0.12 at an unrelated frequency. The residual
left in place keeps pulsing at the old pitch. Here the noise stays but its
measured pulsing is divided out and put back at the new pitch. On synthetic
breath, 85 % of a moderate pulsing arrives at the new pitch (`'pitch-sync'`:
81 %, `'keep'`: none), with a better spectral match than `'pitch-sync'`. It is
not the default: on perfectly clean synthetic voices, where the residual is
only the model's error, it raises the floor between harmonics (LSD going up
8.9 against 7.4 dB).

Tried and dropped: averaging neighbouring periods on a warped time axis to
split voice from breath before PSOLA. It was no better than plain PSOLA; the
sub-sample grains above came out of that experiment.

## Latency and cost (44.1 kHz, default parameters)

All functions are offline (whole buffer). The algorithmic latency a streaming
port would need, with a frame-local f0 tracker such as YIN (the default SHS,
like ac, decodes a Viterbi path over the whole signal; a streaming port would
need a fixed-lag decoder or YIN):

| Method | Frame / look-ahead | Algorithmic latency |
|---|---|---|
| YIN | W = 25 ms + τmax (60 Hz → 16.7 ms), centred | ≈ 21 ms |
| psola | YIN look-ahead + up to 1.5 periods of grain | ≈ 35–40 ms (f0 ≥ 100 Hz) |
| wsola | N = 30 ms + Δ = 12 ms; resampler 16 zero crossings | ≈ 42 ms |
| pv | N = 2048 (46.4 ms), hop 512 | ≈ 46–58 ms |
| pv-formant | as pv (YIN look-ahead fits inside the frame) | ≈ 46–58 ms |
| lpc | 25 ms LPC frame (12.5 ms look-ahead) + psola | ≈ 50 ms |
| pghi | as pv-formant + one more hop of look-ahead | ≈ 58–70 ms |
| signalsmith | 120 ms block, 30 ms interval (library's input + output latency) | ≈ 120 ms |
| hnm | f0 look-ahead + half a 4-period window + one 5 ms frame | ≈ 45 ms at 100 Hz |
| world | Harvest filters the whole signal at once | not streamable as ported |
| whisp | f0 look-ahead + half an 8-period window + one 5 ms frame (chirp rate) + one 5 ms frame (phase interpolation) | ≈ 70 ms at 100 Hz |

Wall-clock cost: see [Speed](#speed).

## Speed

The hot loops run in small WebAssembly SIMD kernels when the runtime supports
them, with the plain JavaScript loops as the fallback:

- **FFT** (every method): radix-4 transform, in a SIMD kernel from N = 64 up.
- **Dot products**: windowed-sinc interpolation (resampling, WHiSP's warped
  frames), WSOLA's similarity search, PSOLA's mark alignment, LPC's
  autocorrelation and filters.
- **Oscillator bank** (`oscillators.ts`): hnm and whisp sum a frame's harmonics
  as rotating phasors instead of one `cos` per harmonic per sample.
- **Single-bin sums** (Harvest's refinement) and **row sums** (SwiftF0's
  convolutions and matrix products).

The kernels are written in TypeScript (`src/wasm/kernels.ts`) and assembled
into two modules (1.7 and 2.8 KB) at first use by a tiny encoder (`src/wasm/emit.ts`), so
there is no toolchain, no build step and no binary in the repository. They do
the same arithmetic in the same order as the JavaScript loops, without fused
multiply-add, so **both paths give bit-identical output** (checked by
`test/acceleration.test.ts` for every method and tracker, and by
`test/signal-kernels.test.ts` for the kernels). The API stays
synchronous; nothing needs initialising.

`setAcceleration('js' | 'wasm' | 'auto')` picks the path (`auto`, the
default, uses WebAssembly when it works); `getAcceleration()` says which one
is active. Without WebAssembly SIMD, or under a Content-Security-Policy that
blocks WebAssembly (it needs `'wasm-unsafe-eval'`), everything runs in
JavaScript.

ms per second of audio, real-voice fixture, +4 st, Node 22, one core of a
4-core Xeon, median of three interleaved runs (`npm run bench:speed`, `-- --js`
for the JavaScript path):

| Method | before (WebAssembly) | JavaScript | WebAssembly | speed-up |
|---|---:|---:|---:|---:|
| psola | 30 | 25 | 10 | 3.0× |
| wsola | 23 | 22 | 9 | 2.6× |
| pv | 26 | 28 | 19 | 1.4× |
| pv-formant | 51 | 48 | 28 | 1.8× |
| lpc | 57 | 57 | 25 | 2.3× |
| pghi | 69 | 67 | 45 | 1.5× |
| signalsmith | 63 | 66 | 47 | 1.3× |
| hnm | 48 | 55 | 26 | 1.8× |
| world | 284 | 413 | 267 | 1.1× |
| whisp | 113 | 122 | 51 | 2.2× |
| f0 yin | 12 | 18 | 9 | 1.3× |
| f0 swiftf0 | 147 | 422 | 97 | 1.5× |
| f0 ac | 16 | 37 | 16 | 1.0× |
| f0 shs | 19 | 16 | 5 | 3.8× |
| f0 contrast | – | 41 | 23 | – |
| f0 harvest | 94 | 121 | 76 | 1.2× |

psola and lpc now also place grains between samples, which adds about 2 ms/s to
the times above. "Before" is the version that had only the FFT and SwiftF0 kernels, with
WebAssembly on; the speed-up is WebAssembly against WebAssembly. Times move by
±10 % between runs. Besides the kernels: resampling by a whole-number rate
reads its sinc weights from a table per phase; YIN packs two real FFTs in one;
SHS computes its log axis once; WSOLA searches on half-rate copies first and
slides the energy; pghi replaces the heap's top instead of popping and pushing;
WORLD's minimum phase uses real FFTs of half the size. The output is the same
to rounding: at most 3e-8 for lpc, 1.5e-8 for signalsmith and world, and 3e-5 Hz
for SwiftF0's f0 in a +5 st shift of the real take, no difference in the others.

### WORLD

WORLD was mostly copying and allocating around small FFTs, not computing.
An earlier pass fixed that. Per stage, ms per second of audio on the same
fixture, WebAssembly path (measured then, before the table above):

| Stage | before | after | speed-up | output |
|---|---:|---:|---:|---|
| Harvest f0 | 829 | 125 | 6.6× | f0 within 1e-13 relative, same voicing |
| CheapTrick | 56 | 35 | 1.6× | bit-identical |
| D4C | 350 | 129 | 2.7× | within 1e-15 |
| synthesis | 122 | 63 | 1.9× | within 1e-13 (bit-identical before the half-size FFTs above) |
| whole shift | 1402 | 325 | 4.3× | within 1.5e-8, same length |

What changed: the real FFTs WORLD uses run straight from and into WORLD's own
buffers (no split ↔ interleaved copies, no per-call allocations); the FFT
kernel now works on split real/imaginary arrays and does two radix-4
butterflies per SIMD step (about 30 % faster per transform, same results);
Harvest's refinement step computes its window from a cosine table and the few
harmonic bins it needs as direct sums instead of two 65536-point FFTs per
frame; D4C caches its windows and uses a selection instead of a full sort;
CheapTrick and synthesis reuse their buffers and lifters.
`test/world-reference.test.ts` runs a frozen copy of the old code next to the
new one and holds it to the tolerances above.

## Tests

Signals: synthetic /a/ (F1–F3 = 700, 1220, 2600 Hz), 2 s at 44.1 kHz, unvoiced
noise 0.8–1.1 s; f0 = 150 Hz steady and 220 Hz ± 3 % vibrato (5.5 Hz). Shifts
−12, −5, +4, +7, +12 st. Checks: same length, finite, RMS within ×0.5–×2 of
the input (a peak bound would reject WORLD's sharp pulses at −12 st), YIN median f0
over the voiced regions within ±3 % of target; F1 within ±15 % of 700 Hz for
formant-preserving methods while the target f0 ≤ 250 Hz (above that the
harmonics are too sparse around 700 Hz for any envelope estimator, so F1 is
reported as a test diagnostic next to the same estimator run on a signal
synthesised at the target f0). Also: WAV round trips, LPC and WHiSP identity at ratio 1,
WHiSP's output length on short, odd and silent inputs and every WHiSP option,
a 0 → +7 st pitch curve through every method, a constant curve matching the
constant shift, the real-voice retune below (every method within 10 cents
median and 20 % gross pitch error of the melody), every f0 tracker on synthetic
voices (≥ 99 % RPA, < 10 cents median, < 10 % voicing error), the `f0`
option of `pitchShift`, roughness: PSOLA's pitch marks on the real take
change by < 10 % of a period from one period to the next (95th percentile), and
psola and lpc keep the harmonics-to-noise ratio within 3.5 dB of the input at
+5 st on the real take and on noisy synthetic voices (jittery marks cost 4–10 dB),
bit-identical output from the WebAssembly and JavaScript paths for every
method and tracker, and for the options (`test/options.test.ts`): explicit
defaults and the default preset give bit-identical output, every option at
its extremes keeps the length and stays finite, every preset lands within 3 %
of the target f0, `formantShift` 1.25 / 0.8 moves F1 up / down without moving
the pitch, and bad values throw.
`test/time-pitch.test.ts` holds mix and drums to: exact length at 8, 44.1 and
192 kHz; chord notes within 1 cent and 1.5 dB; drum hits within 2 samples of
their place, with a pre-echo below −18 dB; phase between channels within 0.03 rad
and level within 0.2 dB; silence, inputs of 0 to 400 samples, and exact copies
when there is nothing to change.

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
| psola | native | midi | 0.7 | 4.1 | 6.8 | 5.33 | 10.11 |
| wsola | native | midi | 5.1 | 7.7 | 7.7 | 8.04 | 12.58 |
| pv | native | midi | 1.6 | 4.1 | 7.2 | 8.11 | 12.71 |
| pv-formant | native | midi | 2.0 | 4.3 | 7.4 | 7.16 | 11.75 |
| lpc | native | midi | 1.2 | 4.5 | 8.5 | 5.51 | 10.16 |
| pghi | native | midi | 2.0 | 4.4 | 6.8 | 6.47 | 11.23 |
| signalsmith | native | midi | 4.7 | 5.5 | 11.3 | 7.58 | 11.77 |
| hnm | native | midi | 2.8 | 4.2 | 7.3 | 5.27 | 10.11 |
| world | native | midi | 2.5 | 7.0 | 6.9 | 7.03 | 11.40 |
| whisp | native | midi | 2.1 | 3.4 | 8.5 | 5.33 | 10.04 |
| lpc-residual-marks | native | midi | 3.1 | 4.3 | 13.7 | 5.76 | 10.27 |
| psola | native | sung | 7.8 | 9.6 | 9.9 | 4.99 | 9.25 |
| wsola | native | sung | 7.5 | 9.3 | 10.3 | 7.73 | 11.54 |
| pv | native | sung | 7.0 | 7.5 | 9.5 | 7.67 | 11.64 |
| pv-formant | native | sung | 7.2 | 7.4 | 9.8 | 6.38 | 10.44 |
| lpc | native | sung | 7.6 | 9.7 | 12.0 | 5.23 | 9.33 |
| pghi | native | sung | 7.2 | 7.6 | 9.3 | 5.86 | 10.07 |
| signalsmith | native | sung | 6.5 | 9.0 | 11.9 | 7.39 | 11.17 |
| hnm | native | sung | 8.4 | 9.4 | 10.0 | 5.00 | 9.28 |
| world | native | sung | 6.7 | 8.0 | 8.9 | 6.23 | 10.10 |
| whisp | native | sung | 6.6 | 5.8 | 11.0 | 4.94 | 9.15 |
| lpc-residual-marks | native | sung | 8.8 | 9.6 | 15.6 | 5.60 | 9.56 |
| psola | segments | midi | 15.1 | 21.4 | 6.5 | 4.92 | 9.77 |
| wsola | segments | midi | 14.3 | 22.6 | 8.5 | 7.64 | 12.21 |
| pv | segments | midi | 14.8 | 23.4 | 7.5 | 7.61 | 12.40 |
| pv-formant | segments | midi | 14.3 | 23.3 | 7.3 | 6.65 | 11.40 |
| lpc | segments | midi | 15.2 | 20.2 | 8.4 | 5.22 | 9.86 |
| pghi | segments | midi | 14.5 | 23.2 | 6.5 | 5.99 | 10.85 |
| signalsmith | segments | midi | 15.9 | 24.1 | 6.4 | 7.33 | 11.62 |
| hnm | segments | midi | 15.5 | 21.7 | 7.5 | 5.07 | 9.88 |
| world | segments | midi | 17.2 | 24.8 | 6.7 | 6.37 | 10.88 |
| whisp | segments | midi | 13.8 | 22.3 | 8.6 | 4.99 | 9.75 |
| lpc-residual-marks | segments | midi | 16.2 | 20.1 | 13.8 | 5.58 | 10.08 |

The curve comes from the default tracker (SHS), the f0 the shifters follow;
the output f0 is scored with YIN. The formant-preserving methods stay closest
to the sung take's envelope (psola, whisp, hnm and lpc best); wsola and pv
move the formants, as expected. On the MIDI target psola is the most accurate
within notes (0.7 cents, then lpc at 1.2) and whisp has the fewest
gross errors (3.4 %, then hnm, psola and pv). On the sung target (glides,
vibrato) whisp has the fewest gross errors and, with psola, the lowest envelope
and spectral distance; signalsmith is most accurate within notes.
signalsmith and lpc mismatch voicing most often. Segment mode can't follow
pitch drift inside a note, so every method lands around 14–17 cents there.
With YIN as the default (curve and shifters), the MIDI-target errors were
1–4 cents larger and the sung-target ones 1.5–3 cents smaller; the sung
target is itself the YIN track of the sung take, so YIN on both sides agreed
with it more closely. The ground-truth benchmark below, with exact answers,
improves with SHS for every f0-guided method.

```sh
npm run bench:retune -- --out <dir>   # also writes every retuned take as WAV
```

## Ground-truth benchmark

The synthetic voice can be rendered at any pitch with the same pulse shape,
formants, vibrato and noise burst, so here every shift has a right answer: the
same voice synthesised at the target pitch (with fresh noise, so copying the
input's noise sample for sample earns nothing). `bench/ground-truth.ts` scores
every method against it: log-spectral and envelope distance to the right
answer, pitch error, and harmonics-to-noise ratio minus the right answer's
(negative = rougher than it should be). Inputs: 110 Hz steady, 160 Hz and
240 Hz with vibrato, each clean and breathy; shifts −12, −7, −3, +3, +7, +12
st. wsola and pv move formants by design, so their distances are large.

| shifter | shifts | LSD dB | env dB | cents | GPE % | ΔHNR dB |
|---|---|---|---|---|---|---|
| psola | down | 6.95 | 3.02 | 3.1 | 0.0 | -0.7 |
| psola | up | 7.96 | 3.19 | 1.7 | 0.0 | 1.8 |
| wsola | down | 16.23 | 15.22 | 6.2 | 0.0 | 2.6 |
| wsola | up | 17.62 | 13.99 | 5.8 | 0.0 | -2.0 |
| pv | down | 16.93 | 15.97 | 1.5 | 0.0 | 2.1 |
| pv | up | 17.12 | 13.04 | 0.9 | 0.0 | -2.3 |
| pv-formant | down | 7.88 | 3.91 | 1.5 | 0.0 | -1.5 |
| pv-formant | up | 9.15 | 5.26 | 1.0 | 0.0 | 0.2 |
| lpc | down | 6.29 | 2.85 | 3.2 | 0.1 | -0.9 |
| lpc | up | 7.43 | 3.61 | 1.7 | 0.0 | 0.1 |
| pghi | down | 7.49 | 3.48 | 1.0 | 0.1 | -3.5 |
| pghi | up | 9.32 | 5.28 | 1.2 | 0.0 | -4.7 |
| signalsmith | down | 11.06 | 4.68 | 3.0 | 0.0 | -2.1 |
| signalsmith | up | 16.15 | 8.35 | 2.1 | 0.0 | -1.6 |
| hnm | down | 6.55 | 2.29 | 1.8 | 0.0 | -0.8 |
| hnm | up | 7.97 | 3.23 | 1.5 | 0.0 | 1.0 |
| world | down | 8.79 | 2.66 | 1.5 | 0.0 | -0.1 |
| world | up | 10.61 | 4.33 | 0.8 | 0.1 | 0.6 |
| whisp | down | 6.30 | 2.09 | 0.6 | 0.0 | 0.0 |
| whisp | up | 7.37 | 2.80 | 0.9 | 0.1 | -0.3 |

whisp is closest to the right answer in both directions on spectrum and
envelope, with the lowest pitch error going down. The next best are hnm
(6.55 / 2.29 dB down, 7.97 / 3.23 dB up) and lpc (6.29 / 2.85, 7.43 / 3.61).
Against YIN, the previous default tracker, SHS cut the pitch error of psola,
lpc and hnm from 6–9 cents to 1.5–3 cents and lowered their spectral
distances by 0.4–1 dB; pv-formant and pghi are unchanged.

What each part of whisp buys (same benchmark, one option changed from the
defaults, `npm run bench:truth -- --variants`):

| variant | down LSD / env dB | up LSD / env dB | note |
|---|---|---|---|
| whisp (defaults) | 6.30 / 2.09 | 7.37 / 2.80 | |
| phase: 'nearest' (hnm's rule) | 8.42 / 2.88 | 7.45 / 2.82 | phase by harmonic number is the biggest win going down |
| phase: 'source-filter' | 6.34 / 2.09 | 7.39 / 2.79 | the vocal-tract phase correction changes nothing measurable |
| warp: false | 6.68 / 2.37 | 9.04 / 3.95 | without warping, 8-period windows smear vibrato and some upward shifts land on the wrong pitch (8.9 % gross errors) |
| refineF0: false | 6.49 / 2.15 | 8.05 / 3.28 | f0 refinement matters most going up |
| periods: 4 | 6.47 / 2.23 | 7.34 / 2.90 | |
| residual: 'pitch-sync' | 6.36 / 2.14 | 7.31 / 2.92 | |
| residual: 'remodulate' | 7.11 / 2.26 | 8.86 / 3.38 | [breath remodulation](#other-new-algorithms) |
| sourceTilt: false | 6.30 / 2.09 | 7.38 / 2.85 | harmonic distance going up 2.33 instead of 2.06 dB |

Tried and left out, because they did not lower these scores: fusing the
envelopes of neighbouring frames across a vibrato (5.59 → 5.34 dB at best on held-out
harmonics of the real take, worse with most settings), a spline envelope,
shorter windows for the high harmonics, and analysing the residual a second time.

```sh
npm run bench:truth                      # all methods
npm run bench:truth -- --variants --by-voice
```

## Benchmark

`bench/run.ts` runs every shifter (every voice method at its defaults) on every clip
of every corpus at every shift, in parallel worker threads, and scores the
output: exact length, f0 accuracy (median |cents| against the input f0 × ratio,
or against the reference f0 × ratio where the corpus has one; gross pitch
error > 50 cents; V/UV error), cepstral-envelope distance (formant
preservation), ΔHNR (output minus input harmonics-to-noise ratio: roughness),
round-trip log-spectral distance and SI-SDR, and ms per second of audio. f0 is
measured over 40–2000 Hz.

```sh
npm run bench:fetch -- all        # once: download + prepare the corpora (idempotent)
npm run bench:suite               # all corpora, methods, shifts -12,-7,-4,4,7,12 → .scratch/bench/
npm run bench:suite -- --corpora ptdb,vocadito --methods psola,whisp --shifts -7,7 --limit 8 --jobs 8
npm run bench:suite -- --no-roundtrip          # skip the shift-back pass (about half the time)
npm run bench:suite -- --baseline default      # also save the medians to bench/baselines/default.json
npm run bench:suite -- --compare default       # Δ vs that baseline, regressions flagged
npm run bench:suite -- --mos                   # also UTMOS of every output (weights: bench/utmos/fetch.ts)
npm run bench:suite -- --resume                # continue a stopped run (same flags as the stopped one)
npm run bench:suite -- --corpora <folder of .wav> --external external.json
npm run bench                                  # synthetic + fixture clips only, no download
```

Each run writes `results.json` (every measurement), `results.csv` and
`report.md` to `--out` (default `.scratch/bench`). The report has, per corpus,
a table per method (medians over clips and shifts) and a per-shift table, and
explains each column and which direction is better. `--baseline <name>` saves
the per-corpus, per-method medians (numbers only) to
`bench/baselines/<name>.json`; `--compare <name>` adds `value (Δ)` cells and
flags every change worse than the metric's tolerance (2 cents, 2 points of
GPE / V/UV, 0.3 dB LSD, 1 dB ΔHNR / SI-SDR, +25 % ms/s). The full default run
(102 clips × 10 methods × 6 shifts, round trips on) takes 16 min with
`--device cpu` and 15 workers on an 8-core / 16-thread Ryzen 7 5700X (on the
GPU: below); `bench/baselines/default.json`
holds its medians.

Every finished task (one clip × one method, all shifts) is appended to
`progress.jsonl` in the output folder as it completes, so a run can be
stopped at any time (Ctrl-C) and continued with `--resume` and the same
flags; only the tasks in flight are redone, and a resume with other settings
is refused. Progress (tasks done, share of the estimated work, elapsed, time
left) prints every 15 s, and `run.log` keeps it with one line per finished
task and every error. `--mos` adds UTMOS (UTMOS22 strong, ported to
TypeScript in `bench/utmos/`, within 0.0004 of the PyTorch model) and ΔUTMOS
(output minus input) columns; it costs about 0.7 s per second of audio per
output and about 0.5 GB of memory per worker. UTMOS was trained on English
speech, so on singing read the Δ, not the absolute score. ΔUTMOS can only
separate methods where the input itself scores well; the report prints each
corpus's input UTMOS. vocalset's is about 1.4, so every method loses nothing
there.

### On the GPU (default)

`--device gpu` (the default) runs the scoring and most shifters on the GPU
through ONNX Runtime with DirectML (`onnxruntime-node`, a dev dependency
whose Windows build includes DirectML); `--device cpu` runs everything in
the library's TypeScript. There is no automatic switch: without DirectML,
or without the graphs below, a GPU run stops with an error naming the
missing piece.

On the GPU, the bench runs:

- the analysis of every output: YIN f0, HNR, envelope and log-spectral
  distance, SHS tracking for the shift back, and the UTMOS encoder (the
  UTMOS head runs on each worker's CPU);
- `world` (Harvest, CheapTrick, D4C and synthesis), `pv`, `pv-formant`,
  `pghi`, `whisp`, `hnm`, `wsola` (the chain of segment choices, each the
  best match for the previous one, on the CPU; the overlap-add and
  resampler on the GPU), `psola` (pitch marks and grain layout, a chain
  from mark to mark, on the CPU; the overlap-add on the GPU) and `lpc`
  (the inverse filter and the residual's overlap-add on the GPU; the
  all-pole models, which float32 moves by up to −25 dB at sharp formants,
  and the synthesis filter, a recursion from sample to sample, on the CPU)
  and `signalsmith` (the spectra, peaks, band map, formant envelope and the
  prediction's inputs, and the synthesis, on the GPU; the phase prediction,
  a chain from band to band and from block to block, on the CPU).

Each graph is the float32 transcription of the library's code, and a check
script per part compares the two on real clips. Signalsmith's own output
moves by as much as −12 dB when its input moves by float32's resolution,
so its check compares spectra against that spread instead of waveforms.

The graphs are built locally (`.scratch/models/`, not in the repository), in
this order, with a Python that has `torch`, `onnx`, `onnxruntime`, `numpy`
and `onnxconverter-common`:

```sh
node --experimental-strip-types --no-warnings bench/gpu/tables.ts   # the library's tables, per sample rate
python -B bench/gpu/graphs.py            # YIN/HNR, envelope, log-spectral distance, SHS
python -B bench/gpu/world_graphs.py      # WORLD analysis and synthesis
python -B bench/gpu/harvest_graphs.py    # Harvest
python -B bench/gpu/pv_graphs.py         # pv, pv-formant
python -B bench/gpu/pghi_graphs.py       # pghi
python -B bench/gpu/wsola_graphs.py      # wsola
python -B bench/gpu/psola_graphs.py      # psola, lpc's residual
python -B bench/gpu/lpc_graphs.py        # lpc
python -B bench/gpu/signalsmith_graphs.py   # signalsmith
python -B bench/gpu/harmonic_graphs.py   # whisp, hnm
python -B bench/utmos/export_onnx.py     # UTMOS encoder + head; needs .scratch/SpeechMOS and bench/utmos/fetch.ts
```

| Part | Script |
|---|---|
| analysis | `bench/gpu/check.ts` |
| SHS tracking | `bench/gpu/check-shs.ts` |
| WORLD | `bench/gpu/check-world.ts` |
| Harvest | `bench/gpu/check-harvest.ts` |
| pv, pv-formant, pghi | `bench/gpu/check-pv.ts` |
| whisp and hnm | `bench/gpu/check-harmonic.ts` |
| wsola | `bench/gpu/check-wsola.ts` |
| psola | `bench/gpu/check-psola.ts` |
| lpc | `bench/gpu/check-lpc.ts` |
| signalsmith | `bench/gpu/check-signalsmith.ts` |
| UTMOS | `bench/utmos/gpu-check.ts` |

Run each script with `node --experimental-strip-types --no-warnings`.

The graphs have fixed shapes: clips up to 6 s, shift ratios from 0.5 to 2.
A run takes one sample rate at a time, and within it the tasks go method by
method. A method's sessions are released once no task needs them, and all
sessions before the next rate, so they fit a 12 GB card (about 7 GB at most).
The GPU runs one graph at a time, so a run takes about as long as the GPU is
busy. The end of `run.log` gives the GPU time per graph. The full default
run with `--mos` takes about 10 min on an RTX 3060 with a Ryzen 7 5700X.

### Corpora

`npm run bench:fetch -- <corpus|all>` reads each archive's ZIP central
directory with HTTP range requests and downloads only the chosen members
(checked against the directory's sizes and CRC-32), so the whole cache is
≈ 180 MB instead of ≈ 18 GB of archives. The cache is `.scratch/datasets/<corpus>`
(`--cache <dir>` or `KOBUSHI_DATASETS` to move it); never commit it.

| corpus | content | licence | archive | subset |
|---|---|---|---|---|
| `ptdb` | PTDB-TUG: read English, 10 F + 10 M, 48 kHz, laryngograph reference f0 (RAPT) | ODbL 1.0 / DbCL 1.0 | 4.2 GB zip | 24 utterances, every speaker |
| `vctk` | CSTR VCTK 0.92: read English, 110 speakers, 48 kHz FLAC (mic2) | CC BY 4.0 | 11.7 GB zip | 24 speakers, 12 F + 12 M, one utterance each |
| `vocalset` | VocalSet: 20 trained singers, 17 techniques, 44.1 kHz | CC BY 4.0 | 2.1 GB zip (v1.1 layout) | 24 recordings, 20 singers, 12 pitched modal techniques × 2 |
| `vocadito` | vocadito: 40 solo singing tracks, 29 singers, 44.1 kHz, annotated f0 | CC BY 4.0 | 58 MB zip | 24 tracks, 24 singers |
| `synthetic` | `synthVoice` vowels, exact f0 | – | – | 4 clips, 2 s |
| `teto` | `test/fixtures/teto-apple` flat and sung takes | see the fixture | – | 2 clips |

Subset rules (`bench/corpora/prepare.ts`): selection is seeded and depends
only on the archive listing; speakers / singers are shuffled per sex and
interleaved F, M, F, M, … so any `--limit` prefix stays balanced; each clip is
the ≤ 6 s window with the most voiced frames (reference f0 where there is one,
else YIN), 10 ms fades, peak-normalised to −6 dBFS, mono, at the corpus's
native rate (no resampling). PTDB-TUG's reference is re-aligned by the 27 ms
offset measured between RAPT frames and the microphone. Reference f0 is used
for `ptdb`, `vocadito` and `synthetic`.

Citations: Pirker, Wohlmayr, Petrik & Pernkopf, "A Pitch Tracking Corpus with
Evaluation on Multipitch Tracking Scenario", Interspeech 2011. Yamagishi,
Veaux & MacDonald, "CSTR VCTK Corpus (version 0.92)", University of Edinburgh,
2019, doi:10.7488/ds/2645. Wilkins, Seetharaman, Wahl & Pardo, "VocalSet: A
Singing Voice Dataset", ISMIR 2018, doi:10.5281/zenodo.1442513. Bittner,
Pasalo, Bosch, Meseguer-Brocal & Rubinstein, "vocadito: A dataset of solo
vocals with f0, note, and lyric annotations", arXiv:2110.05580, 2021.

`--corpora` also takes folders of WAV files (each a corpus named after the
folder, files cropped to 6 s). `external.json` adds any command-line shifter
that reads and writes WAV, with placeholders `{in}`, `{out}`, `{st}`,
`{ratio}`, `{sr}`:

```json
[{"id": "rubberband-r3", "command": ["rubberband", "-3", "-F", "-p", "{st}", "{in}", "{out}"],
  "license": "GPL-2.0+", "preservesFormants": true}]
```

## Known limitations

* Offline API only; no streaming/real-time class yet (latencies above are what a port would need).
* Mono only, except `timePitch` (mix, drums).
* mix: partials closer than about 35 Hz are not told apart by the default 85 ms
  frame; `plucked` and `sustained` handle the 31 Hz of a low B. An attack that
  is not found is blurred. lead is for single notes: its short frame blends chords.
* drums: rough on chords; a shift moves the whole timbre of the drum.
* PSOLA/LPC depend on the f0 track: octave errors or voicing mistakes become audible
  glitches; pitch marks are peak-picked (then regularised), not true
  glottal-closure instants.
  Large downward shifts leave gaps between grains (formant ringing truncated),
  the classic PSOLA "buzzy" sound at −12 st.
* WSOLA and plain PV move formants by design. The PV smears transients
  (46 ms frames) and can sound phasey on breathy voice despite phase locking.
* All resampling-based methods lose the band above Nyquist·r when shifting down.
* pv-formant: the harmonic envelope needs a reliable f0; breathy or
  inharmonic voiced frames get a rougher envelope. The +40 dB gain clamp
  limits how much weak high harmonics can be lifted on large downward shifts.
* LPC uses order 16 and pre-emphasis 0.97. More poles follow the envelope of
  high singing more closely, but lock onto its single harmonics and break the
  pitch; strongly nasal or high-pitched voices are modelled less well.
* hnm: harmonics are measured one by one (not jointly), so closely spaced
  harmonics of low voices leak into each other; the noise residual keeps any
  harmonic energy the analysis missed at the original pitch.
* whisp: relies on the f0 track like hnm; the 8-period window (≈ 73 ms at
  110 Hz) blurs fast changes in a low voice; tuned on synthetic voices and one
  real take. The first harmonic's level follows the voice source more than the
  vocal tract: against the real take's sung version it comes out about 11 dB too
  strong at +6 st and 10 dB too weak at −6 st. `sourceTilt` corrects upward
  shifts by what human singers do on average, which is less than that.
* world is about 0.27 s per second of audio; signalsmith's 120 ms blocks smear
  fast pitch changes.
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
* M. Puckette, "Phase-locked vocoder," *Proc. IEEE WASPAA* 1995.
* A. Röbel, "A new approach to transient processing in the phase vocoder," *Proc. DAFx* 2003.
* C. Duxbury, M. Davies, M. Sandler, "Improved time-scaling of musical audio using phase locking at transients," *AES 112th Convention*, 2002.
* J. Bonada, "Automatic technique in frequency domain for near-lossless time-scale modification of audio," *Proc. ICMC* 2000.
* J. Driedger, M. Müller, S. Ewert, "Improving time-scale modification of music signals using harmonic-percussive separation," *IEEE Signal Process. Lett.* 21(1):105–109, 2014.
* D. FitzGerald, "Harmonic/percussive separation using median filtering," *Proc. DAFx* 2010.
* S. Dixon, "Onset detection revisited," *Proc. DAFx* 2006, pp. 133–137.
* S. Böck, G. Widmer, "Maximum filter vibrato suppression for onset detection," *Proc. DAFx* 2013.
* M. Fink, M. Holters, U. Zölzer, "Signal-matched power-complementary cross-fading and dry-wet mixing," *Proc. DAFx* 2016.
* A. M. Noll, "Cepstrum pitch determination," *J. Acoust. Soc. Am.* 41(2):293–309, 1967.
* S. Imai, Y. Abe, "Spectral envelope extraction by improved cepstral method," *Trans. IECE Japan* J62-A(4):217–223, 1979 (in Japanese).
* T. Galas, X. Rodet, "An improved cepstral method for deconvolution of source-filter systems with discrete spectra: application to musical sound signals," *Proc. ICMC* 1990.
* A. Röbel, X. Rodet, "Efficient spectral envelope estimation and its application to pitch shifting and envelope preservation," *Proc. DAFx* 2005.
* B. S. Atal, S. L. Hanauer, "Speech analysis and synthesis by linear prediction of the speech wave," *J. Acoust. Soc. Am.* 50(2B):637–655, 1971.
* J. Makhoul, "Linear prediction: a tutorial review," *Proc. IEEE* 63(4):561–580, 1975.
* J. O. Smith, P. Gossett, "A flexible sampling-rate conversion method," *Proc. IEEE ICASSP* 1984, pp. 112–115.
* J. F. Kaiser, "Nonrecursive digital filter design using the I0-sinh window function," *Proc. IEEE ISCAS* 1974, pp. 20–23.
* A. E. Rosenberg, "Effect of glottal pulse shape on the quality of natural vowels," *J. Acoust. Soc. Am.* 49(2B):583–590, 1971.
* D. H. Klatt, "Software for a cascade/parallel formant synthesizer," *J. Acoust. Soc. Am.* 67(3):971–995, 1980.
* Z. Průša, N. Holighaus, "Phase vocoder done right," *Proc. EUSIPCO* 2017, pp. 976–980 (arXiv:2202.07382).
* Z. Průša, P. Balazs, P. L. Søndergaard, "A noniterative method for reconstruction of phase from STFT magnitude," *IEEE/ACM Trans. ASLP* 25(5):1154–1164, 2017.
* Y. Stylianou, "Applying the harmonic plus noise model in concatenative speech synthesis," *IEEE Trans. Speech Audio Process.* 9(1):21–29, 2001.
* R. J. McAulay, T. F. Quatieri, "Speech analysis/synthesis based on a sinusoidal representation," *IEEE Trans. ASSP* 34(4):744–754, 1986.
* M. Morise, "CheapTrick, a spectral envelope estimator for high-quality speech synthesis," *Speech Communication* 67:1–7, 2015.
* M. Morise, "D4C, a band-aperiodicity estimator for high-quality speech synthesis," *Speech Communication* 84:57–65, 2016.
* M. Morise, "Harvest: A high-performance fundamental frequency estimator from speech signals," *Proc. Interspeech* 2017, pp. 2321–2325.
* M. Morise, F. Yokomori, K. Ozawa, "WORLD: a vocoder-based high-quality speech synthesis system for real-time applications," *IEICE Trans. Inf. Syst.* E99-D(7):1877–1884, 2016.
* L. Weruaga, M. Képesi, "The fan-chirp transform for non-stationary harmonic signals," *Signal Processing* 87(6):1504–1522, 2007.
* Y. Pantazis, O. Rosec, Y. Stylianou, "Adaptive AM–FM signal decomposition with application to speech analysis," *IEEE Trans. ASLP* 19(2):290–300, 2011.
* I. Saratxaga, I. Hernaez, D. Erro, E. Navas, J. Sanchez, "Simple representation of signal phase for harmonic speech models," *Electronics Letters* 45(7):381–383, 2009.
* G. Degottex, D. Erro, "A uniform phase representation for the harmonic model in speech synthesis applications," *EURASIP J. Audio, Speech, and Music Processing* 2014:38.
* A. V. Oppenheim, R. W. Schafer, *Discrete-Time Signal Processing*, 3rd ed., Pearson, 2010 (ch. 13, cepstrum and minimum phase).
* L. Nieradzik, SwiftF0, https://github.com/lars76/swift-f0, 2025.
* AstraF0, https://github.com/KdaiP/AstraF0, 2026.
* AstraF0_Light, https://github.com/KdaiP/AstraF0_light, 2027.
* P. Aznar, "HSPE: Fast, noise-robust harmonic–spectral pitch estimation," https://github.com/IAHispano/HSPE, 2026.
* Y. Luo, R. Zhang, L.-C. Liu, T. Li, H. Liu, "FCPE: A fast context-based pitch estimation model," arXiv:2509.15140, 2025.
* J. Kong, J. Kim, J. Bae, "HiFi-GAN: Generative adversarial networks for efficient and high fidelity speech synthesis," *NeurIPS* 2020 (arXiv:2010.05646).
* R. Yoneyama, Y.-C. Wu, T. Toda, "Source-Filter HiFi-GAN: Fast and pitch controllable high-fidelity neural vocoder," *Proc. IEEE ICASSP* 2023 (arXiv:2210.15533).
* K. Tokuda, T. Kobayashi, T. Masuko, S. Imai, "Mel-generalized cepstral analysis: a unified approach to speech spectral estimation," *Proc. ICSLP* 1994.
* M. Slaney, "Auditory Toolbox, version 2," Interval Research Corp., Tech. Rep. 1998-010.
* P. Boersma, "Accurate short-term analysis of the fundamental frequency and the harmonics-to-noise ratio of a sampled sound," *IFA Proceedings* 17:97–110, 1993.
* D. J. Hermes, "Measurement of pitch by subharmonic summation," *J. Acoust. Soc. Am.* 83(1):257–264, 1988.
* R. M. Bittner, K. Pasalo, J. J. Bosch, G. Meseguer-Brocal, D. Rubinstein, "vocadito: A dataset of solo vocals with f0, note, and lyric annotations," 2021.

## License

MIT. Most algorithms are independent implementations from the published papers
above. WORLD (BSD-3), Signalsmith Stretch (MIT) and the SwiftF0 model (MIT) are
ported or embedded under their licences; see `THIRD_PARTY_NOTICES.md`.
