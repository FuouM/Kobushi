"""reference.py - PyTorch reference scores and activations for bench/utmos/check.ts.

    <python> bench/utmos/reference.py --out .scratch/utmos/ref a.wav b.wav ...

Needs torch, torchaudio and soundfile. Scores each WAV (mixed to mono) with
SpeechMOS `utmos22_strong` on the CPU in float32 and writes into --out:

  reference.json   {"files": [{"wav", "sampleRate", "seconds", "score",
                    "activations": {name: shape}}]}
  <stem>.<name>.f32  little-endian float32 activations, row-major:
                   wave16   (T16,)           input after resampling to 16 kHz
                   conv     (frames, 512)    feature encoder output
                   ssl      (frames, 768)    wav2vec2 transformer output
                   frame    (frames,)        per-frame projection output
"""

import argparse
import json
import os

import numpy as np
import soundfile as sf
import torch
import torchaudio


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("wavs", nargs="+")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
    acts = {}

    def keep(name, f=lambda o: o):
        def hook(_m, _i, o):
            acts[name] = f(o)
        return hook

    w2v = model.wav2vec2
    w2v.feature_extractor.register_forward_hook(keep("conv", lambda o: o[0].transpose(0, 1)))
    w2v.register_forward_hook(keep("ssl", lambda o: o[0]))
    model.projection.register_forward_hook(keep("frame", lambda o: o[0, :, 0]))

    os.makedirs(args.out, exist_ok=True)
    files = []
    for path in args.wavs:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
        wave = torch.from_numpy(np.ascontiguousarray(data.mean(axis=1))).unsqueeze(0)
        acts.clear()
        acts["wave16"] = torchaudio.functional.resample(wave, orig_freq=sr, new_freq=16000)[0]
        score = float(model(wave, sr)[0])
        stem = os.path.splitext(os.path.basename(path))[0]
        shapes = {}
        for name, t in acts.items():
            arr = t.detach().contiguous().numpy().astype("<f4")
            arr.tofile(os.path.join(args.out, "%s.%s.f32" % (stem, name)))
            shapes[name] = list(arr.shape)
        files.append({"wav": os.path.abspath(path), "sampleRate": sr, "seconds": data.shape[0] / sr,
                      "score": score, "activations": shapes})
        print("%-40s %.4f" % (stem, score))
    with open(os.path.join(args.out, "reference.json"), "w", encoding="ascii") as f:
        json.dump({"files": files}, f, indent=1)


if __name__ == "__main__":
    main()
