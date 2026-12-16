"""export.py - write the UTMOS22 strong learner weights for the TypeScript port.

    <python> bench/utmos/export.py [--out .scratch/models/utmos22]

Needs torch and torchaudio. Loads `utmos22_strong` from SpeechMOS v1.2.0
through torch.hub (github.com/tarepan/SpeechMOS, MIT; the weights derive from
sarulab-speech/UTMOS22, MIT) and writes two files into --out:

  weights.bin    every tensor as little-endian float32, row-major (PyTorch's
                 own layout), concatenated in manifest order, no padding
  manifest.json  {"format": "utmos22-strong-f32", "source": ...,
                  "tensors": [{"name", "shape", "offset"}]}
                 offset = byte offset of the tensor in weights.bin

Names are the PyTorch state_dict keys, with two changes: the weight-normed
positional convolution is stored as its effective kernel
`wav2vec2.encoder.pos_conv.0.weight` (g * v / ||v||, norm over all but dim 2)
instead of weight_g / weight_v, and the unused `wav2vec2.mask_emb` is dropped.
"""

import argparse
import json
import os

import torch

SOURCE = "tarepan/SpeechMOS:v1.2.0 utmos22_strong"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(".scratch", "models", "utmos22"))
    args = ap.parse_args()

    model = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True)
    sd = model.state_dict()
    pos = "wav2vec2.encoder.pos_conv.0."
    tensors = {}
    for name, t in sd.items():
        if name in (pos + "weight_g", pos + "weight_v", "wav2vec2.mask_emb"):
            continue
        tensors[name] = t
    tensors[pos + "weight"] = torch._weight_norm(sd[pos + "weight_v"], sd[pos + "weight_g"], 2)

    os.makedirs(args.out, exist_ok=True)
    entries = []
    offset = 0
    with open(os.path.join(args.out, "weights.bin"), "wb") as f:
        for name, t in tensors.items():
            data = t.detach().to(torch.float32).contiguous().numpy().astype("<f4").tobytes()
            entries.append({"name": name, "shape": list(t.shape), "offset": offset})
            f.write(data)
            offset += len(data)
    manifest = {"format": "utmos22-strong-f32", "source": SOURCE, "tensors": entries}
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="ascii") as f:
        json.dump(manifest, f, indent=1)
    print("wrote %d tensors, %d bytes to %s" % (len(entries), offset, args.out))


if __name__ == "__main__":
    main()
