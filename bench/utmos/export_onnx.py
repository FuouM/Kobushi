"""export_onnx.py - UTMOS22 strong as two ONNX files, for bench/utmos/gpu.ts.

    git clone --depth 1 --branch v1.2.0 https://github.com/tarepan/SpeechMOS .scratch/SpeechMOS
    <python> bench/utmos/export_onnx.py [--speechmos .scratch/SpeechMOS] [--model .scratch/models/utmos22]

Needs torch, onnx, onnxruntime and onnxconverter-common. Builds SpeechMOS `UTMOS22Strong` from the
local clone (no torch.hub, no download) and loads the weights the TypeScript
port uses (weights.bin + manifest.json from bench/utmos/fetch.ts), so both
score with the same numbers. Writes into --model:

  utmos22.encoder.onnx  wave16 (B, N) float32 at 16 kHz -> ssl (B, T, 768):
                        the wav2vec2 feature encoder and transformer
  utmos22.encoder.fp16.onnx  the same encoder computing in half precision
                        (float32 in and out): what the GPU runs, in about
                        half the time. bench/utmos/gpu-check.ts measures its
                        scores against the TypeScript model on real clips.
  utmos22.head.onnx     ssl (B, T, 768) -> score (B,): embeddings, BLSTM,
                        projection, mean over frames, x 2 + 3

A batch holds signals of one length (nothing is padded or masked), so each
row scores as it would alone; check 4 measures that.

Two files because the recurrent part belongs on the CPU (DirectML's
recurrent kernels are slow to set up and fail on long sequences) while the
encoder is what a GPU speeds up.

The encoder leaves out wav2vec2's padding of the frame count to an even
number. It is a Python branch on the length, which tracing would freeze to
whichever way the example input went; the padded frame is masked as a key
and dropped from the output, so it does not change the result. The script
checks that claim, and the exported files, before it reports success:

  1. encoder without padding vs SpeechMOS's own wav2vec2, odd and even T
  2. ONNX (onnxruntime, CPU) vs PyTorch, at lengths other than the traced one
  3. the two-file score vs SpeechMOS `model(wave, 16000)`

Exits non-zero if any check is over its tolerance. Opset 17, TorchScript
exporter (dynamo=False).
"""

import argparse
import json
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto
from onnxconverter_common import float16
from torch import nn

SSL_TOLERANCE = 1e-3  # max |difference| of ssl activations (their range is about +-10)
SCORE_TOLERANCE = 1e-3  # MOS


def load_weights(model: nn.Module, model_dir: str) -> None:
    """weights.bin -> model. pos_conv is stored as its effective kernel, so weight norm is removed first."""
    with open(os.path.join(model_dir, "manifest.json"), encoding="ascii") as f:
        manifest = json.load(f)
    blob = np.fromfile(os.path.join(model_dir, "weights.bin"), dtype="<f4")
    nn.utils.remove_weight_norm(model.wav2vec2.encoder.pos_conv[0])
    state = {}
    for t in manifest["tensors"]:
        n = int(np.prod(t["shape"])) if t["shape"] else 1
        start = t["offset"] // 4
        state[t["name"]] = torch.from_numpy(blob[start:start + n].reshape(t["shape"]).copy())
    missing, unexpected = model.load_state_dict(state, strict=False)
    # mask_emb is unused at inference and not exported.
    missing = [k for k in missing if k != "wav2vec2.mask_emb"]
    if missing or unexpected:
        raise SystemExit("weights do not match the model: missing %s, unexpected %s" % (missing, unexpected))


class Encoder(nn.Module):
    """wav2vec2 without the pad-to-even step (see the module docstring)."""

    def __init__(self, w2v: nn.Module):
        super().__init__()
        self.w2v = w2v

    def forward(self, wave16: torch.Tensor) -> torch.Tensor:
        w = self.w2v
        x = w.feature_extractor(wave16).transpose(1, 2)
        x = w.post_extract_proj(w.layer_norm(x))
        enc = w.encoder
        x = enc.layer_norm(x + enc.pos_conv(x.transpose(1, 2)).transpose(1, 2))
        x = x.transpose(0, 1)
        for layer in enc.layers:
            x = layer(x, None)
        return x.transpose(0, 1)


class Head(nn.Module):
    """Everything after wav2vec2 in UTMOS22Strong.forward."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.m = model

    def forward(self, ssl: torch.Tensor) -> torch.Tensor:
        m = self.m
        rows, frames = ssl.size(0), ssl.size(1)
        cat = torch.cat([ssl, m.domain_emb.unsqueeze(1).expand(rows, frames, -1), m.judge_emb.unsqueeze(1).expand(rows, frames, -1)], dim=2)
        score = m.projection(m.blstm(cat)[0])
        return score.mean(dim=1).squeeze(1) * 2 + 3


def half_precision(path: str) -> onnx.ModelProto:
    """The model at `path` with float16 inside and its float32 inputs and outputs kept."""
    model = float16.convert_float_to_float16(onnx.load(path), keep_io_types=True)
    # The converter retypes a Cast's output and leaves its `to` at float32; the casts it adds at the edges stay.
    edges = {v.name for v in list(model.graph.input) + list(model.graph.output)}
    for node in model.graph.node:
        if node.op_type != "Cast" or (set(node.input) | set(node.output)) & edges:
            continue
        for attr in node.attribute:
            if attr.name == "to" and attr.i == TensorProto.FLOAT:
                attr.i = TensorProto.FLOAT16
    return model


def wave(samples: int, seed: int) -> torch.Tensor:
    """A voice-like test signal: decaying harmonics with vibrato, plus noise."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(samples) / 16000
    f0 = 140 + 60 * seed + 8 * torch.sin(2 * torch.pi * 5.5 * t)
    phase = 2 * torch.pi * torch.cumsum(f0, 0) / 16000
    x = sum(torch.sin(k * phase) / k for k in range(1, 12))
    return (0.1 * x + 0.01 * torch.randn(samples, generator=g)).unsqueeze(0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--speechmos", default=os.path.join(".scratch", "SpeechMOS"))
    ap.add_argument("--model", default=os.path.join(".scratch", "models", "utmos22"))
    args = ap.parse_args()

    sys.path.insert(0, os.path.abspath(args.speechmos))
    from speechmos.utmos22.strong.model import UTMOS22Strong  # pylint: disable=import-outside-toplevel

    torch.set_grad_enabled(False)
    model = UTMOS22Strong()
    load_weights(model, args.model)
    model.eval()
    encoder = Encoder(model.wav2vec2).eval()
    head = Head(model).eval()

    # Lengths chosen for odd and even frame counts, none equal to the traced one.
    lengths = [16000 * 2 + 37, 16000 * 3 + 400, 16000 * 5 + 123, 16000 * 6]
    waves = [wave(n, i) for i, n in enumerate(lengths)]
    failed = False

    print("1. encoder without padding vs SpeechMOS wav2vec2")
    for w in waves:
        ref = model.wav2vec2(w)
        d = float((encoder(w) - ref).abs().max())
        parity = "odd" if ref.size(1) % 2 else "even"
        print("   %6d samples, T = %3d (%s): max |diff| %.2e" % (w.size(1), ref.size(1), parity, d))
        failed |= d > SSL_TOLERANCE
    if len({model.wav2vec2(w).size(1) % 2 for w in waves}) != 2:
        raise SystemExit("test lengths must cover odd and even frame counts")

    enc_path = os.path.join(args.model, "utmos22.encoder.onnx")
    head_path = os.path.join(args.model, "utmos22.head.onnx")
    traced = wave(16000 * 4 + 91, 9)
    torch.onnx.export(encoder, traced, enc_path, input_names=["wave16"], output_names=["ssl"],
                      dynamic_axes={"wave16": {0: "rows", 1: "samples"}, "ssl": {0: "rows", 1: "frames"}},
                      opset_version=17, do_constant_folding=True, dynamo=False)
    torch.onnx.export(head, encoder(traced), head_path, input_names=["ssl"], output_names=["score"],
                      dynamic_axes={"ssl": {0: "rows", 1: "frames"}, "score": {0: "rows"}},
                      opset_version=17, do_constant_folding=True, dynamo=False)

    enc_sess = ort.InferenceSession(enc_path, providers=["CPUExecutionProvider"])
    head_sess = ort.InferenceSession(head_path, providers=["CPUExecutionProvider"])

    print("2. ONNX (CPU) vs PyTorch encoder; 3. two-file score vs SpeechMOS model(wave, 16000)")
    for w in waves:
        ssl = enc_sess.run(None, {"wave16": w.numpy()})[0]
        d = float(np.abs(ssl - encoder(w).numpy()).max())
        score = float(head_sess.run(None, {"ssl": ssl})[0][0])
        ref = float(model(w, 16000)[0])
        print("   %6d samples: ssl max |diff| %.2e   score %.4f vs %.4f (|diff| %.1e)" % (w.size(1), d, score, ref, abs(score - ref)))
        failed |= d > SSL_TOLERANCE or abs(score - ref) > SCORE_TOLERANCE

    print("4. three signals as one batch vs one at a time")
    n = 16000 * 3 + 211
    batch = torch.cat([wave(n, i) for i in range(3)]).numpy()
    together = head_sess.run(None, {"ssl": enc_sess.run(None, {"wave16": batch})[0]})[0]
    for i in range(3):
        alone = float(head_sess.run(None, {"ssl": enc_sess.run(None, {"wave16": batch[i:i + 1]})[0]})[0][0])
        print("   row %d: %.4f vs %.4f (|diff| %.1e)" % (i, float(together[i]), alone, abs(float(together[i]) - alone)))
        failed |= abs(float(together[i]) - alone) > SCORE_TOLERANCE

    if failed:
        raise SystemExit("FAILED: a check is over its tolerance (ssl %g, score %g)" % (SSL_TOLERANCE, SCORE_TOLERANCE))
    half_path = os.path.join(args.model, "utmos22.encoder.fp16.onnx")
    onnx.save(half_precision(enc_path), half_path)
    for p in (enc_path, half_path, head_path):
        print("wrote %s (%.1f MB)" % (p, os.path.getsize(p) / 1e6))
    print("all checks within tolerance (ssl %g, score %g MOS)" % (SSL_TOLERANCE, SCORE_TOLERANCE))


if __name__ == "__main__":
    main()
