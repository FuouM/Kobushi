"""export_onnx.py - UTMOS22 strong as two ONNX files, for bench/utmos/gpu.ts.

    git clone --depth 1 --branch v1.2.0 https://github.com/tarepan/SpeechMOS .scratch/SpeechMOS
    <python> bench/utmos/export_onnx.py [--speechmos .scratch/SpeechMOS] [--model .scratch/models/utmos22]

Needs torch, onnx, onnxruntime and onnxconverter-common. Builds SpeechMOS `UTMOS22Strong` from the
local clone (no torch.hub, no download) and loads the weights the TypeScript
port uses (weights.bin + manifest.json from bench/utmos/fetch.ts), so both
score with the same numbers. Writes into --model:

  utmos22.encoder.onnx  wave16 (rows, samples) float32 at 16 kHz, lengths
                        (rows,) int64 -> ssl (rows, T, 768): the wav2vec2
                        feature encoder and transformer, of a fixed shape
                        (--rows, --samples; DirectML runs it twice as fast as
                        with free dimensions). Row b is its first lengths[b]
                        samples, zeros after them; its first T(lengths[b])
                        frames are what wav2vec2 makes of that signal alone.
  utmos22.encoder.fp16.onnx  the same encoder computing in half precision
                        (float32 in and out): what the GPU runs.
                        bench/utmos/gpu-check.ts measures its scores against
                        the TypeScript model on real clips.
  utmos22.head.onnx     ssl (B, T, 768) -> score (B,): embeddings, BLSTM,
                        projection, mean over frames, x 2 + 3

Two files because the recurrent part belongs on the CPU (DirectML's
recurrent kernels are slow to set up and fail on long sequences) while the
encoder is what a GPU speeds up.

How a padded row equals its signal alone: the convolutions' frames inside a
row's length read only its samples; the first layer's group norm averages
over those frames only; frames past them are zeros for the positional
convolution (as past the end of a signal) and masked as attention keys.
wav2vec2's own padding of the frame count to an even number is a masked key
too. The script checks this, and the exported files, before it reports
success:

  1. the padded batch (rows of different lengths, odd and even T) vs
     SpeechMOS's own wav2vec2 on each signal alone
  2. ONNX (onnxruntime, CPU) vs PyTorch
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
from onnx import TensorProto, numpy_helper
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


class Stats(nn.Module):
    """The first layer's group norm (a group per channel, over the row's own frames) as a scale and shift
    of its weights, from the taps' mean and covariance: the layer's outputs themselves (frames x 512
    channels, the extractor's largest tensor) are never read for it. Its nodes stay in float32 in the
    half-precision file (STATS_SCOPE).

    taps (B, F, k), inside (B, F, 1), weight (k, C) -> the weights (B, k, C) and bias (B, 1, C) that give
    the normalised layer.
    """

    def __init__(self, norm: nn.Module):
        super().__init__()
        self.norm = norm

    def forward(self, taps: torch.Tensor, inside: torch.Tensor, weight: torch.Tensor):
        count = inside.sum(dim=1, keepdim=True)
        mean = (taps * inside).sum(dim=1, keepdim=True) / count
        centred = (taps - mean) * inside
        cov = centred.transpose(1, 2) @ centred / count
        var = ((cov @ weight) * weight).sum(dim=1, keepdim=True)
        gain = self.norm.weight / torch.sqrt(var + self.norm.eps)
        return weight * gain, self.norm.bias - (mean @ weight) * gain


# Node names of Stats in the exported graph (TorchScript exporter: the module path).
STATS_SCOPE = "/features/stats/"


class Features(nn.Module):
    """wav2vec2's convolutional feature extractor, time-major, each convolution as a product of matrices.

    A convolution of kernel k and stride s is a sum over its k taps of the input s samples apart times the
    tap's weights; DirectML runs products of matrices several times faster than its one-dimensional
    convolutions (the extractor was half the encoder's time). The extractor's time is mostly passes over its
    large tensors, so it makes few:
      - each layer makes only the frames the last layer's frames read (`needs`): then the input of every
        layer past the first is exactly its blocks of s frames, a reshape;
      - the first layer (one input channel): its k strided slices side by side and a column of ones, times
        its weights with its group norm and bias folded in (Stats);
      - k = s: the blocks times the weights;
      - s < k <= 2s: the blocks times [taps s..k-1 and zeros | taps 0..s-1]; frame t is the second half
        of block t's product plus the first half of block t + 1's, two consecutive rows of the product
        seen as rows of half the width;
      - GELU as one node (fuse_gelu).
    -> (B, frames, channels), the same values as feature_extractor(wave).transpose(1, 2).
    """

    def __init__(self, extractor: nn.Module):
        super().__init__()
        self.kernels = []
        self.strides = []
        for i, block in enumerate(extractor.conv_layers):
            conv = block[0]
            k, s = conv.kernel_size[0], conv.stride[0]
            # (out, in, k) -> (k * in, out), tap-major as the slices are stacked.
            weight = conv.weight.detach().permute(2, 1, 0).reshape(k * conv.in_channels, conv.out_channels)
            if i > 0 and k != s:
                if k > 2 * s:
                    raise ValueError("layer %d: a kernel of %d reaches past the next block of %d" % (i, k, s))
                width = s * conv.in_channels
                rest = torch.zeros(width, conv.out_channels)
                rest[:weight.size(0) - width] = weight[width:]
                weight = torch.cat([rest, weight[:width]], dim=1)
            self.register_buffer("weight%d" % i, weight)
            self.kernels.append(k)
            self.strides.append(s)
            if i == 0:
                self.stats = Stats(block[2])
        self.count = len(self.kernels)

    def frames(self, samples):
        """The frames the extractor makes of `samples` samples (an int, or a tensor of them)."""
        for k, s in zip(self.kernels, self.strides):
            samples = (samples - k) // s + 1
        return samples

    def needs(self, samples: int) -> list:
        """The frames each layer makes for the last layer's frames of `samples` samples: layer i + 1 reads
        exactly s * frames (k = s) or s * (frames + 1) (one block more) of layer i's."""
        made = []
        for k, s in zip(self.kernels, self.strides):
            samples = (samples - k) // s + 1
            made.append(samples)
        needs = made[-1:]
        for k, s in zip(reversed(self.kernels[1:]), reversed(self.strides[1:])):
            needs.insert(0, s * needs[0] if k == s else s * (needs[0] + 1))
        if any(n > m for n, m in zip(needs, made)):
            raise ValueError("the layers would read frames they do not make: %s of %s" % (needs, made))
        return needs

    def forward(self, wave16: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """wave16 (B, N), each row's first lengths[b] samples the signal: the frames of those are row b's alone."""
        rows = wave16.size(0)
        needs = self.needs(wave16.size(1))
        x = wave16.unsqueeze(2)
        for i in range(self.count):
            k, s = self.kernels[i], self.strides[i]
            weight = getattr(self, "weight%d" % i)
            if i == 0:
                # The norm's statistics are over all the row's frames; the product only over the needed ones.
                frames = (x.size(1) - k) // s + 1
                taps = torch.cat([x.narrow(1, j, s * (frames - 1) + 1)[:, ::s] for j in range(k)], dim=2)
                inside = (torch.arange(frames).unsqueeze(0) < ((lengths - k) // s + 1).unsqueeze(1)).to(x.dtype).unsqueeze(2)
                scaled, bias = self.stats(taps, inside, weight)
                used = taps.narrow(1, 0, needs[0])
                u = torch.cat([used, torch.ones_like(used.narrow(2, 0, 1))], dim=2) @ torch.cat([scaled, bias], dim=1)
            elif k == s:
                u = x.reshape(rows, needs[i], -1) @ weight
            else:
                out = weight.size(1) // 2
                halves = (x.reshape(rows, needs[i] + 1, -1) @ weight).reshape(rows, 2 * (needs[i] + 1), out)
                u = halves.narrow(1, 1, 2 * needs[i]).reshape(rows, needs[i], 2, out).sum(dim=2)
            x = nn.functional.gelu(u)
        return x


class Encoder(nn.Module):
    """wav2vec2 on rows padded to one length (see the module docstring), its feature extractor as `Features`."""

    def __init__(self, w2v: nn.Module):
        super().__init__()
        self.w2v = w2v
        self.features = Features(w2v.feature_extractor)

    def forward(self, wave16: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        w = self.w2v
        x = self.features(wave16, lengths)
        x = w.post_extract_proj(w.layer_norm(x))
        # Frames past a row's own end: zeros for the positional convolution, masked as keys in attention.
        padding = torch.arange(x.size(1)).unsqueeze(0) >= self.features.frames(lengths).unsqueeze(1)
        x = x * (~padding).to(x.dtype).unsqueeze(2)
        enc = w.encoder
        x = enc.layer_norm(x + enc.pos_conv(x.transpose(1, 2)).transpose(1, 2))
        x = x.transpose(0, 1)
        for layer in enc.layers:
            x = layer(x, padding)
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


def fuse_gelu(model: onnx.ModelProto) -> int:
    """Each exact GELU the exporter writes as x / sqrt 2 -> Erf -> + 1 -> * x -> * 0.5, as one com.microsoft
    Gelu (the same function; DirectML runs it in one pass instead of five). Returns how many it replaced."""
    nodes = list(model.graph.node)
    made = {o: n for n in nodes for o in n.output}
    readers = {}
    for n in nodes:
        for i in n.input:
            readers.setdefault(i, []).append(n)
    values = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}
    for n in nodes:
        if n.op_type == "Constant":
            values[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)

    def constant(name: str, expected: float) -> bool:
        return name in values and values[name].size == 1 and abs(float(values[name]) - expected) < 1e-6

    def other(node, name: str) -> str:
        """The input of a two-input node besides `name`."""
        rest = [i for i in node.input if i != name]
        return rest[0] if len(rest) == 1 else ""

    def only_reader(name: str, kind: str):
        r = readers.get(name, [])
        return r[0] if len(r) == 1 and r[0].op_type == kind else None

    gone = set()
    fused = {}
    for erf in nodes:
        if erf.op_type != "Erf":
            continue
        div = made.get(erf.input[0])
        add = only_reader(erf.output[0], "Add")
        mul = add and only_reader(add.output[0], "Mul")
        half = mul and only_reader(mul.output[0], "Mul")
        if not (div and div.op_type == "Div" and constant(div.input[1], 2 ** 0.5) and add and mul and half):
            continue
        x = div.input[0]
        if not (constant(other(add, erf.output[0]), 1.0) and other(mul, add.output[0]) == x and constant(other(half, mul.output[0]), 0.5)):
            continue
        gone |= {id(div), id(erf), id(add), id(mul), id(half)}
        fused[id(half)] = onnx.helper.make_node("Gelu", [x], [half.output[0]], name=erf.name.replace("Erf", "Gelu"), domain="com.microsoft")
    kept = [fused.get(id(n), n) for n in nodes if id(n) not in gone or id(n) in fused]
    # The constants only the replaced nodes read (DirectML rejects a node nothing reads).
    read = {i for n in kept for i in n.input} | {o.name for o in model.graph.output}
    kept = [n for n in kept if n.op_type != "Constant" or n.output[0] in read]
    del model.graph.node[:]
    model.graph.node.extend(kept)
    if fused and not any(o.domain == "com.microsoft" for o in model.opset_import):
        model.opset_import.append(onnx.helper.make_opsetid("com.microsoft", 1))
    return len(fused)


def half_precision(path: str) -> onnx.ModelProto:
    """The model at `path` with float16 inside, except the nodes of Stats, and its float32 inputs and outputs kept."""
    source = onnx.load(path)
    kept = [node.name for node in source.graph.node if node.name.startswith(STATS_SCOPE)]
    if not kept:
        raise SystemExit("no nodes under %s in %s: the exporter's naming changed" % (STATS_SCOPE, path))
    model = float16.convert_float_to_float16(source, keep_io_types=True, node_block_list=kept)
    # The converter retypes a Cast's output and leaves its `to` at float32; the casts it adds at the edges stay,
    # and so do the casts in and around the float32 nodes (the converter names those after the node).
    edges = {v.name for v in list(model.graph.input) + list(model.graph.output)}
    for node in model.graph.node:
        if node.op_type != "Cast" or node.name.startswith(STATS_SCOPE) or (set(node.input) | set(node.output)) & edges:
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
    # Half the bench's outputs per task (its six shifts, in two runs: the GPU memory of six rows did not fit beside the
    # other graphs) and its longest clip (bench/corpora/prepare.ts MAX_SECONDS) at 16 kHz.
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--samples", type=int, default=16000 * 6)
    args = ap.parse_args()

    sys.path.insert(0, os.path.abspath(args.speechmos))
    from speechmos.utmos22.strong.model import UTMOS22Strong  # pylint: disable=import-outside-toplevel

    torch.set_grad_enabled(False)
    model = UTMOS22Strong()
    load_weights(model, args.model)
    model.eval()
    encoder = Encoder(model.wav2vec2).eval()
    head = Head(model).eval()

    rows, samples = args.rows, args.samples
    # Lengths for odd and even frame counts, and the full length.
    lengths = [16000 * 2 + 37, 16000 * 3 + 400, 16000 * 5 + 123, samples, 16000 * 4 + 91, 16000 + 7][:rows]
    lengths += [samples] * (rows - len(lengths))
    waves = [wave(n, i) for i, n in enumerate(lengths)]
    batch = torch.zeros(rows, samples)
    for i, w in enumerate(waves):
        batch[i, :w.size(1)] = w[0]
    counts = torch.tensor(lengths, dtype=torch.int64)
    failed = False

    print("1. encoder on the padded batch vs SpeechMOS wav2vec2 on each signal alone")
    ssl = encoder(batch, counts)
    for i, w in enumerate(waves):
        ref = model.wav2vec2(w)
        d = float((ssl[i, :ref.size(1)] - ref[0]).abs().max())
        parity = "odd" if ref.size(1) % 2 else "even"
        print("   %6d samples, T = %3d (%s): max |diff| %.2e" % (w.size(1), ref.size(1), parity, d))
        failed |= d > SSL_TOLERANCE
    if len({model.wav2vec2(w).size(1) % 2 for w in waves}) != 2:
        raise SystemExit("test lengths must cover odd and even frame counts")

    enc_path = os.path.join(args.model, "utmos22.encoder.onnx")
    head_path = os.path.join(args.model, "utmos22.head.onnx")
    torch.onnx.export(encoder, (batch, counts), enc_path, input_names=["wave16", "lengths"], output_names=["ssl"],
                      opset_version=17, do_constant_folding=True, dynamo=False)
    exported = onnx.load(enc_path)
    # The extractor's seven, the positional convolution's and the transformer's twelve.
    gelus = len(encoder.features.kernels) + 1 + len(encoder.w2v.encoder.layers)
    if fuse_gelu(exported) != gelus:
        raise SystemExit("expected to fuse %d GELUs in %s" % (gelus, enc_path))
    onnx.save(exported, enc_path)
    torch.onnx.export(head, ssl[:1, :100], head_path, input_names=["ssl"], output_names=["score"],
                      dynamic_axes={"ssl": {0: "rows", 1: "frames"}, "score": {0: "rows"}},
                      opset_version=17, do_constant_folding=True, dynamo=False)

    enc_sess = ort.InferenceSession(enc_path, providers=["CPUExecutionProvider"])
    head_sess = ort.InferenceSession(head_path, providers=["CPUExecutionProvider"])

    print("2. ONNX (CPU) vs PyTorch encoder; 3. two-file score vs SpeechMOS model(wave, 16000)")
    onnx_ssl = enc_sess.run(None, {"wave16": batch.numpy(), "lengths": counts.numpy()})[0]
    for i, w in enumerate(waves):
        frames = int(encoder.features.frames(w.size(1)))
        d = float(np.abs(onnx_ssl[i, :frames] - ssl[i, :frames].numpy()).max())
        score = float(head_sess.run(None, {"ssl": onnx_ssl[i:i + 1, :frames]})[0][0])
        ref = float(model(w, 16000)[0])
        print("   %6d samples: ssl max |diff| %.2e   score %.4f vs %.4f (|diff| %.1e)" % (w.size(1), d, score, ref, abs(score - ref)))
        failed |= d > SSL_TOLERANCE or abs(score - ref) > SCORE_TOLERANCE

    if failed:
        raise SystemExit("FAILED: a check is over its tolerance (ssl %g, score %g)" % (SSL_TOLERANCE, SCORE_TOLERANCE))
    half_path = os.path.join(args.model, "utmos22.encoder.fp16.onnx")
    onnx.save(half_precision(enc_path), half_path)
    for p in (enc_path, half_path, head_path):
        print("wrote %s (%.1f MB)" % (p, os.path.getsize(p) / 1e6))
    print("all checks within tolerance (ssl %g, score %g MOS)" % (SSL_TOLERANCE, SCORE_TOLERANCE))


if __name__ == "__main__":
    main()
