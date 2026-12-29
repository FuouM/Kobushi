"""export-astraf0.py - the AstraF0 pitch model as ONNX, for src/astraf0.ts.

    pip install astraf0 onnx onnxruntime
    python scripts/export-astraf0.py [.scratch/models/astraf0.onnx]

Takes the weights bundled with the astraf0 package (MIT, KdaiP/AstraF0) and
writes the network with its final sigmoid: "mel" [1, frames, 128] ->
"bins" [1, frames, 360]. The spectrogram and the pitch decoding are in
src/mel.ts and src/astraf0.ts. Checks the file against PyTorch before it
reports success.
"""

import sys
from pathlib import Path

import numpy as np
import onnxruntime
import torch
from astraf0 import AstraF0
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    """nn.RMSNorm, which the exporter does not know, in basic operators."""

    def __init__(self, norm):
        super().__init__()
        self.weight = norm.weight
        self.eps = torch.finfo(torch.float32).eps if norm.eps is None else norm.eps

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight


class Export(nn.Module):
    """PitchNetwork.forward for any number of frames."""

    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, mel):
        net = self.network
        x = net.stem(mel.transpose(1, 2))
        # The package pads to a multiple of 4. Padding by 3 gives the same
        # groups of 4, since pooling drops an incomplete last one.
        low = F.avg_pool1d(F.pad(x, (0, 3), mode="replicate"), 4)
        low = net.encoder(low.transpose(1, 2))
        x = x + net.up(low.transpose(1, 2))[..., : x.size(-1)]
        return net.output(net.full(x.transpose(1, 2))).sigmoid()


out = Path(sys.argv[1] if len(sys.argv) > 1 else ".scratch/models/astraf0.onnx")
out.parent.mkdir(parents=True, exist_ok=True)
original = AstraF0().network
network = AstraF0().network
for block in [*network.encoder, *network.full]:
    if hasattr(block, "depthwise_conv"):
        block.norm = RMSNorm(block.norm)

torch.onnx.export(
    Export(network).eval(),
    (torch.randn(1, 50, 128),),
    str(out),
    input_names=["mel"],
    output_names=["bins"],
    dynamic_axes={"mel": {1: "frames"}, "bins": {1: "frames"}},
    opset_version=17,
    dynamo=False,
)

session = onnxruntime.InferenceSession(str(out), providers=["CPUExecutionProvider"])
for frames in (4, 5, 6, 7, 50, 731):
    mel = torch.randn(1, frames, 128) * 2 - 5
    with torch.no_grad():
        want = original(mel.transpose(1, 2)).sigmoid().numpy()
    worst = np.abs(session.run(None, {"mel": mel.numpy()})[0] - want).max()
    assert worst < 1e-4, f"{frames} frames: ONNX differs from PyTorch by {worst}"
print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB), matches PyTorch")
