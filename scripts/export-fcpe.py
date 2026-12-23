"""export-fcpe.py - the FCPE pitch model as ONNX, for src/fcpe.ts.

    pip install torchfcpe torch onnx onnxruntime
    python scripts/export-fcpe.py [.scratch/models/fcpe.onnx]

Takes the weights bundled with the torchfcpe package (MIT, CNChTu/FCPE) and
writes the network alone: "mel" [1, frames, 128] -> "latent" [1, frames, 360].
The spectrogram and the pitch decoding are in src/mel.ts and src/fcpe.ts.
Checks the file against PyTorch before it reports success.
"""

import sys
from pathlib import Path

import numpy as np
import onnxruntime
import torch
from torchfcpe import spawn_bundled_infer_model

out = Path(sys.argv[1] if len(sys.argv) > 1 else ".scratch/models/fcpe.onnx")
out.parent.mkdir(parents=True, exist_ok=True)
model = spawn_bundled_infer_model("cpu").model.eval()

torch.onnx.export(
    model,
    (torch.randn(1, 50, 128),),
    str(out),
    input_names=["mel"],
    output_names=["latent"],
    dynamic_axes={"mel": {1: "frames"}, "latent": {1: "frames"}},
    opset_version=17,
    dynamo=False,
)

session = onnxruntime.InferenceSession(str(out), providers=["CPUExecutionProvider"])
for frames in (7, 50, 731):
    mel = torch.randn(1, frames, 128) * 2 - 5
    with torch.no_grad():
        want = model(mel).numpy()
    worst = np.abs(session.run(None, {"mel": mel.numpy()})[0] - want).max()
    assert worst < 1e-4, f"{frames} frames: ONNX differs from PyTorch by {worst}"
print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB), matches PyTorch")
