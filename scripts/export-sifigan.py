"""export-sifigan.py - SiFi-GAN's weights as ONNX, for src/sifigan.ts.

    git clone --depth 1 https://github.com/chomeyama/SiFiGAN .scratch/SiFiGAN
    pip install torch torchaudio h5py joblib scikit-learn safetensors onnx onnxruntime
    python scripts/export-sifigan.py --checkpoint <model.safetensors> --stats <stats.json> [--sifigan .scratch/SiFiGAN] [--out .scratch/models/sifigan.onnx]

Kobushi's README says where to get weights under CC BY 4.0 in this form. The
original repository's own files (--checkpoint <...steps.pkl> --stats <...joblib>)
work too. Those are Python pickles, which can run code when loaded: only use
them if you trust them.

Only the default generator settings are supported: 24 kHz, 120-sample hop,
39th-order mel-cepstrum + 3 aperiodicity bands, dense factors 0.5, 1, 4, 8.

Writes one graph with the normalisation and the pitch-dependent dilations
inside: "features" [1, frames, 43], "f0" [1, frames], "sine" [1, frames * 120]
-> "waveform" [1, frames * 120]. Checks it against the original network before
it reports success.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime
import torch

FS, HOP, DENSE, SCALES = 24000, 120, (0.5, 1, 4, 8), (5, 4, 3, 2)

ap = argparse.ArgumentParser()
ap.add_argument("--checkpoint", required=True, type=Path, help=".safetensors, or a training checkpoint (.pkl)")
ap.add_argument("--stats", required=True, type=Path, help=".json, or .joblib")
ap.add_argument("--sifigan", default=".scratch/SiFiGAN")
ap.add_argument("--out", default=".scratch/models/sifigan.onnx")
args = ap.parse_args()

sys.path.insert(0, args.sifigan)
from sifigan.layers import residual_block  # noqa: E402
from sifigan.models import SiFiGANGenerator  # noqa: E402


def load_weights(path):
    """The generator's state dict, from before weight normalisation is removed."""
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        return load_file(path)
    return torch.load(path, map_location="cpu", weights_only=False)["model"]["generator"]


def load_stats(path):
    """Mean and scale of the 40 mel-cepstrum coefficients and 3 aperiodicity bands."""
    if path.suffix == ".json":
        stats = json.loads(path.read_text(encoding="utf-8"))
        parts = [(stats[k]["mean"], stats[k]["scale"]) for k in ("mcep", "bap")]
    else:
        from joblib import load

        stats = load(path)
        parts = [(stats[k].mean_, stats[k].scale_) for k in ("mcep", "bap")]
    assert [len(v) for part in parts for v in part] == [40, 40, 3, 3], f"{path}: expected 40 mcep and 3 bap statistics"
    return [torch.tensor(np.concatenate(v), dtype=torch.float32) for v in zip(*parts)]


def gather_indexing(x, d, dilation, _batch_index, _ch_index):
    """pd_indexing for one signal, with Gather instead of assignment by mask."""
    length = x.shape[2]
    here = torch.arange(length)
    reach = torch.clamp((d[0, 0] * dilation).long(), min=1)
    past = (here - reach).abs() % length
    future = here + reach
    future = torch.where(future >= length, (length - future % length) % length, future)
    return x[:, :, past], x[:, :, future]


class Exported(torch.nn.Module):
    def __init__(self, generator, mean, scale):
        super().__init__()
        self.generator = generator
        self.register_buffer("mean", mean)
        self.register_buffer("scale", scale)

    def forward(self, features, f0, sine):
        c = ((features - self.mean) / self.scale).transpose(1, 2)
        dilations = []
        up = 1
        for dense, scale in zip(DENSE, SCALES):
            up *= scale
            factor = torch.where(f0 > 0, FS / (dense * torch.clamp(f0, min=1e-3)), torch.ones_like(f0))
            dilations.append(factor.unsqueeze(-1).expand(-1, -1, up).reshape(1, 1, -1))
        return self.generator(sine.unsqueeze(1), c, dilations)[0].squeeze(1)


# As in sifigan.yaml; the class's own default for the dilations is broken.
SOURCE = {"resblock_kernel_size": 3, "resblock_dilations": [[1], [1, 2], [1, 2, 4], [1, 2, 4, 8]], "use_additional_convs": True}
generator = SiFiGANGenerator(in_channels=43, source_network_params=SOURCE)
generator.load_state_dict(load_weights(args.checkpoint))
generator.remove_weight_norm()
generator.eval()
mean, scale = load_stats(args.stats)
model = Exported(generator, mean, scale).eval()


def example(frames):
    f0 = torch.linspace(90, 700, frames)[None]
    phase = torch.cumsum(f0.repeat_interleave(HOP, 1) / FS, 1)
    return torch.randn(1, frames, 43) * scale + mean, f0, 0.1 * torch.sin(2 * torch.pi * phase)


cases = [example(n) for n in (30, 200, 431)]
original_indexing = residual_block.pd_indexing
with torch.no_grad():
    want = [model(*c).numpy() for c in cases]

residual_block.pd_indexing = gather_indexing
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
with torch.no_grad():
    torch.onnx.export(
        model,
        cases[0],
        str(out),
        input_names=["features", "f0", "sine"],
        output_names=["waveform"],
        dynamic_axes={"features": {1: "frames"}, "f0": {1: "frames"}, "sine": {1: "samples"}, "waveform": {1: "samples"}},
        opset_version=17,
        dynamo=False,
    )
residual_block.pd_indexing = original_indexing

session = onnxruntime.InferenceSession(str(out), providers=["CPUExecutionProvider"])
for case, reference in zip(cases, want):
    got = session.run(None, {k: v.numpy() for k, v in zip(("features", "f0", "sine"), case)})[0]
    error = np.abs(got - reference).max() / np.abs(reference).max()
    assert error < 1e-3, f"{case[1].shape[1]} frames: ONNX differs from PyTorch by {error:.1e} of the peak"
print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB), matches PyTorch")
