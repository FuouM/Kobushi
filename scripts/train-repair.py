"""train-repair.py - the spectrogram repair network of src/repair.ts.

    pip install torch numpy onnx onnxruntime
    python scripts/train-repair.py <pairs folder> [.scratch/models/repair.onnx] [--steps 20000]

Trains on the pairs of make-repair-pairs.ts and writes "mel" [1, frames, 128],
"f0" [1, frames] -> "repaired" [1, frames, 128]. A stack of dilated
convolutions predicts a correction that is added to the input, so an untrained
network changes nothing. Whole recordings are held out for validation; the best
network on them is the one exported. The loss is L1, which prefers an average
to a guess: expect slightly smooth spectrograms, not invented detail.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

BANDS = 128


class Repair(nn.Module):
    def __init__(self, channels, layers):
        super().__init__()
        self.enter = nn.Conv1d(BANDS + 1, channels, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(channels, channels, 5, padding=2 * 2 ** (i % 4), dilation=2 ** (i % 4), groups=channels),
                nn.GroupNorm(1, channels),
                nn.Conv1d(channels, 2 * channels, 1),
                nn.GELU(),
                nn.Conv1d(2 * channels, channels, 1),
            )
            for i in range(layers)
        )
        self.leave = nn.Conv1d(channels, BANDS, 1)
        nn.init.zeros_(self.leave.weight)
        nn.init.zeros_(self.leave.bias)

    def forward(self, mel, f0):
        pitch = torch.log2(f0.clamp(min=40.0) / 220.0)
        x = self.enter(torch.cat([mel / 5 + 1, pitch.unsqueeze(-1)], -1).transpose(1, 2))
        for block in self.blocks:
            x = x + block(x)
        return mel + self.leave(x).transpose(1, 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pairs", type=Path)
    p.add_argument("out", type=Path, nargs="?", default=Path(".scratch/models/repair.onnx"))
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--frames", type=int, default=128)
    p.add_argument("--channels", type=int, default=256)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--every", type=int, default=500, help="steps between validations")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    rows = [json.loads(line) for line in (a.pairs / "pairs.jsonl").read_text(encoding="utf8").splitlines()]
    sources = sorted({r["source"] for r in rows})
    if len(sources) < 2:
        raise SystemExit("needs pairs of at least two recordings: one is held out")
    held = set(rng.choice(sources, max(1, len(sources) // 10), replace=False))
    load = lambda r: np.fromfile(a.pairs / r["file"], np.float32).reshape(r["frames"], 2 * BANDS + 1)
    train = [d for r in rows if r["source"] not in held and len(d := load(r)) >= a.frames]
    valid = [torch.from_numpy(load(r))[None].to(device) for r in rows if r["source"] in held]
    if not train:
        raise SystemExit(f"no training pair has {a.frames} frames")
    print(f"{len(train)} pairs to train on, {len(valid)} held out ({len(held)} of {len(sources)} recordings), on {device}")

    split = lambda d: (d[..., :BANDS], d[..., BANDS : 2 * BANDS], d[..., -1])
    model = Repair(a.channels, a.layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), a.lr, betas=(0.9, 0.99))
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, a.steps)

    @torch.no_grad()
    def validate():
        model.eval()
        errors = [(model(bad, f0) - clean).abs().mean().item() for clean, bad, f0 in map(split, valid)]
        model.train()
        return float(np.mean(errors))

    before = best = validate()
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for step in range(1, a.steps + 1):
        excerpts = []
        for _ in range(a.batch):
            d = train[rng.integers(len(train))]
            at = rng.integers(len(d) - a.frames + 1)
            excerpts.append(d[at : at + a.frames])
        clean, bad, f0 = split(torch.from_numpy(np.stack(excerpts)).to(device))
        gain = (torch.rand(a.batch, 1, 1, device=device) - 0.5) * 4  # louder and softer: a shift of the log
        floor = float(np.log(1e-5))
        loss = (model((bad + gain).clamp(min=floor), f0) - (clean + gain).clamp(min=floor)).abs().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step % a.every == 0 or step == a.steps:
            error = validate()
            if error < best:
                best, state = error, {k: v.detach().clone() for k, v in model.state_dict().items()}
            print(f"step {step}: loss {loss.item():.4f}, held out {error:.4f} (unrepaired {before:.4f}, best {best:.4f})", flush=True)
    if best >= before:
        raise SystemExit("the network never beat the unrepaired spectrograms on the held-out recordings: nothing written")

    import onnxruntime

    model.load_state_dict(state)
    model = model.cpu().eval()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (torch.randn(1, 50, BANDS), torch.full((1, 50), 200.0)),
        str(a.out),
        input_names=["mel", "f0"],
        output_names=["repaired"],
        dynamic_axes={"mel": {1: "frames"}, "f0": {1: "frames"}, "repaired": {1: "frames"}},
        opset_version=17,
        dynamo=False,
    )
    session = onnxruntime.InferenceSession(str(a.out), providers=["CPUExecutionProvider"])
    for frames in (7, 731):
        mel, f0 = torch.randn(1, frames, BANDS) * 2 - 5, torch.rand(1, frames) * 400
        with torch.no_grad():
            want = model(mel, f0).numpy()
        worst = np.abs(session.run(None, {"mel": mel.numpy(), "f0": f0.numpy()})[0] - want).max()
        if worst > 1e-3:
            raise SystemExit(f"ONNX and PyTorch differ by {worst} at {frames} frames")
    print(f"{a.out}: held-out error {before:.4f} -> {best:.4f}")


if __name__ == "__main__":
    main()
