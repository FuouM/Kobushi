"""train-repair.py - the spectrogram repair network of src/repair.ts.

    pip install torch numpy onnx onnxruntime
    python scripts/train-repair.py <pairs folder> [<pairs folder> ...] [--out .scratch/models/repair.onnx]

Trains on the pairs of make-repair-pairs.ts and writes "mel" [1, frames, 128],
"f0" [1, frames] -> "repaired" [1, frames, 128]. A stack of dilated
convolutions predicts a correction that is added to the input, so an untrained
network changes nothing.

Several folders (singing and speech, say) are drawn from equally often,
whatever their sizes. In each, a tenth of the voices is held out for
validation, and the best network on them is the one exported. A voice is the
first folder of a recording's path; a recording directly in the folder counts
as a voice of its own.

The loss is an L1 weighted by level: most cells of a log spectrogram are
background noise far below the voice, and unweighted they take over the
training. It prefers an average to a guess: expect slightly smooth
spectrograms, not invented detail.

The pairs stay in the device's memory (0.2 GB per 1000 pairs of 4 s).
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

BANDS = 128
LOG_FLOOR = math.log(1e-5)  # the spectrograms' floor (NSF_HIFIGAN_MEL)
DB = math.log(10) / 20  # one dB in natural-log magnitude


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


def weighted_l1(out, clean, bad):
    """L1 with weight 1 down to 30 dB below the excerpt's peak, falling to 0.05 at 68 dB. The louder of clean and degraded counts, so added noise does too."""
    level = torch.maximum(clean, bad)
    under = (level.amax((1, 2), keepdim=True) - level) / DB
    weight = (1 - (under - 30) / 40).clamp(0.05, 1)
    return ((out - clean).abs() * weight).sum() / weight.sum()


def load_folder(folder, frames, rng):
    """(training pairs, held-out pairs, held-out voices, voices) of one folder of pairs."""
    rows = [json.loads(line) for line in (folder / "pairs.jsonl").read_text(encoding="utf8").splitlines()]
    voices = sorted({r["source"].split("/")[0] for r in rows})
    if len(voices) < 2:
        raise SystemExit(f"{folder}: needs pairs of at least two voices (one folder per voice): one is held out")
    held = set(rng.choice(voices, max(1, len(voices) // 10), replace=False).tolist())
    train, valid = [], []
    for r in rows:
        d = torch.from_numpy(np.fromfile(folder / r["file"], np.float32).reshape(r["frames"], 2 * BANDS + 1))
        if r["source"].split("/")[0] in held:
            valid.append(d)
        elif len(d) >= frames:
            train.append(d)
    if not train:
        raise SystemExit(f"{folder}: no training pair has {frames} frames")
    return train, valid, held, voices


def main():
    p = argparse.ArgumentParser()
    p.add_argument("pairs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, default=Path(".scratch/models/repair.onnx"))
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--frames", type=int, default=128)
    p.add_argument("--channels", type=int, default=384)
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--every", type=int, default=1500, help="steps between validations")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    train, valid, chance = [], {}, []
    for folder in a.pairs:
        own, held_pairs, held, voices = load_folder(folder, a.frames, rng)
        print(f"{folder}: {len(own)} pairs to train on, {len(held_pairs)} held out ({len(held)} of {len(voices)} voices)")
        chance += [1 / len(own)] * len(own)
        train += own
        valid[folder] = [d[None].to(device) for d in held_pairs]
    print(f"on {device}", flush=True)
    lengths = torch.tensor([len(d) for d in train], device=device)
    starts = lengths.cumsum(0) - lengths
    chance = torch.tensor(chance, device=device)
    pool = torch.cat(train)
    pitch = pool[:, -1].to(device)
    pool = pool[:, : 2 * BANDS].half().to(device)
    del train

    def batch():
        """`--batch` excerpts: clean, degraded, f0; cut on the device."""
        i = torch.multinomial(chance, a.batch, replacement=True)
        at = starts[i] + (torch.rand(a.batch, device=device) * (lengths[i] - a.frames + 1)).long()
        rows = at[:, None] + torch.arange(a.frames, device=device)
        mel = pool[rows].float()
        clean, bad = mel[..., :BANDS], mel[..., BANDS:]
        # A pair holds the damage of two shifts, a real shift that of one: train on 0.4 to 1 of it.
        bad = clean + (bad - clean) * (0.4 + 0.6 * torch.rand(a.batch, 1, 1, device=device))
        gain = (torch.rand(a.batch, 1, 1, device=device) - 0.5) * 4  # louder and softer: a shift of the log
        return (clean + gain).clamp(min=LOG_FLOOR), (bad + gain).clamp(min=LOG_FLOOR), pitch[rows]

    model = Repair(a.channels, a.layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), a.lr, betas=(0.9, 0.99), fused=device == "cuda")
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1, (s + 1) / 500) * (1 + math.cos(math.pi * s / a.steps)) / 2)
    average = Repair(a.channels, a.layers).to(device).eval()  # running average of the weights: the network that is kept
    average.load_state_dict(model.state_dict())

    @torch.no_grad()
    def validate(network):
        """Weighted error per folder."""
        errors = []
        for pairs in valid.values():
            total = 0.0
            for d in pairs:
                clean, bad, f0 = d[..., :BANDS], d[..., BANDS : 2 * BANDS], d[..., -1]
                total += weighted_l1(network(bad, f0) if network else bad, clean, bad).item()
            errors.append(total / len(pairs))
        return errors

    show = lambda errors: " / ".join(f"{e:.4f}" for e in errors)
    before = validate(None)
    best, state = before, None
    print(f"unrepaired: {show(before)}", flush=True)
    for step in range(1, a.steps + 1):
        clean, bad, f0 = batch()
        with torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
            out = model(bad, f0)
        loss = weighted_l1(out.float(), clean, bad)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(average.parameters()), list(model.parameters()), max(0.001, 100 / (step + 100)))
        if step % a.every == 0 or step == a.steps:
            errors = validate(average)
            if sum(errors) < sum(best):
                best, state = errors, {k: v.detach().clone() for k, v in average.state_dict().items()}
            print(f"step {step}: loss {loss.item():.4f}, held out {show(errors)} (unrepaired {show(before)}, best {show(best)})", flush=True)
    if state is None:
        raise SystemExit("the network never beat the unrepaired spectrograms on the held-out voices: nothing written")

    import onnxruntime

    average.load_state_dict(state)
    model = average.cpu()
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
    print(f"{a.out}: held-out error {show(before)} -> {show(best)}")


if __name__ == "__main__":
    main()
