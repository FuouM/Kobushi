"""graphs.py - the benchmark's signal analysis as ONNX graphs for the GPU.

    <python> bench/gpu/graphs.py [--out .scratch/models/gpu-dsp] [--rates 44100,48000]

Needs onnx and numpy. Writes, per sample rate, the graphs bench/gpu/dsp.ts
runs on DirectML (opset 17, built node by node; no exporter involved):

  analysis_<sr>.onnx   y [B, L] -> dn [B, F, tauMax + 1], rms [B, F]: YIN's
                       cumulative-mean-normalised difference and window RMS
                       (the period picking stays in src/yin.ts, shared with
                       the CPU path); hnr [B, Fh], e0 [B, Fh]: the peak
                       normalised autocorrelation and energy per 40 ms frame
                       of bench/metrics.ts harmonicsToNoise
  envelope_<sr>.onnx   x [1, L], y [B, L] -> distance [B]: envelopeDistance
  lsd_<sr>.onnx        x [1, L], y [B, L] -> distance [B]: logSpectralDistance

Each graph is the float32 transcription of the TypeScript it names: same
frame layout, windows and constants. bench/gpu/check.ts compares the two on
real clips. A batch is the outputs of one clip (one length), so B and L are
both free.
"""

import argparse
import math
import os

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper


def js_round(v: float) -> int:
    """Math.round for the positive values used here."""
    return int(math.floor(v + 0.5))


def next_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


class Graph:
    """A graph under construction: every method adds nodes and returns the output tensor's name."""

    def __init__(self):
        self.nodes = []
        self.inits = []
        self.count = 0

    def name(self, prefix: str) -> str:
        self.count += 1
        return "%s_%d" % (prefix, self.count)

    def const(self, value, dtype) -> str:
        name = self.name("c")
        self.inits.append(numpy_helper.from_array(np.asarray(value, dtype=dtype), name))
        return name

    def ints(self, *values) -> str:
        return self.const(list(values), np.int64)

    def scalar(self, value, dtype=np.float32) -> str:
        return self.const(value, dtype)

    def op(self, kind: str, inputs, **attrs) -> str:
        out = self.name(kind.lower())
        self.nodes.append(h.make_node(kind, list(inputs), [out], **attrs))
        return out

    # Arithmetic shorthands.
    def add(self, a, b): return self.op("Add", [a, b])
    def sub(self, a, b): return self.op("Sub", [a, b])
    def mul(self, a, b): return self.op("Mul", [a, b])
    def div(self, a, b): return self.op("Div", [a, b])

    def slice(self, x, start: int, end: int, axis: int, step: int = 1) -> str:
        return self.op("Slice", [x, self.ints(start), self.ints(end), self.ints(axis), self.ints(step)])

    def take(self, x, index: int, axis: int) -> str:
        """x[..., index, ...] with the axis dropped."""
        return self.op("Gather", [x, self.scalar(index, np.int64)], axis=axis)

    def length(self, y) -> str:
        """Samples per row of y [B, L], an int64 scalar."""
        return self.take(self.op("Shape", [y]), 1, 0)

    def frames(self, y, size: int, hop: int, count) -> str:
        """y [B, L] -> [B, count, size]: frame f holds y[:, f * hop : f * hop + size]."""
        starts = self.mul(self.op("Range", [self.scalar(0, np.int64), count, self.scalar(1, np.int64)]), self.scalar(hop, np.int64))
        index = self.add(self.op("Unsqueeze", [starts, self.ints(1)]), self.const(np.arange(size)[None, :], np.int64))
        return self.op("Gather", [y, index], axis=1)

    def whole_frames(self, y, size: int, hop: int) -> str:
        """Every frame that fits: (L - size) // hop + 1 of them."""
        count = self.add(self.div(self.sub(self.length(y), self.scalar(size, np.int64)), self.scalar(hop, np.int64)), self.scalar(1, np.int64))
        return self.frames(y, size, hop, count)

    def dft(self, x, size: int, inverse: bool = False) -> str:
        """Complex DFT along axis 2 of x [B, F, n, 1 or 2], zero-padded to `size` -> [B, F, size, 2]."""
        return self.op("DFT", [x, self.scalar(size, np.int64)], axis=2, inverse=int(inverse))

    def rdft(self, x, size: int) -> str:
        """DFT of real x [B, F, n] -> [B, F, size, 2]."""
        return self.dft(self.op("Unsqueeze", [x, self.ints(3)]), size)

    def correlate(self, head, seg, size: int, lags: int) -> str:
        """r[l] = sum_j head[j] * seg[j + l] for l < lags, by DFT of length `size`: IDFT(conj(A) * B)."""
        a = self.rdft(head, size)
        b = self.rdft(seg, size)
        ar, ai, br, bi = self.take(a, 0, 3), self.take(a, 1, 3), self.take(b, 0, 3), self.take(b, 1, 3)
        re = self.add(self.mul(ar, br), self.mul(ai, bi))
        im = self.sub(self.mul(ar, bi), self.mul(ai, br))
        z = self.op("Concat", [self.op("Unsqueeze", [re, self.ints(3)]), self.op("Unsqueeze", [im, self.ints(3)])], axis=3)
        return self.slice(self.take(self.dft(z, size, inverse=True), 0, 3), 0, lags, 2)

    def window_energy(self, seg, width: int, lags: int) -> str:
        """E[l] = sum_{j < width} seg[j + l]^2 for l < lags, from the frame's own running sum."""
        cum = self.op("Pad", [self.op("CumSum", [self.mul(seg, seg), self.scalar(2, np.int64)]), self.ints(0, 0, 1, 0, 0, 0)])
        return self.sub(self.slice(cum, width, width + lags, 2), self.slice(cum, 0, lags, 2))

    def save(self, path: str, inputs, outputs) -> None:
        """`outputs`: (name, rank) pairs; every output dimension is left symbolic."""
        infos = [h.make_tensor_value_info(name, T.FLOAT, ["%s_%d" % (name, i) for i in range(rank)]) for name, rank in outputs]
        graph = h.make_graph(self.nodes, os.path.basename(path), inputs, infos, initializer=self.inits)
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)])
        model.ir_version = 8
        onnx.checker.check_model(model)
        onnx.save(model, path)
        print("wrote %s (%d nodes, %.2f MB)" % (path, len(self.nodes), os.path.getsize(path) / 1e6))


def rename(g: Graph, tensor: str, name: str) -> str:
    g.nodes.append(h.make_node("Identity", [tensor], [name]))
    return name


def yin(g: Graph, y: str, sr: int, fmin: float = 40, fmax: float = 1000):
    """src/yin.ts yin(), steps 1-3, with the options bench/metrics.ts f0Track uses -> dn, rms."""
    window = js_round(0.025 * sr)
    hop = max(1, js_round(0.005 * sr))
    tau_min = max(2, math.floor(sr / fmax))
    tau_max = max(tau_min + 2, math.ceil(sr / fmin))
    segment = window + tau_max
    lags = tau_max + 1
    # Frame f is centred on f * hop: it starts segment // 2 samples earlier, zeros outside the signal.
    count = g.add(g.div(g.length(y), g.scalar(hop, np.int64)), g.scalar(1, np.int64))
    padded = g.op("Pad", [y, g.ints(0, segment >> 1, 0, segment)])
    seg = g.frames(padded, segment, hop, count)
    r = g.correlate(g.slice(seg, 0, window, 2), seg, next_pow2(segment), lags)
    energy = g.window_energy(seg, window, lags)
    e0 = g.slice(energy, 0, 1, 2)
    tau = np.arange(lags, dtype=np.float32)
    d = g.mul(g.op("Relu", [g.sub(g.add(e0, energy), g.mul(r, g.scalar(2.0)))]), g.const(tau > 0, np.float32))
    running = g.op("CumSum", [d, g.scalar(2, np.int64)])
    ratio = g.div(g.mul(d, g.const(tau, np.float32)), g.op("Max", [running, g.scalar(1e-30)]))
    valid = g.op("And", [g.op("Greater", [running, g.scalar(0.0)]), g.const(tau > 0, np.bool_)])
    dn = g.op("Where", [valid, ratio, g.scalar(1.0)])
    rms = g.op("Sqrt", [g.div(g.op("Squeeze", [e0, g.ints(2)]), g.scalar(float(window)))])
    return dn, rms


def hnr(g: Graph, y: str, sr: int):
    """bench/metrics.ts harmonicsToNoise up to the per-frame peak -> peak, e0 (gating and the median stay on the CPU)."""
    width = js_round(0.04 * sr)
    lo = js_round(sr / 800)
    hi = js_round(sr / 70)
    step = js_round(0.01 * sr)
    lags = hi + 1
    seg = g.whole_frames(y, width + hi + 1, step)
    r = g.correlate(g.slice(seg, 0, width, 2), seg, next_pow2(width + hi + 1), lags)
    energy = g.window_energy(seg, width, lags)
    e0 = g.slice(energy, 0, 1, 2)
    norm = g.div(r, g.op("Sqrt", [g.add(g.mul(e0, energy), g.scalar(1e-30))]))
    peak = g.op("Relu", [g.op("ReduceMax", [g.slice(norm, lo, lags, 2)], axes=[2], keepdims=0)])
    return peak, g.op("Squeeze", [e0, g.ints(2)])


SIZE = 2048
HOP = 512


def power_db(g: Graph, y: str):
    """bench/metrics.ts powerFrames: 2048-point Hann frames, hop 512 -> power in dB [B, F, 1025], frame energy [B, F]."""
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(SIZE) / SIZE)
    seg = g.mul(g.whole_frames(y, SIZE, HOP), g.const(hann, np.float32))
    spec = g.slice(g.rdft(seg, SIZE), 0, SIZE // 2 + 1, 2)
    re, im = g.take(spec, 0, 3), g.take(spec, 1, 3)
    power = g.add(g.add(g.mul(re, re), g.mul(im, im)), g.scalar(1e-12))
    db = g.mul(g.op("Log", [power]), g.scalar(10 / math.log(10)))
    return db, g.op("ReduceSum", [g.mul(seg, seg), g.ints(2)], keepdims=0)


def lsd(g: Graph, a: str, b: str, energy: str, k_max: int) -> str:
    """bench/metrics.ts lsdFromDb: mean over the reference's active frames of the RMS dB difference, bins 1..k_max."""
    top = g.op("Max", [g.op("ReduceMax", [energy], axes=[1], keepdims=1), g.scalar(1e-20)])
    active = g.op("Cast", [g.op("Greater", [energy, g.mul(top, g.scalar(1e-5))])], to=T.FLOAT)
    diff = g.sub(g.slice(a, 1, k_max + 1, 2), g.slice(b, 1, k_max + 1, 2))
    per_frame = g.op("Sqrt", [g.div(g.op("ReduceSum", [g.mul(diff, diff), g.ints(2)], keepdims=0), g.scalar(float(k_max)))])
    return g.div(g.op("ReduceSum", [g.mul(per_frame, active), g.ints(1)], keepdims=0),
                 g.op("ReduceSum", [active, g.ints(1)], keepdims=0))


def liftered(g: Graph, db: str, sr: int, lifter_seconds: float) -> str:
    """bench/metrics.ts liftered: the dB spectrum's cepstrum, cut at the lifter, back to a spectrum."""
    n0 = max(4, math.floor(lifter_seconds * sr))
    keep = np.ones(SIZE)
    keep[n0:SIZE - n0 + 1] = 0
    # The dB spectrum mirrored to a real even sequence: its DFT is real, and a forward DFT / size inverts it.
    full = g.op("Concat", [db, g.slice(db, SIZE // 2 - 1, 0, 2, step=-1)], axis=2)
    cep = g.mul(g.take(g.rdft(full, SIZE), 0, 3), g.const(keep, np.float32))
    return g.div(g.slice(g.take(g.rdft(cep, SIZE), 0, 3), 0, SIZE // 2 + 1, 2), g.scalar(float(SIZE)))


def k_max(sr: int, max_hz: float) -> int:
    return min(SIZE // 2, math.floor(max_hz * SIZE / sr))


def build(sr: int, out: str) -> None:
    y_info = h.make_tensor_value_info("y", T.FLOAT, ["batch", "length"])
    x_info = h.make_tensor_value_info("x", T.FLOAT, [1, "length"])

    g = Graph()
    dn, rms = yin(g, "y", sr)
    peak, e0 = hnr(g, "y", sr)
    names = [(rename(g, t, n), rank) for t, n, rank in ((dn, "dn", 3), (rms, "rms", 2), (peak, "hnr", 2), (e0, "e0", 2))]
    g.save(os.path.join(out, "analysis_%d.onnx" % sr), [y_info], names)

    g = Graph()
    a, energy = power_db(g, "x")
    b, _ = power_db(g, "y")
    dist = lsd(g, liftered(g, a, sr, 0.0015), liftered(g, b, sr, 0.0015), energy, k_max(sr, 5000))
    g.save(os.path.join(out, "envelope_%d.onnx" % sr), [x_info, y_info], [(rename(g, dist, "distance"), 1)])

    g = Graph()
    a, energy = power_db(g, "x")
    b, _ = power_db(g, "y")
    g.save(os.path.join(out, "lsd_%d.onnx" % sr), [x_info, y_info], [(rename(g, lsd(g, a, b, energy, k_max(sr, 8000)), "distance"), 1)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(".scratch", "models", "gpu-dsp"))
    ap.add_argument("--rates", default="44100,48000")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for sr in (int(r) for r in args.rates.split(",")):
        build(sr, args.out)


if __name__ == "__main__":
    main()
