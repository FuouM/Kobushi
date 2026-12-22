"""graphs.py - the benchmark's signal analysis as ONNX graphs for the GPU.

    node --experimental-strip-types --no-warnings bench/gpu/tables.ts   # first: the library's tables
    <python> bench/gpu/graphs.py [--out .scratch/models/gpu-dsp] [--rates 44100,48000]

Needs onnx and numpy. Reads tables_<sr>.json (bench/gpu/tables.ts) and
writes, per sample rate, the graphs bench/gpu/dsp.ts runs on DirectML
(opset 17, built node by node; no exporter involved).

Every shape is fixed: B rows of N samples, both from the tables (N is the
bench's longest clip). bench/gpu/dsp.ts pads shorter signals with zeros and
smaller batches with zero rows, and keeps the frames that exist at the true
length. With free dimensions DirectML recompiles per shape; a session that
had run one length took 13 s on a length with one frame fewer and lost the
device on the next run.

  analysis_<sr>.onnx   y [B, N] -> picks [B, F, 5], rms [B, F]: YIN's period
                       picks (src/yin.ts pickPeriod before its parabolic
                       step: the lag, whether a dip was under the threshold,
                       and d' before, at and after the lag; reading the whole
                       difference function back costs more than computing
                       it) and window RMS; hnr [B, Fh], e0 [B, Fh]: the peak
                       normalised autocorrelation and energy per 40 ms frame
                       of bench/metrics.ts harmonicsToNoise; envelope [B, Fs]:
                       bench/metrics.ts envelopeDistance per frame against the
                       clip's input, whose liftered spectra come in as ref
                       [1, Fs, Ke] (reference's envelope): the RMS dB
                       difference; the mean over the reference's active frames
                       is taken on the CPU, over the frames of the true length
  reference_<sr>.onnx  x [1, N] -> envelope [1, Fs, Ke], lsd [1, Fs, Kl],
                       energy [1, Fs]: the input's side of the two distances,
                       once per clip: its liftered and plain dB spectra over
                       the bins each compares (1..Ke, 1..Kl), and its frames'
                       energy
  lsd_<sr>.onnx        ref [1, Fs, Kl] (reference's lsd), y [B, N] -> diff
                       [B, Fs]: the same for logSpectralDistance (no lifter,
                       0-8 kHz)
  shs_<sr>.onnx        y [B, N], length [] -> f, rel, nc [B, F, C], levels
                       [B, F]: src/shs.ts shsPitch up to its candidates. Per
                       frame and pair of points of the log-frequency axis: the
                       candidate's frequency (0 where there is none), its
                       subharmonic sum relative to the frame's best, and the
                       normalised cross-correlation one period later; and the
                       frame's level. `length` is the true sample count (the
                       band-limited signal ends where the library's does).
                       The Viterbi path stays in src/shs.ts.

Each graph is the float32 transcription of the TypeScript it names: same
frame layout, windows and constants (the SHS grid, matrix and resampler
coefficients are the library's own, from the tables). bench/gpu/check.ts and
check-shs.ts compare the two on real clips.
"""

import argparse
import json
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


# The block of Graph.running_sum over frames: about the square root of their length.
RUN_BLOCK = 48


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

    def cast(self, x, to: int) -> str:
        return self.op("Cast", [x], to=to)

    def slice(self, x, start: int, end: int, axis: int, step: int = 1) -> str:
        return self.op("Slice", [x, self.ints(start), self.ints(end), self.ints(axis), self.ints(step)])

    def take(self, x, index: int, axis: int) -> str:
        """x[..., index, ...] with the axis dropped."""
        return self.op("Gather", [x, self.scalar(index, np.int64)], axis=axis)

    def frames(self, y, size: int, starts) -> str:
        """y [B, n] -> [B, len(starts), size]: frame f holds y[:, starts[f] : starts[f] + size]."""
        index = np.asarray(starts)[:, None] + np.arange(size)[None, :]
        return self.op("Gather", [y, self.const(index, np.int32)], axis=1)

    def dft(self, x, size: int, inverse: bool = False) -> str:
        """Complex DFT along axis 2 of x [B, F, n, 1 or 2], zero-padded to `size` -> [B, F, size, 2]."""
        return self.op("DFT", [x, self.scalar(size, np.int64)], axis=2, inverse=int(inverse))

    def rdft(self, x, size: int) -> str:
        """DFT of real x [B, F, n] -> [B, F, size, 2]."""
        return self.dft(self.op("Unsqueeze", [x, self.ints(3)]), size)

    def correlate(self, pairs, size: int, lags: int, frames: int) -> str:
        """2 r[l] = 2 sum_j head[j] * seg[j + l] for l < lags, pairs [B, frames, n, 2] (seg, head) real, frames even,
        by DFT of length `size` -> [B, frames, lags].

        One transform of both: Z = DFT(seg + i * head) = S + i * A, and with M[k] = Z[-k] (= conj(S) + i conj(A)
        since both are real) the product the inverse transform needs is P = conj(A) S = Im(M Z) / 2 + i (|Z|^2 - |M|^2) / 4.
        The first and second halves of the frames share one inverse transform: their products are spectra of real
        sequences, so IDFT(2 P1 + 2i P2) = 2 r1 + 2i r2. Few passes over the spectra: DirectML runs each node as a
        pass over its tensors.
        """
        z = self.dft(pairs, size)
        power = self.op("ReduceSumSquare", [z], axes=[3], keepdims=0)
        # M with its real and imaginary parts swapped, from Z's flat (bin, part) axis.
        k = np.arange(2 * size)
        flat = self.op("Reshape", [z, self.ints(0, 0, 2 * size)])
        swapped = self.op("Gather", [flat, self.const(2 * ((size - k // 2) % size) + 1 - k % 2, np.int32)], axis=2)
        cross = self.op("ReduceSum", [self.op("Reshape", [self.mul(flat, swapped), self.ints(0, 0, size, 2)]), self.ints(3)], keepdims=0)
        half_less = self.mul(self.sub(power, self.op("Gather", [power, self.const((size - np.arange(size)) % size, np.int32)], axis=2)), self.scalar(0.5))
        # 2 P = cross + i half_less per frame; 2 P1 + 2i P2 = (cross1 - half_less2) + i (half_less1 + cross2).
        half = frames // 2
        first, second = (lambda t: self.slice(t, 0, half, 1)), (lambda t: self.slice(t, half, frames, 1))
        re = self.sub(first(cross), second(half_less))
        im = self.add(first(half_less), second(cross))
        packed = self.op("Concat", [self.op("Unsqueeze", [re, self.ints(3)]), self.op("Unsqueeze", [im, self.ints(3)])], axis=3)
        r = self.slice(self.dft(packed, size, inverse=True), 0, lags, 2)
        return self.op("Reshape", [self.op("Transpose", [r], perm=[0, 3, 1, 2]), self.ints(0, frames, lags)])

    def frame_correlate(self, y, hop: int, count: int, width: int, lags: int) -> str:
        """r[f][l] = sum_{j < width} y[f * hop + j] * y[f * hop + j + l] for f < count, l < lags, y [B, n] -> [B, count, lags].

        Frames `hop` apart share their products: the sum over a frame is the sum over its `hop`-long blocks,
        each correlated once (a transform of hop + lags points instead of width + lags). Where `width` is
        not a multiple of `hop`, the last block's missing or surplus samples are single products.
        y must reach (count + width // hop) * hop + lags samples.
        """
        whole, rest = divmod(width, hop)
        surplus = rest > hop - rest
        blocks = whole + int(surplus)
        length = hop + lags - 1
        # The blocks' segments and their first `hop` samples, an even number of them: a spare one is read from
        # the start and never used.
        starts = np.arange(count + blocks - 1) * hop
        if len(starts) % 2:
            starts = np.append(starts, 0)
        doubled = self.op("Expand", [self.op("Unsqueeze", [y, self.ints(2)]), self.ints(1, 1, 2)])
        pairs = self.mul(self.frames(doubled, length, starts), self.const(np.stack([np.ones(length), np.arange(length) < hop], 1), np.float32))
        c = self.correlate(pairs, next_pow2(length), lags, len(starts))
        r = self.slice(c, 0, count, 1)
        for k in range(1, blocks):
            r = self.add(r, self.slice(c, k, k + count, 1))
        r = self.mul(r, self.scalar(0.5))
        for j in range(rest, hop) if surplus else range(rest):
            at = (np.arange(count) + whole) * hop + j
            product = self.mul(self.frames(y, 1, at), self.frames(y, lags, at))
            r = self.sub(r, product) if surplus else self.add(r, product)
        return r

    def running_sum(self, x, length: int, rank: int, block: int) -> str:
        """The running sum along the last axis of x (rank `rank`, that axis `length` long), in two levels:
        within blocks of `block` and over the blocks' totals, each a product with a triangle of ones.
        DirectML's CumSum is slower (24 ms against 4 over Harvest's 6 s rows, 2.3 against 1.5 ms over
        YIN's frames), and the blocks' partial sums round less than one long chain.
        """
        blocks = -(-length // block)
        lead = [0] * (rank - 1)
        marks = self.op("Reshape", [self.op("Pad", [x, self.ints(*([0] * (2 * rank - 1) + [blocks * block - length]))]), self.ints(*lead, blocks, block)])
        within = self.op("MatMul", [marks, self.const(np.triu(np.ones((block, block))), np.float32)])
        earlier = self.op("MatMul", [self.op("ReduceSum", [marks, self.ints(rank)], keepdims=0), self.const(np.triu(np.ones((blocks, blocks)), 1), np.float32)])
        through = self.op("Reshape", [self.add(within, self.op("Unsqueeze", [earlier, self.ints(rank)])), self.ints(*lead, blocks * block)])
        return through if blocks * block == length else self.slice(through, 0, length, rank - 1)

    def window_energy(self, y, hop: int, count: int, width: int, lags: int) -> str:
        """E[f][l] = sum_{j < width} y[f * hop + l + j]^2 for f < count, l < lags, y [B, n] -> [B, count, lags].

        Every frame reads the one sliding sum S[t] = sum_{j < width} y[t + j]^2, made a block of `hop` values at
        a time from the block's own running sum (as precise as a frame's own, which the library takes).
        y must reach (count - 1) * hop + lags + width - 1 samples; the last block reads up to `hop` zeros past it.
        """
        blocks = -(-((count - 1) * hop + lags) // hop)
        length = hop + width
        square = self.op("Pad", [self.mul(y, y), self.ints(0, 0, 0, hop)])
        cum = self.op("Pad", [self.running_sum(self.frames(square, length, np.arange(blocks) * hop), length, 3, RUN_BLOCK), self.ints(0, 0, 1, 0, 0, 0)])
        sliding = self.op("Reshape", [self.sub(self.slice(cum, width, width + hop, 2), self.slice(cum, 0, hop, 2)), self.ints(0, blocks * hop)])
        return self.frames(sliding, lags, np.arange(count) * hop)

    def save(self, path: str, inputs, outputs) -> None:
        """`outputs`: (tensor, name, shape) triples, float32, or (tensor, name, shape, element type)."""
        for tensor, name, *_ in outputs:
            self.nodes.append(h.make_node("Identity", [tensor], [name]))
        # DirectML compiles a fixed-shape graph whole at load and rejects one with a node nothing reads
        # ("The parameter is incorrect").
        read = {name for node in self.nodes for name in node.input} | {o[1] for o in outputs}
        unused = [node.output[0] for node in self.nodes if not any(o in read for o in node.output)]
        if unused:
            raise ValueError("%s: nodes whose output is never used: %s" % (os.path.basename(path), ", ".join(unused)))
        infos = [h.make_tensor_value_info(o[1], o[3] if len(o) > 3 else T.FLOAT, o[2]) for o in outputs]
        graph = h.make_graph(self.nodes, os.path.basename(path), inputs, infos, initializer=self.inits)
        model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)])
        model.ir_version = 8
        onnx.checker.check_model(model)
        onnx.save(model, path)
        print("wrote %s (%d nodes, %.2f MB)" % (path, len(self.nodes), os.path.getsize(path) / 1e6))


def yin(g: Graph, y: str, sr: int, n: int, fmin: float, fmax: float):
    """src/yin.ts yin() up to its parabolic step, with the options bench/metrics.ts f0Track uses -> picks, rms, frames."""
    window = js_round(0.025 * sr)
    hop = max(1, js_round(0.005 * sr))
    tau_min = max(2, math.floor(sr / fmax))
    tau_max = max(tau_min + 2, math.ceil(sr / fmin))
    segment = window + tau_max
    lags = tau_max + 1
    count = n // hop + 1
    # Frame f is centred on f * hop: it starts segment // 2 samples earlier, zeros outside the signal.
    padded = g.op("Pad", [y, g.ints(0, segment >> 1, 0, segment)])
    r = g.frame_correlate(padded, hop, count, window, lags)
    energy = g.window_energy(padded, hop, count, window, lags)
    e0 = g.slice(energy, 0, 1, 2)
    tau = np.arange(lags, dtype=np.float32)
    d = g.mul(g.op("Relu", [g.sub(g.add(e0, energy), g.mul(r, g.scalar(2.0)))]), g.const(tau > 0, np.float32))
    running = g.running_sum(d, lags, 3, RUN_BLOCK)
    ratio = g.div(g.mul(d, g.const(tau, np.float32)), g.op("Max", [running, g.scalar(1e-30)]))
    valid = g.op("And", [g.op("Greater", [running, g.scalar(0.0)]), g.const(tau > 0, np.bool_)])
    dn = g.op("Where", [valid, ratio, g.scalar(1.0)])
    rms = g.op("Sqrt", [g.div(g.op("Squeeze", [e0, g.ints(2)]), g.scalar(float(window)))])
    return yin_pick(g, dn, tau_min, tau_max), rms, count


def yin_pick(g: Graph, dn: str, tau_min: int, tau_max: int, threshold: float = 0.15) -> str:
    """src/yin.ts pickPeriod, steps 4 and the octave check, on dn [B, F, tau_max + 1] -> [B, F, 5]: lag, found, d' around it."""
    lags = tau_max + 1
    tau = np.arange(lags)
    far = g.scalar(1e30)
    first = lambda mask: g.op("ArgMax", [g.cast(mask, T.FLOAT)], axis=2, keepdims=1)
    at = lambda index: g.op("GatherElements", [dn, index], axis=2)
    in_range = g.const(tau >= tau_min, np.bool_)
    # The first lag under the threshold, then down to the bottom of its dip.
    below = g.op("And", [g.op("Less", [dn, g.scalar(threshold)]), in_range])
    found = g.op("Greater", [g.op("ReduceMax", [g.cast(below, T.FLOAT)], axes=[2], keepdims=1), g.scalar(0.0)])
    under = g.cast(first(below), T.FLOAT)
    after = g.op("Pad", [g.slice(dn, 1, lags, 2), g.ints(0, 0, 0, 0, 0, 1), far])
    bottom = g.op("And", [g.op("GreaterOrEqual", [after, dn]), g.op("GreaterOrEqual", [g.const(tau, np.float32), under])])
    dip = first(bottom)
    depth = at(dip)
    # Octave check: a much deeper dip within 3 lags of twice the lag.
    double = g.add(g.mul(g.cast(dip, T.FLOAT), g.scalar(2.0)), g.const(np.arange(-3, 4), np.float32))
    reachable = g.op("And", [g.op("GreaterOrEqual", [double, g.scalar(float(tau_min))]), g.op("LessOrEqual", [double, g.scalar(float(tau_max))])])
    near = g.op("Where", [reachable, at(g.cast(g.op("Clip", [double, g.scalar(0.0), g.scalar(float(tau_max))]), T.INT64)), far])
    deepest = g.op("ReduceMin", [near], axes=[2], keepdims=1)
    octave = g.op("And", [g.op("Greater", [depth, g.scalar(0.02)]), g.op("Less", [deepest, g.mul(depth, g.scalar(0.5))])])
    doubled = g.add(g.sub(g.mul(g.cast(dip, T.FLOAT), g.scalar(2.0)), g.scalar(3.0)), g.cast(g.op("ArgMin", [near], axis=2, keepdims=1), T.FLOAT))
    # No dip under the threshold: the global minimum.
    lowest = g.cast(g.op("ArgMin", [g.op("Where", [in_range, dn, far])], axis=2, keepdims=1), T.FLOAT)
    best = g.op("Where", [found, g.op("Where", [octave, doubled, g.cast(dip, T.FLOAT)]), lowest])
    around = [at(g.cast(g.op("Clip", [g.add(best, g.scalar(float(k))), g.scalar(0.0), g.scalar(float(tau_max))]), T.INT64)) for k in (-1, 0, 1)]
    return g.op("Concat", [best, g.cast(found, T.FLOAT)] + around, axis=2)


def hnr(g: Graph, y: str, sr: int, n: int):
    """bench/metrics.ts harmonicsToNoise up to the per-frame peak -> peak, e0, frames (gating and the median stay on the CPU)."""
    width = js_round(0.04 * sr)
    lo = js_round(sr / 800)
    hi = js_round(sr / 70)
    step = js_round(0.01 * sr)
    lags = hi + 1
    size = width + hi + 1
    count = (n - size) // step + 1
    r = g.frame_correlate(y, step, count, width, lags)
    energy = g.window_energy(y, step, count, width, lags)
    e0 = g.slice(energy, 0, 1, 2)
    norm = g.div(r, g.op("Sqrt", [g.add(g.mul(e0, energy), g.scalar(1e-30))]))
    peak = g.op("Relu", [g.op("ReduceMax", [g.slice(norm, lo, lags, 2)], axes=[2], keepdims=0)])
    return peak, g.op("Squeeze", [e0, g.ints(2)]), count


def shs(g: Graph, y: str, length: str, sr: int, n: int, tables: dict):
    """src/shs.ts shsPitch up to the candidates -> f, rel, nc [B, F, C], levels [B, F], F, C.

    Neighbouring axis points are never both local maxima, so a slot holds two points: half as much to read back.
    """
    grid = tables["grid"]
    rs = tables["resample"]
    hop, frame_len, nfft, corr = grid["hop"], grid["frameLen"], grid["nfft"], grid["corrLen"]
    half = nfft // 2
    rows = grid["kMax"] - grid["kMin"] + 1
    count = n // hop + 1

    # Band-limit: resampleRate as a strided convolution, one output channel per phase, interleaved.
    padded = g.op("Pad", [g.op("Unsqueeze", [y, g.ints(1)]), g.ints(0, 0, rs["pad"], 0, 0, rs["taps"] - rs["pad"])])
    conv = g.op("Conv", [padded, g.const(np.asarray(rs["kernel"])[:, None, :], np.float32)], strides=[rs["stride"]])
    low = g.op("Reshape", [g.op("Transpose", [conv], perm=[0, 2, 1]), g.ints(0, -1)])
    produced = (n // rs["stride"] + 1) * rs["phases"]
    # The library's signal has floor(length / step) samples (in the doubles it divides); zeros after them.
    out_len = g.op("Floor", [g.div(g.cast(length, T.DOUBLE), g.scalar(rs["step"], np.float64))])
    inside = g.op("Less", [g.const(np.arange(produced), np.float64), out_len])
    low = g.op("Pad", [g.op("Where", [inside, low, g.scalar(0.0)]), g.ints(0, frame_len, 0, frame_len)])

    # Frames around the library's centres, zeros outside the signal.
    seg = g.frames(low, frame_len, np.asarray(tables["centres"][:count]) - (frame_len >> 1) + frame_len)
    levels = g.div(g.op("ReduceSum", [g.mul(seg, seg), g.ints(2)], keepdims=0), g.scalar(float(frame_len)))
    spec = g.slice(g.rdft(g.mul(seg, g.const(tables["window"], np.float32)), nfft), 0, half + 1, 2)
    re, im = g.take(spec, 0, 3), g.take(spec, 1, 3)
    mag = g.op("Sqrt", [g.add(g.mul(re, re), g.mul(im, im))])

    # Keep the lobes of the peaks (two bins either side), then the 3-point smoothing of bins 1..half-1.
    mid, left, right = g.slice(mag, 1, half, 2), g.slice(mag, 0, half - 1, 2), g.slice(mag, 2, half + 1, 2)
    is_peak = g.cast(g.op("And", [g.op("Greater", [mid, left]), g.op("GreaterOrEqual", [mid, right])]), T.FLOAT)
    lobes = g.op("MaxPool", [g.op("Pad", [is_peak, g.ints(0, 0, 1, 0, 0, 1)])], kernel_shape=[5], pads=[2, 2], strides=[1])
    peaks = g.mul(mag, lobes)
    smooth = g.add(g.add(g.mul(g.slice(peaks, 0, half - 1, 2), g.scalar(0.25)), g.mul(g.slice(peaks, 1, half, 2), g.scalar(0.5))),
                   g.mul(g.slice(peaks, 2, half + 1, 2), g.scalar(0.25)))
    mag = g.op("Concat", [g.slice(mag, 0, 1, 2), smooth, g.slice(mag, half, half + 1, 2)], axis=2)

    # Log-frequency spectrum and subharmonic sum: the library's matrix.
    matrix = np.asarray(tables["sumMatrix"]).reshape(rows, half + 1)
    H = g.op("MatMul", [mag, g.const(matrix.T, np.float32)])

    # Candidates: local maxima above 0.3 of the frame's best, refined by a parabola.
    best = g.op("Relu", [g.op("ReduceMax", [H], axes=[2], keepdims=1)])
    hm, hc, hp = g.slice(H, 0, rows - 2, 2), g.slice(H, 1, rows - 1, 2), g.slice(H, 2, rows, 2)
    is_cand = g.op("And", [g.op("And", [g.op("Greater", [hc, hm]), g.op("GreaterOrEqual", [hc, hp])]),
                           g.op("And", [g.op("Greater", [hc, g.mul(best, g.scalar(0.3))]), g.op("Greater", [best, g.scalar(0.0)])])])
    den = g.add(g.sub(hm, g.mul(hc, g.scalar(2.0))), hp)
    curved = g.op("Less", [den, g.scalar(0.0)])
    slope = g.sub(hm, hp)
    d = g.op("Where", [curved, g.div(g.mul(slope, g.scalar(0.5)), g.op("Where", [curved, den, g.scalar(-1.0)])), g.scalar(0.0)])
    peak = g.sub(hc, g.mul(g.mul(slope, g.scalar(0.25)), d))
    rel = g.div(peak, g.op("Max", [best, g.scalar(1e-30)]))
    s = g.add(g.const(grid["sLo"] + (grid["kMin"] + 1 + np.arange(rows - 2)) / 48, np.float32), g.div(d, g.scalar(48.0)))
    f = g.op("Exp", [g.mul(s, g.scalar(math.log(2)))])

    # Periodicity: the frame against itself `lag` samples later, lag = round(sr / f).
    max_lag = math.ceil(sr / grid["fmin"]) + 1
    seg_len = corr + max_lag
    padded = g.op("Pad", [y, g.ints(0, corr >> 1, 0, seg_len)])
    xy = g.frame_correlate(padded, hop, count, corr, max_lag + 1)
    energy = g.window_energy(padded, hop, count, corr, max_lag + 1)
    xx = g.slice(energy, 0, 1, 2)
    live = g.op("And", [g.op("Greater", [xx, g.scalar(0.0)]), g.op("Greater", [energy, g.scalar(0.0)])])
    nc = g.op("Where", [live, g.op("Relu", [g.div(xy, g.op("Sqrt", [g.op("Max", [g.mul(xx, energy), g.scalar(1e-37)])]))]), g.scalar(0.0)])
    lag = g.op("Floor", [g.add(g.div(g.scalar(float(sr)), f), g.scalar(0.5))])
    lag = g.cast(g.op("Clip", [lag, g.scalar(0.0), g.scalar(float(max_lag))]), T.INT64)
    chosen = g.cast(is_cand, T.FLOAT)
    points, slots = rows - 2, -(-(rows - 2) // 2)

    def paired(values: str) -> str:
        kept = g.mul(values, chosen)
        if points % 2:
            kept = g.op("Pad", [kept, g.ints(0, 0, 0, 0, 0, 1)])
        return g.op("ReduceSum", [g.op("Reshape", [kept, g.ints(0, 0, slots, 2)]), g.ints(3)], keepdims=0)

    return paired(f), paired(rel), paired(g.op("GatherElements", [nc, lag], axis=2)), levels, count, slots


SIZE = 2048
HOP = 512


def power_frames(g: Graph, y: str, n: int):
    """bench/metrics.ts powerFrames, the frames: 2048 points, Hann, hop 512 -> [B, F, 2048], F."""
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(SIZE) / SIZE)
    count = (n - SIZE) // HOP + 1
    return g.mul(g.frames(y, SIZE, np.arange(count) * HOP), g.const(hann, np.float32)), count


def power_db(g: Graph, seg: str) -> str:
    """bench/metrics.ts powerFrames, the spectra: power in dB [B, F, 1025]."""
    spec = g.slice(g.rdft(seg, SIZE), 0, SIZE // 2 + 1, 2)
    re, im = g.take(spec, 0, 3), g.take(spec, 1, 3)
    power = g.add(g.add(g.mul(re, re), g.mul(im, im)), g.scalar(1e-12))
    return g.mul(g.op("Log", [power]), g.scalar(10 / math.log(10)))


def frame_distance(g: Graph, a: str, b: str, k_max: int) -> str:
    """bench/metrics.ts lsdFromDb, one frame: the RMS dB difference over bins 1..k_max (a and b: those bins only)."""
    diff = g.sub(a, b)
    return g.op("Sqrt", [g.div(g.op("ReduceSum", [g.mul(diff, diff), g.ints(2)], keepdims=0), g.scalar(float(k_max)))])


def compared(g: Graph, db: str, sr: int, lifter, max_hz: float) -> str:
    """The dB spectra a distance compares over bins 1..k_max: liftered for the envelope, as they are for the LSD."""
    k = k_max(sr, max_hz)
    return g.slice(db, 1, k + 1, 2) if lifter is None else g.op("MatMul", [db, g.const(lifter_matrix(sr, lifter)[:, 1:k + 1], np.float32)])


# The two distances: lifter (s), highest frequency (Hz).
ENVELOPE = (0.0015, 5000)
LSD = (None, 8000)


def lifter_matrix(sr: int, lifter_seconds: float) -> np.ndarray:
    """bench/metrics.ts liftered as a matrix (it is linear): the dB spectrum [.., SIZE / 2 + 1] times this is the spectrum
    of its cepstrum cut at the lifter. Made in doubles from the library's steps: the spectrum mirrored to a real even
    sequence, its DFT's real part (the cepstrum, times SIZE), cut, and the real part of that one's DFT over SIZE."""
    n0 = max(4, math.floor(lifter_seconds * sr))
    keep = np.ones(SIZE)
    keep[n0:SIZE - n0 + 1] = 0
    db = np.eye(SIZE // 2 + 1)
    full = np.concatenate([db, db[:, SIZE // 2 - 1:0:-1]], axis=1)
    cep = np.fft.fft(full, axis=1).real * keep
    return np.fft.fft(cep, axis=1).real[:, :SIZE // 2 + 1] / SIZE


def k_max(sr: int, max_hz: float) -> int:
    return min(SIZE // 2, math.floor(max_hz * SIZE / sr))


def build(sr: int, out: str) -> None:
    with open(os.path.join(out, "tables_%d.json" % sr), encoding="ascii") as file:
        tables = json.load(file)
    n, batch = tables["maxSamples"], tables["batch"]
    y_info = h.make_tensor_value_info("y", T.FLOAT, [batch, n])
    x_info = h.make_tensor_value_info("x", T.FLOAT, [1, n])

    g = Graph()
    picks, rms, frames = yin(g, "y", sr, n, tables["yin"]["fmin"], tables["yin"]["fmax"])
    peak, e0, hnr_frames = hnr(g, "y", sr, n)
    # The envelope distance to the clip's input rides along: a graph of its own would upload the signal again.
    lifter, max_hz = ENVELOPE
    seg, power_count = power_frames(g, "y", n)
    diff = frame_distance(g, "ref", compared(g, power_db(g, seg), sr, lifter, max_hz), k_max(sr, max_hz))
    ref_info = h.make_tensor_value_info("ref", T.FLOAT, [1, power_count, k_max(sr, max_hz)])
    g.save(os.path.join(out, "analysis_%d.onnx" % sr), [y_info, ref_info],
           [(picks, "picks", [batch, frames, 5]), (rms, "rms", [batch, frames]), (peak, "hnr", [batch, hnr_frames]), (e0, "e0", [batch, hnr_frames]),
            (diff, "envelope", [batch, power_count])])

    # The input's side of both distances, once per clip: its spectra over the bins compared, and its frames' energy.
    g = Graph()
    seg, frames = power_frames(g, "x", n)
    db = power_db(g, seg)
    outputs = [(compared(g, db, sr, lifter, max_hz), name, [1, frames, k_max(sr, max_hz)]) for name, (lifter, max_hz) in (("envelope", ENVELOPE), ("lsd", LSD))]
    outputs.append((g.op("ReduceSum", [g.mul(seg, seg), g.ints(2)], keepdims=0), "energy", [1, frames]))
    g.save(os.path.join(out, "reference_%d.onnx" % sr), [x_info], outputs)

    g = Graph()
    lifter, max_hz = LSD
    seg, frames = power_frames(g, "y", n)
    ref_info = h.make_tensor_value_info("ref", T.FLOAT, [1, frames, k_max(sr, max_hz)])
    g.save(os.path.join(out, "lsd_%d.onnx" % sr), [ref_info, y_info],
           [(frame_distance(g, "ref", compared(g, power_db(g, seg), sr, lifter, max_hz), k_max(sr, max_hz)), "diff", [batch, frames])])

    g = Graph()
    f, rel, nc, levels, frames, points = shs(g, "y", "length", sr, n, tables["shs"])
    g.save(os.path.join(out, "shs_%d.onnx" % sr), [y_info, h.make_tensor_value_info("length", T.INT64, [])],
           [(f, "f", [batch, frames, points]), (rel, "rel", [batch, frames, points]), (nc, "nc", [batch, frames, points]), (levels, "levels", [batch, frames])])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(".scratch", "models", "gpu-dsp"))
    ap.add_argument("--rates", default="44100,48000")
    args = ap.parse_args()
    for sr in (int(r) for r in args.rates.split(",")):
        build(sr, args.out)


if __name__ == "__main__":
    main()
