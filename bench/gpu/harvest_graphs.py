"""harvest_graphs.py - WORLD's Harvest f0 estimator (src/world/harvest.ts) as ONNX graphs for the GPU.

    node --experimental-strip-types --no-warnings bench/gpu/tables.ts   # first: the library's tables
    <python> bench/gpu/harvest_graphs.py [--out .scratch/models/gpu-dsp] [--rates 44100,48000]

Writes, per sample rate, the two graphs bench/gpu/harvest.ts runs on
DirectML. Shapes are fixed, as in graphs.py: L samples of the decimated
signal (the bench's longest clip), F frames of 1 ms, 152 channels, M
candidate evaluations per refinement run.

  harvest_bank_<sr>.onnx     y [1, L], length [], group [] -> raw
                             [channels / groups, F]: getFilteredSignal,
                             fourZeroCrossings and f0CandidateContour for
                             the channels of one group (the tables' `groups`
                             runs per signal: the graph's GPU memory goes
                             with its channel count). y is the
                             library's decimated signal with its mean
                             removed (getWaveformAndSpectrum, on the CPU:
                             the decimator is a recursive filter), zeros
                             after `length` samples. raw is 0 where a
                             channel has no f0.
  harvest_refine_<sr>.onnx   y [1, L], length [], rows [M, 9] -> out [M, 7]:
                             refinedF0's sums for M windows: the refined f0
                             and the instantaneous frequency at each of the 6
                             harmonics (from which bench/gpu/harvest.ts takes
                             the score of every candidate that shares the
                             window). A row is start, baseLength, phase,
                             k1..k6: the first sample of the window
                             (basicIndex - 1), its length, the window's phase
                             origin in samples (basicIndex - 1 - position *
                             fs), and per harmonic the DFT bin on a circle of
                             `circle` points (idx * circle / fftSize; 0 for a
                             harmonic above fs / 2, whose output means
                             nothing). bench/gpu/harvest.ts computes these
                             integers in the library's doubles. Unused rows:
                             0, 1, 0, 1, 0 * 5.

Differences from the TypeScript:
  - float32 arithmetic (the library's is float64). Positions are kept as an
    integer sample plus a fraction, so intervals between zero crossings keep
    float32's full relative precision;
  - the band-pass is a convolution with the filters' taps instead of a
    product of spectra: the same sum (the library's DFT is long enough for
    its circular convolution not to wrap);
  - zero crossings go to a fixed list per channel and kind by their rank (a
    running count of crossings); the list has a slot per sample, twice what a
    signal can fill, and positions without a crossing all write the last one;
  - interp1's segment search is a lookup of the running count at the frame's
    sample, then one comparison; the engine's end of the signal bounds the
    count of crossings instead of masking them;
  - refinedF0's twiddles are read from one table on a circle of `circle`
    points (every DFT size it uses divides that), a row per bin, and its
    window differences are taken on the zero-padded window, which gives the
    library's one-sided ends.
"""

import argparse
import json
import math
import os

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h

from graphs import Graph

KINDS = 4
# Samples per block of the bank's running count of crossings.
BLOCK = 128
HARMONICS = 6
SAFEGUARD = 1e-12


def band_pass_taps(boundaries, halves, fs: float) -> np.ndarray:
    """getFilteredSignal's filters, [channels, 1, 2 * max(halves) + 1], each centred."""
    reach = max(halves)
    taps = np.zeros((len(boundaries), 1, 2 * reach + 1))
    for c, (f, half) in enumerate(zip(boundaries, halves)):
        n = 2 * half + 1
        t = np.arange(n) / (n - 1)
        nuttall = 0.355768 - 0.487396 * np.cos(2 * math.pi * t) + 0.144232 * np.cos(4 * math.pi * t) - 0.012604 * np.cos(6 * math.pi * t)
        i = np.arange(-half, half + 1)
        taps[c, 0, reach - half:reach + half + 1] = nuttall * np.cos(2 * math.pi * f * i / fs)
    return taps


def bank(g: Graph, y: str, length: str, group: str, t: dict) -> str:
    """Stages 1-2 of harvestGeneralBody after the decimation, for channel group `group` -> raw [channels / groups, frames]."""
    fs, L, frames = t["fs"], t["samples"], t["frames"]
    boundaries = np.asarray(t["boundaries"])
    channels = len(boundaries) // t["groups"]
    if channels * t["groups"] != len(boundaries):
        raise ValueError("%d channels do not split into %d groups" % (len(boundaries), t["groups"]))
    chosen = g.op("Add", [g.mul(group, g.scalar(channels, np.int64)), g.const(np.arange(channels), np.int64)])
    rows = KINDS * channels
    reach = max(t["halves"])
    # A crossing needs a positive sample and then one at or below zero: at most one every two samples.
    # DirectML's ScatterElements takes no more updates than the list is long, so the list has L slots; the last is spare.
    cap = L - 1

    # filtered[n] = sum_i taps[i] * y[n + 1 + i] (the library reads its convolution from half + 1 on).
    padded = g.op("Pad", [g.op("Unsqueeze", [y, g.ints(0)]), g.ints(0, 0, reach - 1, 0, 0, reach + 1)])
    taps = g.op("Gather", [g.const(band_pass_taps(boundaries, t["halves"], fs), np.float32), chosen], axis=0)
    s = g.op("Squeeze", [g.op("Conv", [padded, taps]), g.ints(0)])
    # fourZeroCrossings: s and its slope (peaks and dips), each falling through zero and rising through it.
    # The rows are [s falling, slope falling, s rising, slope rising], `channels` of each.
    slope = g.op("Pad", [g.sub(g.slice(s, 1, L, 1), g.slice(s, 0, L - 1, 1)), g.ints(0, 0, 0, 1)])
    x = g.op("Concat", [s, slope], axis=0)

    # zeroCrossingEngine on x and on -x: an edge at i + 1 where x[i] > 0 >= x[i + 1], or x[i] < 0 <= x[i + 1].
    def leaving(side: str) -> str:
        return g.op("And", [g.slice(side, 0, L - 1, 1), g.op("Not", [g.slice(side, 1, L, 1)])])

    edge = g.op("Concat", [leaving(g.op("Greater", [x, g.scalar(0.0)])), leaving(g.op("Less", [x, g.scalar(0.0)]))], axis=0)
    # through[:, i]: edges up to i + 1. A running sum in two levels, each a product with a triangle of ones
    # (DirectML's CumSum over an axis this long took 24 ms, this takes 4).
    blocks = -(-(L - 1) // BLOCK)
    marks = g.op("Reshape", [g.op("Pad", [g.cast(edge, T.FLOAT), g.ints(0, 0, 0, blocks * BLOCK - (L - 1))]), g.ints(rows, blocks, BLOCK)])
    within = g.op("MatMul", [marks, g.const(np.triu(np.ones((BLOCK, BLOCK))), np.float32)])
    earlier = g.op("MatMul", [g.op("ReduceSum", [marks, g.ints(2)], keepdims=0), g.const(np.triu(np.ones((blocks, blocks)), 1), np.float32)])
    through = g.op("Reshape", [g.add(within, g.op("Unsqueeze", [earlier, g.ints(2)])), g.ints(rows, blocks * BLOCK)])
    slot = g.cast(g.op("Where", [edge, g.sub(g.slice(through, 0, L - 1, 1), g.scalar(1.0)), g.scalar(float(cap))]), T.INT32)
    # The engine stops at the signal's end: its edges lie below `length`, the slope's (one sample fewer) below length - 1.
    # Edges after that stay in the lists, past the ones counted here.
    ends = g.cast(g.op("Relu", [g.add(g.cast(length, T.FLOAT), g.const([-2, -3], np.float32))]), T.INT32)
    counts = g.op("Gather", [through, ends], axis=1)
    total = g.op("Where", [g.const(np.tile(np.repeat([False, True], channels), 2)[:, None], np.bool_), g.slice(counts, 1, 2, 1), g.slice(counts, 0, 1, 1)])
    # The fine position of an edge e is e + fraction, fraction = x[e - 1] / (x[e - 1] - x[e]), the same for x and -x.
    before, after = g.slice(x, 0, L - 1, 1), g.slice(x, 1, L, 1)
    fraction = g.div(before, g.sub(before, after))
    sample = g.op("Expand", [g.const(np.arange(1, L)[None, :], np.float32), g.ints(rows, L - 1)])
    empty = g.op("Expand", [g.scalar(0.0), g.ints(rows, cap + 1)])
    edges = g.op("ScatterElements", [empty, slot, sample], axis=1)
    fractions = g.op("ScatterElements", [empty, slot, g.op("Concat", [fraction, fraction], axis=0)], axis=1)

    def crossing(index: str):
        """The sample and fraction of each row's crossing number `index` [rows, frames] (floats)."""
        at = g.cast(g.op("Clip", [index, g.scalar(0.0), g.scalar(float(cap))]), T.INT32)
        return g.op("GatherElements", [edges, at], axis=1), g.op("GatherElements", [fractions, at], axis=1)

    # interp1 of the intervals (fs / spacing of two crossings, located at their midpoint) at the frame positions.
    positions = np.asarray(t["positions"])
    whole = np.floor(positions)
    p2 = g.const(2 * whole[None, :], np.float32)
    f2 = g.const(2 * (positions - whole)[None, :], np.float32)
    # Crossings surely at or before the frame: those with an edge below its sample. Midpoints at or before it:
    # one fewer, plus the next if it is (the one after lies beyond: edges are two samples apart).
    surely = g.mul(g.op("Gather", [through, g.const(np.maximum(whole - 2, 0), np.int32)], axis=1), g.const((whole >= 2)[None, :], np.float32))
    e0, r0 = crossing(g.sub(surely, g.scalar(1.0)))
    e1, r1 = crossing(surely)
    reached = g.op("LessOrEqual", [g.add(g.sub(g.add(e0, e1), p2), g.sub(g.add(r0, r1), f2)), g.scalar(0.0)])
    exists = g.op("And", [g.op("GreaterOrEqual", [surely, g.scalar(1.0)]), g.op("Less", [surely, total])])
    midpoints = g.add(g.op("Relu", [g.sub(surely, g.scalar(1.0))]), g.cast(g.op("And", [reached, exists]), T.FLOAT))
    # histc: the segment k (1-based) with midpoint k - 1 at or before the frame, within the total - 1 midpoints.
    k = g.op("Max", [g.op("Min", [midpoints, g.sub(total, g.scalar(2.0))]), g.scalar(1.0)])
    e0, r0 = crossing(g.sub(k, g.scalar(1.0)))
    e1, r1 = crossing(k)
    e2, r2 = crossing(g.add(k, g.scalar(1.0)))
    first = g.add(g.sub(e1, e0), g.sub(r1, r0))
    second = g.add(g.sub(e2, e1), g.sub(r2, r1))
    y0, y1 = g.div(g.scalar(fs), first), g.div(g.scalar(fs), second)
    # (position - midpoint 0) / (midpoint 1 - midpoint 0), both doubled.
    along = g.div(g.add(g.sub(g.sub(p2, e0), e1), g.sub(g.sub(f2, r0), r1)), g.add(first, second))
    contour = g.add(y0, g.mul(along, g.sub(y1, y0)))

    # f0CandidateContour: the mean of the four, kept within 10 % of the channel and the f0 range,
    # and only where every kind has more than two intervals.
    mean = g.mul(g.op("ReduceSum", [g.op("Reshape", [contour, g.ints(KINDS, channels, frames)]), g.ints(0)], keepdims=0), g.scalar(0.25))
    fewest = g.op("ReduceMin", [g.op("Reshape", [total, g.ints(KINDS, channels, 1)])], axes=[0], keepdims=0)
    upper = g.op("Gather", [g.const(np.minimum(boundaries * 1.1, t["f0Ceil"])[:, None], np.float32), chosen], axis=0)
    lower = g.op("Gather", [g.const(np.maximum(boundaries * 0.9, t["f0Floor"])[:, None], np.float32), chosen], axis=0)
    keep = g.op("And", [g.op("And", [g.op("LessOrEqual", [mean, upper]), g.op("GreaterOrEqual", [mean, lower])]),
                        g.op("Greater", [fewest, g.scalar(3.0)])])
    return g.op("Where", [keep, mean, g.scalar(0.0)])


def refine(g: Graph, y: str, length: str, rows: str, t: dict) -> str:
    """refinedF0 up to the harmonics' frequencies, for the windows of `rows` [M, 9] -> [M, 7]: refined f0, 6 instantaneous frequencies."""
    fs, L, width, circle = t["fs"], t["samples"], t["window"], t["circle"]
    column = lambda a, b: g.slice(rows, a, b, 1)
    start, base, phase, bins = column(0, 1), column(1, 2), column(2, 3), column(3, 3 + HARMONICS)
    i = g.const(np.arange(width)[None, :], np.float32)
    active = g.cast(g.op("Less", [i, base]), T.FLOAT)

    # The Blackman window around the position, and its central differences (one-sided at the ends).
    c = g.op("Cos", [g.mul(g.div(g.add(phase, i), base), g.scalar(2 * math.pi))])
    window = g.mul(g.add(g.add(g.mul(c, g.scalar(0.5)), g.scalar(0.34)), g.mul(g.mul(c, c), g.scalar(0.16))), active)
    wide = g.op("Pad", [window, g.ints(0, 1, 0, 1)])
    change = g.mul(g.mul(g.sub(g.slice(wide, 0, width, 1), g.slice(wide, 2, width + 2, 1)), g.scalar(0.5)), active)
    last = g.sub(g.cast(length, T.FLOAT), g.scalar(1.0))
    index = g.cast(g.op("Min", [g.op("Max", [g.add(start, i), g.scalar(0.0)]), last]), T.INT32)
    v = g.op("Gather", [g.op("Reshape", [y, g.ints(L)]), index], axis=0)
    ab = g.op("Concat", [g.op("Unsqueeze", [g.mul(v, window), g.ints(2)]), g.op("Unsqueeze", [g.mul(v, change), g.ints(2)])], axis=2)

    # The DFT bins at the harmonics: sample i of bin k turns by k * i points of the circle, and bins reach half of it.
    # One row of cosines and one of sines per bin; each harmonic takes its bin's two.
    turn = (np.arange(circle // 2 + 1)[:, None] * np.arange(width)[None, :]) % circle
    angle = 2 * math.pi * turn / circle
    twiddles = g.const(np.stack([np.cos(angle), np.sin(angle)], axis=1), np.float32)
    kernels = g.op("Reshape", [g.op("Gather", [twiddles, g.cast(bins, T.INT32)], axis=0), g.ints(0, 2 * HARMONICS, width)])
    sums = g.op("Reshape", [g.op("MatMul", [kernels, ab]), g.ints(0, HARMONICS, 4)])
    # M = mr + i * mi for the window, D = dr + i * di for its differences; mi and di are minus the sine sums.
    mr, dr, ms, ds = (g.take(sums, n, 2) for n in range(4))
    power = g.add(g.mul(mr, mr), g.mul(ms, ms))
    cross = g.sub(g.mul(ms, dr), g.mul(mr, ds))
    silent = g.op("Equal", [power, g.scalar(0.0)])
    shift = g.div(cross, g.op("Where", [silent, g.scalar(1.0), power]))
    instantaneous = g.add(g.mul(bins, g.scalar(fs / circle)), g.mul(shift, g.scalar(fs / 2 / math.pi)))
    instantaneous = g.op("Where", [silent, g.scalar(0.0), instantaneous])

    used = g.cast(g.op("Greater", [bins, g.scalar(0.0)]), T.FLOAT)
    order = g.const(np.arange(1, HARMONICS + 1)[None, :], np.float32)
    amplitude = g.mul(g.op("Sqrt", [power]), used)
    over = lambda x: g.op("ReduceSum", [x, g.ints(1)], keepdims=1)
    refined = g.div(over(g.mul(amplitude, instantaneous)), g.add(over(g.mul(amplitude, order)), g.scalar(SAFEGUARD)))
    return g.op("Concat", [refined, instantaneous], axis=1)


def build(sr: int, out: str) -> None:
    with open(os.path.join(out, "tables_%d.json" % sr), encoding="ascii") as file:
        t = json.load(file)["harvest"]
    L, slots = t["samples"], t["slots"]
    info = lambda name, kind, shape: h.make_tensor_value_info(name, kind, shape)

    g = Graph()
    raw = bank(g, "y", "length", "group", t)
    g.save(os.path.join(out, "harvest_bank_%d.onnx" % sr),
           [info("y", T.FLOAT, [1, L]), info("length", T.INT64, []), info("group", T.INT64, [])],
           [(raw, "raw", [len(t["boundaries"]) // t["groups"], t["frames"]])])

    g = Graph()
    refined = refine(g, "y", "length", "rows", t)
    g.save(os.path.join(out, "harvest_refine_%d.onnx" % sr),
           [info("y", T.FLOAT, [1, L]), info("length", T.INT64, []), info("rows", T.FLOAT, [slots, 3 + HARMONICS])],
           [(refined, "out", [slots, 1 + HARMONICS])])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(".scratch", "models", "gpu-dsp"))
    parser.add_argument("--rates", default="44100,48000")
    args = parser.parse_args()
    for sr in (int(r) for r in args.rates.split(",")):
        build(sr, args.out)


if __name__ == "__main__":
    main()
