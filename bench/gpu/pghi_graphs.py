"""pghi_graphs.py - the PGHI phase vocoder (src/phaseVocoder.ts with phase 'pghi', src/pghi.ts) as ONNX graphs for the GPU.

    node --experimental-strip-types --no-warnings bench/gpu/tables.ts   # first: the library's tables and random phases
    <python> bench/gpu/pghi_graphs.py [--out .scratch/models/gpu-dsp] [--rates 44100,48000]

Writes, per sample rate and size of pv_graphs.py, pghi_r<maxRatio>_<sr>.onnx:
pvShift(x, sr, ratio, { preserveFormants: true, phase: 'pghi' }). The inputs,
the output and everything but the phases are pv_graphs.py's (analysis,
envelope correction, overlap-add, resampler); bench/gpu/pv.ts plans both.

How the heap integration of one frame becomes parallel. The heap pops its
entries in falling order of the level they are reached at: a previous-frame
entry at its key sPrev[c], a current-frame entry at the smaller of its key
sCur[c] and the level its bin was assigned at. Along the bins this is a
widest path, so a bin is reached from the left at
    L(c) = min(sCur[c], max(sPrev[c], L(c - 1)))
(-inf at bins below the tolerance, which never enter the heap), from the
right at R(c) likewise, and it takes its phase from whichever of sPrev[c]
(its own previous-frame entry: the trapezoid on dt), L(c - 1) and R(c + 1)
is largest. Each map v -> min(a, max(b, v)) is a clamp, clamps compose into
clamps, and L and R are running compositions (log2(B) doubling rounds). A
bin reached from a neighbour is reached along a run of such bins from the
nearest bin on that side that took its own entry (its root), so its phase is
the root's plus G[c] - G[root], G the running sum of the trapezoid on df.
Ties go to the left neighbour, then the right, then the bin's own entry:
a run whose previous frame is all zeros grows from its lowest bin, as the
heap's does. Over frames, a frame is the map c -> root (the bins below the
tolerance and frame 0 to a spare bin of phase 0) with the phase it adds;
pairs compose like pv_graphs.py's rotations, in unit complex numbers. The
bins below the tolerance read PghiIntegrator's random phases
(pghi_random_<sr>.f32 from tables.ts) at their running count in frame order.

Differences from the TypeScript: float32 arithmetic (a comparison of two
levels decided below float32's resolution can change a bin's root), ties
between equal levels after the first run of a frame (the heap breaks them by
its layout), atan2 from Atan.
"""

import argparse
import json
import math
import os

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h

from graphs import RUN_BLOCK, Graph
from pv_graphs import BIG, analysis, angle, cmul, corrected, neighbours, resample, shift, synthesis


def princ(g: Graph, c: str, s: str) -> str:
    """princArg of the angle of (c, s): angle()'s pi is -pi there (bins 0 and N/2 are real, so their phase
    differences are 0 or exactly +/- pi, and princArg rounds pi / 2 pi up)."""
    a = angle(g, c, s)
    return g.op("Where", [g.op("GreaterOrEqual", [a, g.scalar(math.pi)]), g.scalar(-math.pi), a])


def derivatives(g: Graph, u, p: dict):
    """pvStretch's phaseDerivatives -> (dt - omega, df) [1, K, B] for the analysis phases u = e^(i phA)."""
    size, hop, frames = p["fftSize"], p["hop"], p["frames"]
    half = size // 2
    bins = half + 1
    b = np.arange(bins)[None, None, :]
    k = np.arange(frames)[None, :, None]
    ha = g.op("Reshape", ["ha", g.ints(1, frames, 1)])
    # The backward difference princArg(phA_k - phA_(k-1) - omega * Ha) / Ha, omega * Ha exact as in pv_graphs.py.
    # Frame 0 has none: a previous phase of 0 keeps it finite (it is weighted by 0).
    prev = (shift(g, u[0], 1, frames, 1.0, axis=1), shift(g, u[1], 1, frames, 0.0, axis=1))
    turns = g.mul(g.const(b, np.float32), ha)
    turns = g.sub(turns, g.mul(g.op("Floor", [g.mul(turns, g.scalar(1.0 / size))]), g.scalar(float(size))))
    theta = g.mul(turns, g.scalar(2 * math.pi / size))
    step = cmul(g, u, (prev[0], g.op("Neg", [prev[1]])))
    step = cmul(g, step, (g.op("Cos", [theta]), g.op("Neg", [g.op("Sin", [theta])])))
    back = g.div(princ(g, step[0], step[1]), ha)
    # Frame k's forward difference is frame k + 1's backward one; a frame has a next one while k * Hs < Lo + N.
    ahead = shift(g, back, -1, frames, 0.0, axis=1)
    has_back = g.const((k >= 1).astype(np.float32), np.float32)
    has_next = g.cast(g.op("Less", [g.const(k * hop, np.float32), g.add("length", g.scalar(float(size)))]), T.FLOAT)
    count = g.op("Max", [g.add(has_back, has_next), g.scalar(1.0)])
    dev = g.div(g.add(g.mul(back, has_back), g.mul(ahead, has_next)), count)
    # alpha = Hs / (((hb || hf) + (hf || hb)) / 2).
    hf = shift(g, ha, -1, frames, float(hop), axis=1)
    one = g.op("Where", [g.op("Greater", [has_back, g.scalar(0.5)]), ha, hf])
    other = g.op("Where", [g.op("Greater", [has_next, g.scalar(0.5)]), hf, ha])
    alpha = g.div(g.scalar(2.0 * hop), g.add(one, other))
    # princArg(phC[m + 1] - phC[m]) with phC = phA + pi m: the angle of -u[m + 1] conj(u[m]).
    lo = (g.slice(u[0], 0, half, 2), g.slice(u[1], 0, half, 2))
    hi = (g.slice(u[0], 1, bins, 2), g.slice(u[1], 1, bins, 2))
    z = cmul(g, hi, (lo[0], g.op("Neg", [lo[1]])))
    d = princ(g, g.op("Neg", [z[0]]), g.op("Neg", [z[1]]))
    # df[m]: the mean of the differences either side, the one there is at either end.
    left = np.full(bins, 0.5)
    left[0], left[half] = 0.0, 1.0
    below = g.mul(g.op("Pad", [d, g.ints(0, 0, 1, 0, 0, 0)]), g.const(left[None, None, :], np.float32))
    above = g.mul(g.op("Pad", [d, g.ints(0, 0, 0, 0, 0, 1)]), g.const(left[::-1].copy()[None, None, :], np.float32))
    return dev, g.mul(g.add(below, above), alpha)


def reach(g: Graph, low: str, high: str, bins: int, d0: int) -> str:
    """The running composition of the clamps v -> min(high, max(low, v)) from bin 0 up (d0 = 1) or from the top
    down (d0 = -1), applied to -inf: the level each bin is reached at from that side."""
    d = 1
    while True:
        inner_low = shift(g, low, d * d0, bins, -BIG)
        if d * 2 >= bins:
            return g.op("Min", [high, g.op("Max", [low, inner_low])])
        inner_high = shift(g, high, d * d0, bins, BIG)
        low, high = g.op("Min", [high, g.op("Max", [low, inner_low])]), g.op("Min", [high, g.op("Max", [low, inner_high])])
        d *= 2


def phases(g: Graph, smag: str, u, p: dict, random: np.ndarray):
    """The synthesis phases as unit complex numbers e^(i (phS - pi b)) [1, K, B]."""
    size, hop, frames = p["fftSize"], p["hop"], p["frames"]
    half = size // 2
    bins = half + 1
    b = np.arange(bins)
    k = np.arange(frames)[None, :, None]
    dev, df = derivatives(g, u, p)
    s_prev = shift(g, smag, 1, frames, 0.0, axis=1)
    peak = g.op("ReduceMax", [g.op("Max", [smag, s_prev])], axes=[2], keepdims=1)
    todo = g.op("Greater", [smag, g.mul(peak, g.scalar(p["pghiTolerance"]))])
    # A bin's clamp: to [min(sPrev, sCur), sCur], or to -inf below the tolerance.
    high = g.op("Where", [todo, smag, g.scalar(-BIG)])
    low = g.op("Where", [todo, g.op("Min", [s_prev, smag]), g.scalar(-BIG)])
    from_below = shift(g, reach(g, low, high, bins, 1), 1, bins, -BIG)
    from_above = shift(g, reach(g, low, high, bins, -1), -1, bins, -BIG)
    left = g.op("And", [g.op("GreaterOrEqual", [from_below, s_prev]), g.op("GreaterOrEqual", [from_below, from_above])])
    right = g.op("And", [g.op("Greater", [from_above, s_prev]), g.op("Greater", [from_above, from_below])])
    root = g.op("And", [todo, g.op("Not", [g.op("Or", [left, right])])])
    below, above = neighbours(g, g.cast(root, T.FLOAT), frames, bins, exists=False)
    source = g.cast(g.op("Where", [left, below, g.op("Where", [right, above, g.const(b[None, None, :], np.float32)])]), T.INT32)
    # G[c] = sum_(j < c) (df[j] + df[j + 1]) / 2.
    trapezoid = g.mul(g.add(g.slice(df, 0, half, 2), g.slice(df, 1, bins, 2)), g.scalar(0.5))
    big_g = g.op("Pad", [g.running_sum(trapezoid, half, 3, RUN_BLOCK), g.ints(0, 0, 1, 0, 0, 0)])
    # A root's step: hop / 2 * (dt_(k-1) + dt_k) = hop * omega + hop / 2 * (dev_(k-1) + dev_k), hop * omega exact.
    whole = 2 * math.pi * ((b * hop) % size) / size
    rooted = g.add(g.mul(g.add(shift(g, dev, 1, frames, 0.0, axis=1), dev), g.scalar(hop / 2)), g.const(whole[None, None, :], np.float32))
    turn = g.add(g.op("GatherElements", [g.sub(rooted, big_g), source], axis=2), big_g)
    # The bins below the tolerance draw at their running count in frame order (frame 0 draws none).
    later = g.const((k >= 1).astype(np.float32), np.float32)
    draws = g.mul(g.sub(g.scalar(1.0), g.cast(todo, T.FLOAT)), later)
    within = g.sub(g.running_sum(draws, bins, 3, RUN_BLOCK), draws)
    totals = g.op("ReduceSum", [draws, g.ints(2)], keepdims=0)
    before = g.op("Reshape", [g.op("MatMul", [totals, g.const(np.triu(np.ones((frames, frames)), 1), np.float32)]), g.ints(1, frames, 1)])
    table = g.const(random[:frames * bins], np.float32)
    drawn = g.op("Gather", [table, g.cast(g.add(within, before), T.INT32)], axis=0)
    turn = g.op("Where", [todo, turn, drawn])
    # Frame 0 keeps the analysis phases phC = phA + pi b; the spare bin B has phase 0 and maps to itself.
    sign = g.const(np.where(b % 2 == 0, 1.0, -1.0)[None, None, :], np.float32)
    first = g.const(k == 0, np.bool_)
    v = (g.op("Where", [first, g.mul(u[0], sign), g.op("Cos", [turn])]), g.op("Where", [first, g.mul(u[1], sign), g.op("Sin", [turn])]))
    v = (g.op("Pad", [v[0], g.ints(0, 0, 0, 0, 0, 1), g.scalar(1.0)]), g.op("Pad", [v[1], g.ints(0, 0, 0, 0, 0, 1)]))
    spare = g.scalar(bins, np.int32)
    m = g.op("Where", [g.op("Or", [first, g.op("Not", [todo])]), spare, source])
    m = g.op("Pad", [m, g.ints(0, 0, 0, 0, 0, 1), spare])
    # Running composition over frames: frame k's (v, m) with that of frame k - span (all of them reach the spare bin by frame 0).
    span = 1
    while span < frames:
        earlier = (shift(g, v[0], span, frames, 1.0, axis=1), shift(g, v[1], span, frames, 0.0, axis=1))
        v = cmul(g, v, (g.op("GatherElements", [earlier[0], m], axis=2), g.op("GatherElements", [earlier[1], m], axis=2)))
        if span * 2 < frames:
            m = g.op("GatherElements", [shift(g, m, span, frames, bins, axis=1, dtype=np.int32), m], axis=2)
        span *= 2
    return g.mul(g.slice(v[0], 0, bins, 2), sign), g.mul(g.slice(v[1], 0, bins, 2), sign)


def build(sr: int, out: str) -> None:
    with open(os.path.join(out, "tables_%d.json" % sr), encoding="ascii") as file:
        tables = json.load(file)
    random = np.fromfile(os.path.join(out, "pghi_random_%d.f32" % sr), dtype="<f4")
    n = tables["maxSamples"]
    info = lambda name, kind, shape: h.make_tensor_value_info(name, kind, shape)
    for size in tables["pv"]["sizes"]:
        p = dict(tables["pv"], **size)
        frames, bins = p["frames"], p["fftSize"] // 2 + 1
        if len(random) < frames * bins:
            raise ValueError("pghi_random_%d.f32 holds %d phases, the graph draws up to %d: rerun tables.ts" % (sr, len(random), frames * bins))
        inputs = [info("x", T.FLOAT, [1, n]), info("pos", T.INT32, [frames]), info("ha", T.FLOAT, [frames]), info("length", T.FLOAT, []),
                  info("base", T.INT32, [n]), info("frac", T.FLOAT, [n]), info("fc", T.FLOAT, []),
                  info("voiced", T.FLOAT, [frames]), info("left", T.INT32, [frames]), info("right", T.INT32, [frames]), info("last", T.FLOAT, [frames]),
                  info("lo", T.INT32, [bins]), info("hi", T.INT32, [bins]), info("t", T.FLOAT, [bins]), info("gain", T.FLOAT, [bins])]
        g = Graph()
        mag, u = analysis(g, n, p)
        smag = corrected(g, mag, p)
        y = resample(g, synthesis(g, smag, phases(g, smag, u, p, random), p), p)
        g.save(os.path.join(out, "pghi_r%d_%d.onnx" % (p["maxRatio"], sr)), inputs, [(y, "y", [n])])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(".scratch", "models", "gpu-dsp"))
    parser.add_argument("--rates", default="44100,48000")
    args = parser.parse_args()
    for sr in (int(r) for r in args.rates.split(",")):
        build(sr, args.out)


if __name__ == "__main__":
    main()
