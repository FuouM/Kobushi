"""signalsmith_graphs.py - Signalsmith Stretch's pitch shift (src/signalsmith.ts at the bench's options) as ONNX graphs.

    node --experimental-strip-types --no-warnings bench/gpu/tables.ts   # first: the library's tables
    <python> bench/gpu/signalsmith_graphs.py [--out .scratch/models/gpu-dsp] [--rates 44100,48000]

Each block's output spectrum is predicted from the previous block's and,
band after band, from the band below it: a chain over blocks and over bands
that bench/gpu/signalsmith.ts walks on the CPU (the library's
signalsmithPredict). Everything it reads comes from the input, per block,
and the graphs compute that and the synthesis:

  signalsmith_analysis_<sr>.onnx   per block: the half-bin spectrum, the
                 energy smoothing and its peaks, the map of output bands to
                 input bins, the formant envelope and the energy scale, and
                 then the prediction's inputs (SignalsmithBlock): the input
                 read at each mapped bin, its energy, the twists.
                 Inputs: x [n] (zeros after the signal), centre [J + 1]
                 int32 (block centres, the first the block before the first,
                 whose input the first block's twist reads), mult [J] (the
                 transpose factor), limit [J] (the tonality limit, cycles per
                 sample), base [J] (the formant base frequency in bands; 0:
                 the library's estimate from the spectrum, a running average
                 over such blocks). Output: blocks [14, J, bands], the
                 SignalsmithBlock fields in its order.
  signalsmith_synthesis_<sr>.onnx  the output spectra to time, the half-bin
                 shift undone, windowed and overlap-added.
                 Inputs: re, im [J, bands]. Output: y [n].

Block j of the graphs is the library's block first + j (first = -ceil(B /
H)); blocks past a signal's last are computed and land past its end.

Differences from the TypeScript: float32 (a peak whose energy is within
float32's resolution of the smoothed energy can start or end a bin
earlier), the smoothing and the formant envelope's peak-hold as doubling
scans instead of sweeps, atan-free (no phases are taken).
"""

import argparse
import json
import math
import os

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h

from graphs import RUN_BLOCK, Graph

BIG = 3e38
NOISE_FLOOR = 1e-15


def along(g: Graph, x: str, d: int, size: int, fill) -> str:
    """x [J, size] with x[:, b - d] at b (d < 0: x[:, b + |d|]), `fill` entering."""
    if d > 0:
        return g.op("Pad", [g.slice(x, 0, size - d, 1), g.ints(0, d, 0, 0), g.scalar(fill)])
    return g.op("Pad", [g.slice(x, -d, size, 1), g.ints(0, 0, 0, -d), g.scalar(fill)])


def sweep(g: Graph, s: str, bands: int, alpha: float, slew: float, carry: str, down: bool):
    """The smoothing sweep e += (s[b] - e) slew over the bands, downward or upward, from e = carry [J, 1] -> (the smoothed bands, the last e on demand)."""
    y = g.mul(s, g.scalar(slew))
    d = 1
    while d < bands:
        y = g.add(y, g.mul(along(g, y, -d if down else d, bands, 0.0), g.scalar(alpha ** d)))
        d *= 2
    steps = (bands - np.arange(bands)) if down else (np.arange(bands) + 1)
    y = g.add(y, g.mul(carry, g.const((alpha ** steps.astype(np.float64))[None, :], np.float32)))
    end = 0 if down else bands - 1
    return y, (lambda: g.slice(y, end, end + 1, 1))


def hold(g: Graph, m: str, bands: int, factor: str, kind: str) -> str:
    """m[b] = kind(m[b], m[b +/- k] factor^k) over all k: the library's sweeps of m[b] = kind(m[b], e factor), both ways."""
    for down in (True, False):
        d = 1
        while d < bands:
            power = g.op("Pow", [factor, g.scalar(float(d))])
            fill = 0.0 if kind == "Max" else BIG
            other = g.mul(along(g, m, -d if down else d, bands, fill), power)
            if kind == "Min":
                # 0 times an infinite factor (a zero estimate) is NaN in the library, which keeps the value.
                other = g.op("Where", [g.op("IsNaN", [other]), g.scalar(BIG), other])
            m = g.op(kind, [m, other])
            d *= 2
    return m


def segment_sum(g: Graph, v: str, run: str, bands: int) -> str:
    """The running sum of v within each run (run [J, bands] its number, 0 outside runs)."""
    d = 1
    while d < bands:
        same = g.op("Equal", [run, along(g, run, d, bands, -1.0)])
        v = g.add(v, g.op("Where", [same, along(g, v, d, bands, 0.0), g.scalar(0.0)]))
        d *= 2
    return v


def running_max(g: Graph, v: str, bands: int) -> str:
    d = 1
    while d < bands:
        v = g.op("Max", [v, along(g, v, d, bands, 0.0)])
        d *= 2
    return v


def frac(g: Graph, a, pos: str, bands: int):
    """fracC: the bands of complex a = (re, im) [J, bands] read at fractional positions pos [J, bands], 0 outside."""
    lo = g.op("Floor", [pos])
    t = g.sub(pos, lo)
    index = g.cast(lo, T.INT32)

    def at(x: str, i: str) -> str:
        inside = g.op("And", [g.op("GreaterOrEqual", [i, g.scalar(0, np.int32)]), g.op("Less", [i, g.scalar(bands, np.int32)])])
        safe = g.op("Min", [g.op("Max", [i, g.scalar(0, np.int32)]), g.scalar(bands - 1, np.int32)])
        return g.op("Where", [inside, g.op("GatherElements", [x, safe], axis=1), g.scalar(0.0)])

    up = g.add(index, g.scalar(1, np.int32))
    out = []
    for x in a:
        v0 = at(x, index)
        out.append(g.add(v0, g.mul(g.sub(at(x, up), v0), t)))
    return out, (lo, t, index, up, at)


def twist(g: Graph, p, q):
    """p conj(q) for complex pairs."""
    return g.add(g.mul(p[0], q[0]), g.mul(p[1], q[1])), g.sub(g.mul(p[1], q[0]), g.mul(p[0], q[1]))


def analysis(g: Graph, p: dict, n: int):
    size, hop, fft, off, blocks = p["blockSize"], p["interval"], p["fftSize"], p["peak"], p["blocks"]
    bands = fft // 2
    win = np.asarray(p["window"], dtype=np.float64)
    long_step, slew = p["longStep"], p["slew"]
    alpha = 1 - slew
    b = np.arange(bands)
    bf = g.const(b[None, :], np.float32)
    col = lambda t: g.op("Reshape", [t, g.ints(blocks, 1)])
    mult, limit, base = col("mult"), col("limit"), col("base")
    # The half-bin spectra of the J + 1 blocks: sum_m s[m] e^(-2 pi i (b + 1/2) m / N), m = i - off from the window's peak.
    padded = g.op("Pad", [g.op("Reshape", ["x", g.ints(n)]), g.ints(size, size)])
    index = g.add(g.op("Reshape", ["centre", g.ints(blocks + 1, 1)]), g.const(size - off + np.arange(size)[None, :], np.int32))
    m = np.arange(size) - off
    seg = g.mul(g.op("Gather", [padded, index], axis=0), g.const(win[None, :], np.float32))
    shifted = g.op("Concat", [g.op("Unsqueeze", [g.mul(seg, g.const(np.cos(np.pi * m / fft)[None, :], np.float32)), g.ints(2)]),
                              g.op("Unsqueeze", [g.mul(seg, g.const(-np.sin(np.pi * m / fft)[None, :], np.float32)), g.ints(2)])], axis=2)
    spec = g.slice(g.op("Reshape", [g.dft(g.op("Unsqueeze", [shifted, g.ints(0)]), fft), g.ints(blocks + 1, fft, 2)]), 0, bands, 1)
    # The DFT counts time from the frame's first sample: turn it back by e^(2 pi i b off / N) (b off mod N, exact).
    turn = 2 * np.pi * ((b * off) % fft) / fft
    sr, si = g.take(spec, 0, 2), g.take(spec, 1, 2)
    cr, ci = g.const(np.cos(turn)[None, :], np.float32), g.const(np.sin(turn)[None, :], np.float32)
    xr, xi = g.sub(g.mul(sr, cr), g.mul(si, ci)), g.add(g.mul(sr, ci), g.mul(si, cr))
    inp = (g.slice(xr, 1, blocks + 1, 0), g.slice(xi, 1, blocks + 1, 0))
    # The previous block's input advanced by one interval's expected phase.
    adv = 2 * np.pi * ((b + 0.5) / fft) * hop
    ar, ai = g.const(np.cos(adv)[None, :], np.float32), g.const(np.sin(adv)[None, :], np.float32)
    pr, pi = g.slice(xr, 0, blocks, 0), g.slice(xi, 0, blocks, 0)
    prev = (g.sub(g.mul(pr, ar), g.mul(pi, ai)), g.add(g.mul(pr, ai), g.mul(pi, ar)))
    energy = g.add(g.mul(inp[0], inp[0]), g.mul(inp[1], inp[1]))
    mapped = g.op("Not", [g.op("Equal", [mult, g.scalar(1.0)])])

    def map_freq(f: str) -> str:
        return g.op("Where", [g.op("Greater", [f, limit]), g.add(f, g.mul(g.sub(mult, g.scalar(1.0)), limit)), g.mul(f, mult)])

    to_freq = lambda band: g.mul(g.add(band, g.scalar(0.5)), g.scalar(1.0 / fft))
    to_band = lambda f: g.sub(g.mul(f, g.scalar(float(fft))), g.scalar(0.5))
    # The energy smoothed by two passes of a downward and an upward sweep, e carried throughout.
    smoothed, carry = energy, g.op("Expand", [g.scalar(0.0), g.ints(blocks, 1)])
    sweeps = (True, False, True, False)
    for i, down in enumerate(sweeps):
        smoothed, last = sweep(g, smoothed, bands, alpha, slew, carry, down)
        if i + 1 < len(sweeps):
            carry = last()
    # Peaks: runs of bands above the smoothed energy, each at its energy-weighted mean band.
    above = g.op("Greater", [energy, smoothed])
    abovef = g.cast(above, T.FLOAT)
    starts = g.op("And", [above, g.op("Not", [g.cast(along(g, abovef, 1, bands, 0.0), T.BOOL)])])
    number = g.op("Where", [above, g.running_sum(g.cast(starts, T.FLOAT), bands, 2, RUN_BLOCK), g.scalar(0.0)])
    band_sum = segment_sum(g, g.op("Where", [above, g.mul(energy, bf), g.scalar(0.0)]), number, bands)
    energy_sum = segment_sum(g, g.op("Where", [above, energy, g.scalar(0.0)]), number, bands)
    ends = g.op("And", [above, g.op("Not", [g.cast(along(g, abovef, -1, bands, 0.0), T.BOOL)])])
    count = g.op("ReduceMax", [number], axes=[1], keepdims=1)
    peak_in = g.div(band_sum, g.op("Max", [energy_sum, g.scalar(1e-38)]))
    peak_out = to_band(map_freq(to_freq(peak_in)))
    # The k-th peak (k from 0) to slot k, the other bands to the spare slot: DirectML takes a scatter's indices no wider than
    # its data, so there is a slot per band.
    slots = bands
    slot = g.cast(g.op("Where", [ends, g.sub(number, g.scalar(1.0)), g.scalar(float(slots))]), T.INT32)
    empty = g.op("Expand", [g.scalar(0.0), g.ints(blocks, slots + 1)])
    p_in = g.op("ScatterElements", [empty, slot, peak_in], axis=1)
    p_out = g.op("ScatterElements", [empty, slot, peak_out], axis=1)
    # The peaks whose output band rounds up to b or below, per b: peaks of each parity are over a band apart.
    first_band = g.op("Ceil", [p_out])
    k = g.const(np.arange(slots + 1)[None, :], np.float32)
    real = g.op("Less", [k, count])
    marks = None
    for parity in (0, 1):
        mine = g.op("And", [real, g.const((np.arange(slots + 1) % 2 == parity)[None, :], np.bool_)])
        where = g.cast(g.op("Where", [mine, g.op("Min", [g.op("Max", [first_band, g.scalar(0.0)]), g.scalar(float(bands))]), g.scalar(float(bands))]), T.INT32)
        scattered = g.op("ScatterElements", [g.op("Expand", [g.scalar(0.0), g.ints(blocks, bands + 1)]), where, g.op("Where", [mine, g.add(k, g.scalar(1.0)), g.scalar(0.0)])], axis=1)
        scattered = running_max(g, g.slice(scattered, 0, bands, 1), bands)
        marks = scattered if marks is None else g.op("Max", [marks, scattered])
    below = g.cast(g.op("Max", [g.sub(marks, g.scalar(1.0)), g.scalar(0.0)]), T.INT32)
    above_k = g.cast(g.op("Min", [marks, g.op("Max", [g.sub(count, g.scalar(1.0)), g.scalar(0.0)])]), T.INT32)
    pick = lambda table, i: g.op("GatherElements", [table, i], axis=1)
    i0, o0, i1, o1 = pick(p_in, below), pick(p_out, below), pick(p_in, above_k), pick(p_out, above_k)
    range_scale = g.op("Reciprocal", [g.sub(o1, o0)])
    out_scale = g.sub(g.sub(i1, o1), g.sub(i0, o0))
    r = g.mul(g.sub(bf, o0), range_scale)
    smooth = g.mul(g.mul(r, r), g.sub(g.scalar(3.0), g.mul(g.scalar(2.0), r)))
    seg_bin = g.add(g.add(bf, g.sub(i0, o0)), g.mul(smooth, out_scale))
    seg_grad = g.add(g.scalar(1.0), g.mul(g.mul(g.mul(g.scalar(6.0), r), g.sub(g.scalar(1.0), r)), g.mul(out_scale, range_scale)))
    first_in, first_out = g.slice(p_in, 0, 1, 1), g.slice(p_out, 0, 1, 1)
    last = g.cast(g.op("Max", [g.sub(count, g.scalar(1.0)), g.scalar(0.0)]), T.INT32)
    last_in, last_out = pick(p_in, last), pick(p_out, last)
    one = g.op("Expand", [g.scalar(1.0), g.ints(blocks, bands)])
    zero = g.scalar(0.0)
    bottom = g.op("Less", [marks, g.scalar(0.5)])
    top = g.op("GreaterOrEqual", [bf, g.op("Max", [g.op("Floor", [last_out]), zero])])
    map_bin = g.op("Where", [top, g.add(bf, g.sub(last_in, last_out)), g.op("Where", [bottom, g.add(bf, g.sub(first_in, first_out)), seg_bin])])
    map_grad = g.op("Where", [g.op("Or", [top, bottom]), one, seg_grad])
    none = g.op("Or", [g.op("Not", [mapped]), g.op("Less", [count, g.scalar(0.5)])])
    map_bin = g.op("Where", [none, g.op("Expand", [bf, g.ints(blocks, bands)]), map_bin])
    map_grad = g.op("Where", [none, one, map_grad])
    # The formant base frequency: the given one, or the library's running estimate from the three highest local maxima.
    metric = energy
    left, right = along(g, metric, 1, bands, BIG), along(g, metric, -1, bands, BIG)
    local = g.op("And", [g.op("GreaterOrEqual", [metric, left]), g.op("Greater", [metric, right])])
    local = g.op("And", [local, g.const(((b >= 1) & (b < bands - 1))[None, :], np.bool_)])
    # The three largest local maxima, first of equal values first (TopK sorts the whole axis on DirectML: slow).
    candidates = g.op("Where", [local, metric, g.scalar(-1.0)])
    found_at, found = [], []
    for i in range(3):
        best = g.op("ArgMax", [candidates], axis=1, keepdims=1)
        found_at.append(best)
        found.append(g.op("GatherElements", [candidates, best], axis=1))
        if i < 2:
            candidates = g.op("Where", [g.op("Equal", [g.const(b[None, :], np.int64), best]), g.scalar(-2.0), candidates])
    values, where = g.op("Concat", found, axis=1), g.op("Concat", found_at, axis=1)
    m0 = g.slice(metric, 0, 1, 1)
    # A local maximum replaces one of the starting picks (band 0) only if strictly larger.
    taken = g.op("Greater", [values, m0])
    picks = g.op("Where", [taken, g.cast(where, T.INT32), g.scalar(0, np.int32)])
    pick_values = g.op("Where", [taken, values, m0])
    p2, p1, p0 = (g.slice(picks, i, i + 1, 1) for i in range(3))
    v2, v1, v0 = (g.slice(pick_values, i, i + 1, 1) for i in range(3))
    estimate = p2
    for pk, v, share in ((p1, v1, 0.1), (p0, v0, 0.01)):
        diff = g.op("Abs", [g.sub(estimate, pk)])
        lo = g.div(estimate, g.scalar(8, np.int32))
        hi = g.div(g.mul(estimate, g.scalar(7, np.int32)), g.scalar(8, np.int32))
        cut = g.op("And", [g.op("Greater", [diff, lo]), g.op("Less", [diff, hi])])
        cut = g.op("And", [cut, g.op("Greater", [v, g.mul(v2, g.scalar(share))])])
        estimate = g.op("Where", [cut, g.op("Mod", [estimate, g.op("Max", [diff, g.scalar(1, np.int32)])]), estimate])
        if share == 0.1:
            first_cut = g.op("Greater", [v1, g.mul(v2, g.scalar(0.1))])
    # The second correction applies only after the first's condition (the library nests them).
    estimate = g.op("Where", [first_cut, estimate, p2])
    weight = v2
    # Running averages over the blocks without a base: f += (x - f) / 4 there, unchanged elsewhere (a scan of affine maps).
    estimating = g.op("Reshape", [g.op("Equal", [base, zero]), g.ints(1, blocks)])
    scaled = g.op("Reshape", [g.mul(g.cast(estimate, T.FLOAT), weight), g.ints(1, blocks)])
    flat_weight = g.op("Reshape", [weight, g.ints(1, blocks)])

    def average(xs: str) -> str:
        a = g.op("Where", [estimating, g.scalar(0.75), g.scalar(1.0)])
        c = g.op("Where", [estimating, g.mul(xs, g.scalar(0.25)), zero])
        d = 1
        while d < blocks:
            pc = along(g, c, d, blocks, 0.0)
            c = g.add(g.mul(a, pc), c)
            if d * 2 < blocks:
                a = g.mul(a, along(g, a, d, blocks, 1.0))
            d *= 2
        return c

    estimated = g.div(average(scaled), g.add(average(flat_weight), g.scalar(1e-30)))
    freq = g.op("Where", [g.op("Equal", [base, zero]), g.op("Reshape", [estimated, g.ints(blocks, 1)]), base])
    decay = g.sub(g.scalar(1.0), g.op("Reciprocal", [g.add(g.mul(freq, g.scalar(0.5)), g.scalar(1.0))]))
    envelope = hold(g, hold(g, metric, bands, decay, "Max"), bands, g.op("Reciprocal", [decay]), "Min")
    envelope_ext = g.op("Pad", [envelope, g.ints(0, 0, 0, 2)])
    # scale[b] = mult * envelope(mapped band) / (envelope[b] + 1e-30), the envelope read between bands (0 below band 0, held at the top).
    out_band = to_band(map_freq(to_freq(bf)))
    clamped = g.op("Min", [out_band, g.scalar(float(bands))])
    lo = g.op("Floor", [clamped])
    t = g.sub(clamped, lo)
    li = g.cast(g.op("Max", [lo, zero]), T.INT32)
    e0 = g.op("GatherElements", [envelope_ext, li], axis=1)
    e1 = g.op("GatherElements", [envelope_ext, g.add(li, g.scalar(1, np.int32))], axis=1)
    formant = g.op("Where", [g.op("Less", [out_band, zero]), zero, g.add(e0, g.mul(g.sub(e1, e0), t))])
    scale = g.div(g.mul(mult, formant), g.add(envelope, g.scalar(1e-30)))
    scaled_energy = g.op("Where", [mapped, g.mul(energy, scale), energy])
    # The prediction's inputs.
    (pred_re, pred_im), (lo, t, idx, up, at) = frac(g, inp, map_bin, bands)
    e_lo = at(scaled_energy, idx)
    pred_energy = g.mul(g.add(e_lo, g.mul(g.sub(at(scaled_energy, up), e_lo), t)), g.op("Max", [map_grad, zero]))
    prev_energy = g.op("Pad", [g.slice(pred_energy, 0, blocks - 1, 0), g.ints(1, 0, 0, 0)])
    norm = g.add(g.op("Max", [prev_energy, pred_energy]), g.scalar(NOISE_FLOOR))
    pred = (pred_re, pred_im)
    tw = twist(g, pred, frac(g, prev, map_bin, bands)[0])
    down = twist(g, pred, frac(g, inp, g.sub(map_bin, g.scalar(1.0)), bands)[0])
    down_long = twist(g, pred, frac(g, inp, g.sub(map_bin, g.scalar(float(long_step))), bands)[0])
    # up[b]: band b + 1's pred times conj(the input one bin below its mapped bin); upLong[b] likewise for b + longStep.
    nxt = lambda x, d: along(g, x, -d, bands, 0.0)
    up1 = twist(g, (nxt(pred_re, 1), nxt(pred_im, 1)), frac(g, inp, g.sub(nxt(map_bin, 1), g.scalar(1.0)), bands)[0])
    up_long = twist(g, (nxt(pred_re, long_step), nxt(pred_im, long_step)),
                    frac(g, inp, g.sub(nxt(map_bin, long_step), g.scalar(float(long_step))), bands)[0])
    fields = [pred_re, pred_im, pred_energy, tw[0], tw[1], norm, down[0], down[1], down_long[0], down_long[1], up1[0], up1[1], up_long[0], up_long[1]]
    return g.op("Concat", [g.op("Unsqueeze", [f, g.ints(0)]) for f in fields], axis=0)


def synthesis(g: Graph, p: dict, n: int) -> str:
    size, hop, fft, off, blocks, first = p["blockSize"], p["interval"], p["fftSize"], p["peak"], p["blocks"], p["firstBlock"]
    bands = fft // 2
    win = np.asarray(p["window"], dtype=np.float64)
    overlap = size // hop
    if overlap * hop != size:
        raise ValueError("the overlap-add takes an interval that divides the block: %d, %d" % (size, hop))
    re, im = "re", "im"
    rev = g.const(np.arange(bands)[::-1].copy(), np.int32)
    full_re = g.op("Concat", [re, g.op("Gather", [re, rev], axis=1)], axis=1)
    full_im = g.op("Concat", [im, g.op("Neg", [g.op("Gather", [im, rev], axis=1)])], axis=1)
    z = g.op("Concat", [g.op("Unsqueeze", [full_re, g.ints(2)]), g.op("Unsqueeze", [full_im, g.ints(2)])], axis=2)
    wave = g.op("Reshape", [g.dft(g.op("Unsqueeze", [z, g.ints(0)]), fft, inverse=True), g.ints(blocks, fft, 2)])
    m = np.arange(size) - off
    k = np.where(m < 0, m + fft, m)
    zr = g.op("Gather", [g.take(wave, 0, 2), g.const(k, np.int32)], axis=1)
    zi = g.op("Gather", [g.take(wave, 1, 2), g.const(k, np.int32)], axis=1)
    v = g.sub(g.mul(zr, g.const(np.cos(np.pi * m / fft)[None, :], np.float32)), g.mul(zi, g.const(np.sin(np.pi * m / fft)[None, :], np.float32)))
    v = g.mul(v, g.const(win[None, :], np.float32))
    # Block j covers samples (first + j) H - off + i; the buffer starts at first H - off.
    parts = g.op("Reshape", [v, g.ints(blocks, overlap, hop)])
    total = None
    for j in range(overlap):
        part = g.op("Pad", [g.op("Reshape", [g.slice(parts, j, j + 1, 1), g.ints(blocks, hop)]), g.ints(j, 0, overlap - 1 - j, 0)])
        total = part if total is None else g.add(total, part)
    start = first * hop - off
    length = (blocks + overlap - 1) * hop
    if -start + n > length:
        raise ValueError("the blocks do not cover the signal")
    wsum = np.zeros(length)
    for j in range(blocks):
        wsum[j * hop:j * hop + size] += win * win
    rows = (blocks + overlap - 1, hop)
    total = g.mul(total, g.const((1 / (wsum + 1e-30)).reshape(rows), np.float32))
    y = g.slice(g.op("Reshape", [total, g.ints(length)]), -start, -start + n, 0)
    return y


def build(sr: int, out: str) -> None:
    with open(os.path.join(out, "tables_%d.json" % sr), encoding="ascii") as file:
        tables = json.load(file)
    n = tables["maxSamples"]
    p = tables["signalsmith"]
    blocks, bands = p["blocks"], p["fftSize"] // 2
    info = lambda name, kind, shape: h.make_tensor_value_info(name, kind, shape)
    g = Graph()
    fields = analysis(g, p, n)
    g.save(os.path.join(out, "signalsmith_analysis_%d.onnx" % sr),
           [info("x", T.FLOAT, [n]), info("centre", T.INT32, [blocks + 1]), info("mult", T.FLOAT, [blocks]), info("limit", T.FLOAT, [blocks]),
            info("base", T.FLOAT, [blocks])],
           [(fields, "blocks", [14, blocks, bands])])
    g = Graph()
    y = synthesis(g, p, n)
    g.save(os.path.join(out, "signalsmith_synthesis_%d.onnx" % sr), [info("re", T.FLOAT, [blocks, bands]), info("im", T.FLOAT, [blocks, bands])],
           [(y, "y", [n])])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(".scratch", "models", "gpu-dsp"))
    parser.add_argument("--rates", default="44100,48000")
    args = parser.parse_args()
    for sr in (int(r) for r in args.rates.split(",")):
        build(sr, args.out)


if __name__ == "__main__":
    main()
