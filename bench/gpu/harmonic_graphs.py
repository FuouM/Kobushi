"""harmonic_graphs.py - the harmonic-model shifters (src/whisp.ts, src/hnm.ts) as ONNX graphs for the GPU.

    node --experimental-strip-types --no-warnings bench/gpu/tables.ts   # first: the library's tables
    <python> bench/gpu/harmonic_graphs.py [--out .scratch/models/gpu-dsp] [--rates 44100,48000]

Writes, per sample rate, the graphs bench/gpu/harmonic.ts runs on DirectML.
Shapes are fixed, as in graphs.py: N samples (the bench's longest clip), T
samples per hop. A frame's DFT size follows its f0, so the analysis graphs
come in classes: one graph per DFT size, each of as many frames (rows) as
make the tables' points per run, and bench/gpu/harmonic.ts runs a class as often as a
signal has frames of it.

  whisp_coarse_<sr>.onnx       x [1, N], rows [F, 4] -> eps [F]: whisp.ts
                               analyseFrame's coarse pass (cubic reads, 128
                               samples per period, harmonics 1-16): the
                               relative f0 error. A row is centre, f0, alpha,
                               half (1: the frame has 64 samples per period).
  whisp_fine_<S>_<sr>.onnx     x [1, N], rows [B, 4] -> re, im, gain
                               [B, S/2 - 1]: analyseFrame's final pass at S
                               samples per period (windowed-sinc reads): each
                               harmonic's DFT bin and voicing gain. The
                               amplitude and phase are taken from the bin on
                               the CPU.
  hnm_analysis_<N>_<sr>.onnx   x [1, N], rows [B, 7] -> re, im [B, K],
                               count [B]: hnm.ts analyse with a DFT of N
                               points: the harmonics' projections and the
                               number of them below the maximum voiced
                               frequency. A row is centre, half (the window
                               is 2 half + 1 samples), the whole and the
                               fractional part of f0 * n / sr (n the frame's
                               own DFT size), N / n, n / (2 half + 1), and
                               the last harmonic under the frequency cap.
  harmonic_bank_<sr>.onnx      phi [segments, T], blocks [NB], harm
                               [NB, KB, 5] -> y [segments, T]: the additive
                               synthesis of both methods. A block is KB
                               harmonics of one hop: harmonic k, phase offset
                               and its slope per sample, amplitude and its
                               slope per sample; the block's hop reads row
                               blocks[b] of phi, the fundamental phase per
                               sample, and adds to row blocks[b] of y.
  hnm_retime_<J>_<sr>.onnx     res [N], first [N], marks [P + 16, 3],
                               weight [N], length [] -> y [N]: retime.ts
                               retimeResidual's overlap-add and its
                               normalisation, then the cross-fade with the
                               residual. A mark row is the synthesis mark, the
                               offset to its analysis mark and the grain's
                               half length; first[o] is the first grain that
                               covers sample o, and the J grains from there
                               are tried. No scatter: every output sample
                               gathers its grains.

Differences from the TypeScript, all below float32's resolution of the
result or stated here:
  - float32 arithmetic (the library's is float64);
  - hnm's projections onto k f0 are read off the frame's DFT with a
    24-point kernel (the transform of a taper that is 1 over the frame and
    0 at the ends of the DFT's period), instead of one sum per harmonic:
    the same value to about -110 dB.
"""

import argparse
import json
import math
import os

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h

from graphs import Graph

VOICING_RATIO = 0.6
GAIN_FOR_REFINEMENT = 0.7
REFINED_HARMONICS = 16
PROJECTION_REACH = 12
PROJECTION_BETA = 10.0
PROJECTION_RES = 512
PROJECTION_MARGIN = 16


def column(g: Graph, rows: str, k: int) -> str:
    """Column k of rows [B, C] -> [B, 1]."""
    return g.slice(rows, k, k + 1, 1)


def padded(g: Graph, x: str, n: int, pad: int) -> str:
    """x [1, n] -> [n + 2 pad], zeros either side."""
    return g.op("Pad", [g.op("Reshape", [x, g.ints(n)]), g.ints(pad, pad)])


def lookup(g: Graph, table, v: str) -> str:
    """A table read at fractional index v, linear between its points."""
    table = np.asarray(table, dtype=np.float64)
    whole = g.op("Floor", [v])
    index = g.cast(whole, T.INT32)
    low = g.op("Gather", [g.const(table[:-1], np.float32), index])
    return g.add(low, g.mul(g.sub(v, whole), g.op("Gather", [g.const(np.diff(table), np.float32), index])))


def chirp(g: Graph, u: str, f0: str, alpha: str, sr: int) -> str:
    """sr * whisp.ts chirpTime(u, f0, alpha): the offset from the frame's centre, samples."""
    f2 = g.mul(f0, f0)
    disc = g.op("Max", [g.add(f2, g.mul(g.mul(alpha, g.scalar(2.0)), u)), g.mul(f2, g.scalar(1e-6))])
    return g.div(g.mul(u, g.scalar(2.0 * sr)), g.add(f0, g.op("Sqrt", [disc])))


def warp(g: Graph, rows: str, size: int, periods: int, sr: int, halves: bool, steps: bool):
    """A frame's read positions in the warped grid -> delta, step [B, M] (samples from the centre; step only with `steps`), window, is_half."""
    m = periods * size
    j = np.arange(m, dtype=np.float64)
    f0, alpha = column(g, rows, 1), column(g, rows, 2)
    u = g.const(((j - m / 2) / size)[None, :], np.float32)
    du = g.scalar(1.0 / size) if steps else None
    window = g.const((0.5 - 0.5 * np.cos(2 * math.pi * j / m))[None, :], np.float32)
    is_half = None
    if halves:
        # A frame of size / 2 samples per period fills the row twice: its DFT is every second bin of the row's.
        jh = j % (m // 2)
        is_half = g.op("Greater", [column(g, rows, 3), g.scalar(0.5)])
        u = g.op("Where", [is_half, g.const(((jh - m / 4) / (size / 2))[None, :], np.float32), u])
        if steps:
            du = g.op("Where", [is_half, g.scalar(2.0 / size), du])
        window = g.op("Where", [is_half, g.const((0.5 - 0.5 * np.cos(4 * math.pi * jh / m))[None, :], np.float32), window])
    delta = chirp(g, u, f0, alpha, sr)
    step = g.sub(chirp(g, g.add(u, du), f0, alpha, sr), delta) if steps else None
    return delta, step, window, is_half


def cubic_read(g: Graph, xpad: str, base: str, delta: str) -> str:
    """whisp.ts cubicAt at base + delta: base [B, 1] (the centre's index in xpad), delta [B, M]."""
    whole = g.op("Floor", [delta])
    u = g.sub(delta, whole)
    index = g.add(g.op("Unsqueeze", [g.add(whole, base), g.ints(2)]), g.const(np.arange(-1, 3)[None, None, :], np.float32))
    taps = g.op("Gather", [xpad, g.cast(index, T.INT32)])
    xm, x0, x1, x2 = (g.take(taps, k, 2) for k in range(4))
    c1 = g.mul(g.sub(x1, xm), g.scalar(0.5))
    c2 = g.sub(g.add(g.sub(xm, g.mul(x0, g.scalar(2.5))), g.mul(x1, g.scalar(2.0))), g.mul(x2, g.scalar(0.5)))
    c3 = g.add(g.mul(g.sub(x0, x1), g.scalar(1.5)), g.mul(g.sub(x2, xm), g.scalar(0.5)))
    return g.add(x0, g.mul(u, g.add(c1, g.mul(u, g.add(c2, g.mul(u, c3))))))


def sinc_read(g: Graph, xpad: str, base: str, delta: str, step: str, w: dict) -> str:
    """resample.ts resampleAt at base + delta with the local step: the taps in groups of 7, so that a group's tensors stay small."""
    kernel = np.asarray(w["kernel"], dtype=np.float64)
    res = w["kernelRes"]
    top = len(kernel) - 2
    fc = g.mul(g.op("Min", [g.div(g.scalar(1.0), step), g.scalar(1.0)]), g.scalar(w["rolloff"]))
    first = g.op("Ceil", [g.sub(delta, g.div(g.scalar(top / res), fc))])
    deep = lambda t: g.op("Unsqueeze", [t, g.ints(2)])
    d3, f3, scale, at = deep(delta), deep(first), deep(g.mul(fc, g.scalar(float(res)))), deep(g.add(first, base))
    total = None
    for start in range(0, w["taps"], 7):
        i = g.const(np.arange(start, start + 7)[None, None, :], np.float32)
        # Past the kernel's last zero crossing the table holds zeros.
        v = g.op("Min", [g.mul(g.op("Abs", [g.sub(d3, g.add(f3, i))]), scale), g.scalar(float(top))])
        value = g.op("Gather", [xpad, g.cast(g.add(at, i), T.INT32)])
        part = g.op("ReduceSum", [g.mul(lookup(g, kernel, v), value), g.ints(2)], keepdims=0)
        total = part if total is None else g.add(total, part)
    return g.mul(total, fc)


def spectrum(g: Graph, seg: str, m: int, keep: int, is_half) -> str:
    """DFT of seg [B, m], bins 0..keep-1 -> [B, keep, 2]; of a half frame, its own DFT of m / 2 points."""
    full = g.op("Squeeze", [g.rdft(g.op("Unsqueeze", [seg, g.ints(0)]), m), g.ints(0)])
    spec = g.slice(full, 0, keep, 1)
    if is_half is None:
        return spec
    count = min(keep, m // 4)
    own = g.mul(g.slice(full, 0, 2 * count, 1, step=2), g.scalar(0.5))
    if count < keep:
        own = g.op("Pad", [own, g.ints(0, 0, 0, 0, keep - count, 0)])
    return g.op("Where", [g.op("Unsqueeze", [is_half, g.ints(2)]), own, spec])


def harmonic_bins(g: Graph, spec: str, count: int, periods: int):
    """whisp.ts analyseFrame's bins for harmonics 1..count of spec [B, periods * (count + 1), 2] -> at, re, im, p0, below, above, noise.

    re, im: all bins as [B, count + 1, periods]; at(t, r, lo) reads bin periods * (lo + k) + r for k < count.
    """
    cells = g.op("Reshape", [spec, g.ints(0, count + 1, periods, 2)])
    re, im = g.take(cells, 0, 3), g.take(cells, 1, 3)
    pw = g.add(g.mul(re, re), g.mul(im, im))
    at = lambda t, r, lo: g.op("Squeeze", [g.slice(g.slice(t, r, r + 1, 2), lo, lo + count, 1), g.ints(2)])
    # Bins periods * k + 2 .. periods * (k + 1) - 2: between harmonics k and k + 1.
    between = g.op("ReduceSum", [g.slice(pw, 2, periods - 1, 2), g.ints(2)], keepdims=0)
    noise = g.mul(g.add(g.slice(between, 0, count, 1), g.slice(between, 1, count + 1, 1)), g.scalar(1.0 / (2 * (periods - 3))))
    return at, re, im, at(pw, 0, 1), at(pw, periods - 1, 0), at(pw, 1, 1), noise


def voicing_gain(g: Graph, p0: str, below: str, above: str, noise: str) -> str:
    eh = g.add(g.add(below, p0), above)
    share = g.div(g.mul(noise, g.scalar(3.0)), g.op("Max", [eh, g.scalar(1e-37)]))
    return g.op("Where", [g.op("Greater", [eh, g.scalar(0.0)]), g.op("Sqrt", [g.op("Relu", [g.sub(g.scalar(1.0), share)])]), g.scalar(0.0)])


def info(name: str, kind: int, shape):
    return h.make_tensor_value_info(name, kind, shape)


def whisp_coarse(sr: int, n: int, hw: dict, out: str) -> None:
    w = hw["whisp"]
    size, periods, frames = w["coarse"], w["periods"], w["frames"]
    m = periods * size
    g = Graph()
    xpad = padded(g, "x", n, hw["pad"])
    delta, _, window, is_half = warp(g, "rows", size, periods, sr, True, False)
    seg = g.mul(cubic_read(g, xpad, g.add(column(g, "rows", 0), g.scalar(float(hw["pad"]))), delta), window)
    count = REFINED_HARMONICS
    _, _, _, p0, below, above, noise = harmonic_bins(g, spectrum(g, seg, m, periods * (count + 1), is_half), count, periods)
    gain = voicing_gain(g, p0, below, above, noise)
    # The log-parabolic peak offset of each harmonic, weighted by energy * k^2.
    log = lambda t: g.op("Log", [g.add(t, g.scalar(1e-30))])
    a, c, d = log(below), log(p0), log(above)
    q = g.add(g.sub(a, g.mul(c, g.scalar(2.0))), d)
    curved = g.op("Less", [q, g.scalar(0.0)])
    offset = g.op("Clip", [g.div(g.mul(g.sub(a, d), g.scalar(0.5)), g.op("Where", [curved, q, g.scalar(-1.0)])), g.scalar(-0.5), g.scalar(0.5)])
    k = np.arange(1, count + 1, dtype=np.float64)[None, :]
    used = g.cast(g.op("And", [curved, g.op("Greater", [gain, g.scalar(GAIN_FOR_REFINEMENT)])]), T.FLOAT)
    weight = g.mul(g.mul(p0, g.const(k * k, np.float32)), used)
    num = g.op("ReduceSum", [g.mul(g.mul(weight, offset), g.const(1 / (periods * k), np.float32)), g.ints(1)], keepdims=0)
    den = g.op("ReduceSum", [weight, g.ints(1)], keepdims=0)
    eps = g.op("Where", [g.op("Greater", [den, g.scalar(0.0)]), g.div(num, g.op("Max", [den, g.scalar(1e-37)])), g.scalar(0.0)])
    g.save(os.path.join(out, "whisp_coarse_%d.onnx" % sr), [info("x", T.FLOAT, [1, n]), info("rows", T.FLOAT, [frames, 4])], [(eps, "eps", [frames])])


def whisp_fine(sr: int, n: int, hw: dict, cls: dict, halves: bool, out: str) -> None:
    w = hw["whisp"]
    size, rows, periods = cls["size"], cls["rows"], w["periods"]
    m = periods * size
    count = size // 2 - 1
    g = Graph()
    xpad = padded(g, "x", n, hw["pad"])
    delta, step, window, is_half = warp(g, "rows", size, periods, sr, halves, True)
    seg = g.mul(sinc_read(g, xpad, g.add(column(g, "rows", 0), g.scalar(float(hw["pad"]))), delta, step, w), window)
    at, re, im, p0, below, above, noise = harmonic_bins(g, spectrum(g, seg, m, m // 2, is_half), count, periods)
    g.save(os.path.join(out, "whisp_fine_%d_%d.onnx" % (size, sr)), [info("x", T.FLOAT, [1, n]), info("rows", T.FLOAT, [rows, 4])],
           [(at(re, 0, 1), "re", [rows, count]), (at(im, 0, 1), "im", [rows, count]), (voicing_gain(g, p0, below, above, noise), "gain", [rows, count])])


def scaled(g: Graph, k, whole: str, frac: str, with_rest: bool = True):
    """k * (whole + frac) as its floor and the rest, for k [1, K] of integers or halves: the product's whole part is exact."""
    a = g.mul(g.const(k, np.float32), whole)
    a0 = g.op("Floor", [a])
    rest = g.add(g.sub(a, a0), g.mul(g.const(k, np.float32), frac))
    carry = g.op("Floor", [rest])
    return g.add(a0, carry), g.sub(rest, carry) if with_rest else None


def projection_kernel(size: int) -> np.ndarray:
    """The DFT (over `size` points, at fractions of a bin) of a taper that is 1 on |n| <= size / 4 and 0 at size / 2."""
    n = np.arange(-size // 2, size // 2)
    reach = size // 8 - 1
    kaiser = np.kaiser(2 * reach + 1, PROJECTION_BETA)
    cum = np.concatenate([[0.0], np.cumsum(kaiser / kaiser.sum())])
    upto = lambda t: cum[np.clip(t + reach + 1, 0, 2 * reach + 1)]
    taper = upto(n + 3 * size // 8) - upto(n - 3 * size // 8 - 1)
    nu = np.arange((PROJECTION_REACH + 1) * PROJECTION_RES + 2) / PROJECTION_RES
    table = np.empty(len(nu))
    for start in range(0, len(nu), 512):
        part = nu[start:start + 512]
        table[start:start + 512] = (taper[None, :] * np.cos(2 * math.pi * part[:, None] * n[None, :] / size)).sum(axis=1) / size
    return table


def hnm_analysis(sr: int, n: int, hw: dict, cls: dict, out: str) -> None:
    size, rows, count = cls["size"], cls["rows"], cls["harmonics"]
    band = hw["hnm"]["bandBins"]
    quarter = size // 4
    g = Graph()
    xpad = padded(g, "x", n, hw["pad"])
    centre, half, s_whole, s_frac, stride, lobe, k_max = (column(g, "rows", k) for k in range(7))

    # The Hann-windowed frame, its centre on sample 0 of the DFT's period.
    j = np.arange(-quarter, quarter, dtype=np.float64)[None, :]
    wave = g.op("Gather", [xpad, g.cast(g.add(g.add(centre, g.scalar(float(hw["pad"]))), g.const(j, np.float32)), T.INT32)])
    inside = g.cast(g.op("LessOrEqual", [g.const(np.abs(j), np.float32), half]), T.FLOAT)
    window = g.mul(g.add(g.mul(g.op("Cos", [g.div(g.const(math.pi * j, np.float32), half)]), g.scalar(0.5)), g.scalar(0.5)), inside)
    seg = g.mul(wave, window)
    buffer = g.op("Concat", [g.op("Pad", [g.slice(seg, quarter, 2 * quarter, 1), g.ints(0, 0, 0, size // 2)]), g.slice(seg, 0, quarter, 1)], axis=1)
    spec = g.op("Squeeze", [g.rdft(g.op("Unsqueeze", [buffer, g.ints(0)]), size), g.ints(0)])
    re, im = g.take(spec, 0, 2), g.take(spec, 1, 2)
    power = g.slice(g.add(g.mul(re, re), g.mul(im, im)), 0, size // 2 + 1, 1)

    # Maximum voiced frequency: the energy within +/- lobe bins of k f0 against its band's, in the frame's own bins.
    k = np.arange(1, count + 1, dtype=np.float64)[None, :]
    deep = lambda t: g.op("Unsqueeze", [t, g.ints(2)])
    lo_whole, lo_rest = scaled(g, k - 0.5, s_whole, s_frac)
    hi_whole, _ = scaled(g, k + 0.5, s_whole, s_frac, False)
    at_whole, at_rest = scaled(g, k, s_whole, s_frac)
    first = g.add(lo_whole, g.cast(g.op("Greater", [lo_rest, g.scalar(0.0)]), T.FLOAT))
    bins = g.add(deep(first), g.const(np.arange(band)[None, None, :], np.float32))
    under_cap = g.op("LessOrEqual", [g.const(k, np.float32), k_max])
    valid = g.cast(g.op("And", [g.op("LessOrEqual", [bins, deep(hi_whole)]), deep(under_cap)]), T.FLOAT)
    near = g.cast(g.op("LessOrEqual", [g.op("Abs", [g.sub(g.sub(bins, deep(at_whole)), deep(at_rest))]), deep(lobe)]), T.FLOAT)
    index = g.cast(g.op("Min", [g.mul(bins, deep(stride)), g.scalar(float(size // 2))]), T.INT64)
    energy = g.op("Reshape", [g.op("GatherElements", [power, g.op("Reshape", [index, g.ints(rows, count * band)])], axis=1), g.ints(rows, count, band)])
    energy = g.mul(energy, valid)
    in_band = g.op("ReduceSum", [energy, g.ints(2)], keepdims=0)
    in_peak = g.op("ReduceSum", [g.mul(energy, near), g.ints(2)], keepdims=0)
    voiced = g.op("And", [g.op("Greater", [in_band, g.scalar(0.0)]), g.op("GreaterOrEqual", [in_peak, g.mul(in_band, g.scalar(VOICING_RATIO))])])
    # The scan ends at the second unvoiced harmonic in a row.
    miss = g.sub(g.scalar(1.0), g.cast(voiced, T.FLOAT))
    ended = g.mul(miss, g.op("Pad", [g.slice(miss, 0, count - 1, 1), g.ints(0, 1, 0, 0)]))
    end = g.op("Where", [g.op("Greater", [g.op("ReduceMax", [ended], axes=[1], keepdims=1), g.scalar(0.0)]),
                         g.add(g.cast(g.op("ArgMax", [ended], axis=1, keepdims=1), T.FLOAT), g.scalar(1.0)), g.scalar(float(count + 1))])
    scanned = g.cast(g.op("Less", [g.const(k, np.float32), end]), T.FLOAT)
    last = g.op("ReduceMax", [g.mul(g.mul(g.cast(voiced, T.FLOAT), scanned), g.const(k, np.float32))], axes=[1], keepdims=0)

    # The projections onto k f0: the spectrum between its bins, by the taper's kernel.
    reach, margin = PROJECTION_REACH, PROJECTION_MARGIN
    nu_whole, nu_rest = scaled(g, k, g.mul(s_whole, stride), g.mul(s_frac, stride))
    i = np.arange(2 * reach, dtype=np.float64)[None, None, :] - (reach - 1)
    weight = lookup(g, projection_kernel(size), g.mul(g.op("Abs", [g.sub(g.const(i, np.float32), deep(nu_rest))]), g.scalar(float(PROJECTION_RES))))
    taps = g.op("Min", [g.add(deep(nu_whole), g.const(i + margin, np.float32)), g.scalar(float(size // 2 + 2 * margin - 1))])
    index = g.op("Reshape", [g.cast(taps, T.INT64), g.ints(rows, count * 2 * reach)])

    def project(part: str) -> str:
        around = g.op("Concat", [g.slice(part, size - margin, size, 1), g.slice(part, 0, size // 2 + margin, 1)], axis=1)
        values = g.op("Reshape", [g.op("GatherElements", [around, index], axis=1), g.ints(rows, count, 2 * reach)])
        return g.op("ReduceSum", [g.mul(values, weight), g.ints(2)], keepdims=0)

    g.save(os.path.join(out, "hnm_analysis_%d_%d.onnx" % (size, sr)), [info("x", T.FLOAT, [1, n]), info("rows", T.FLOAT, [rows, 7])],
           [(project(re), "re", [rows, count]), (project(im), "im", [rows, count]), (last, "count", [rows])])


def bank(sr: int, hw: dict, out: str) -> None:
    hop, segments = hw["hop"], hw["segments"]
    blocks, count = hw["bank"]["blocks"], hw["bank"]["harmonics"]
    g = Graph()
    t = np.arange(hop, dtype=np.float64)
    phase = g.op("Unsqueeze", [g.op("Gather", ["phi", g.cast("blocks", T.INT32)], axis=0), g.ints(1)])
    # k phi + offset + slope t, then the amplitude ramps: offset and slope as one plain product with the rows 1 and t.
    line = g.op("MatMul", [g.op("Reshape", [g.slice("harm", 1, 3, 2), g.ints(blocks * count, 2)]), g.const(np.stack([np.ones(hop), t]), np.float32)])
    angle = g.add(g.mul(g.slice("harm", 0, 1, 2), phase), g.op("Reshape", [line, g.ints(blocks, count, hop)]))
    ramps = g.op("MatMul", [g.op("Transpose", [g.slice("harm", 3, 5, 2)], perm=[0, 2, 1]), g.op("Cos", [angle])])
    y = g.add(g.take(ramps, 0, 1), g.mul(g.take(ramps, 1, 1), g.const(t[None, :], np.float32)))
    # The blocks of a hop added up: a product with the matrix that is 1 where a block belongs to a hop.
    y = g.op("MatMul", [g.cast(g.op("Equal", [g.const(np.arange(segments)[:, None], np.float32), g.op("Unsqueeze", ["blocks", g.ints(0)])]), T.FLOAT), y])
    g.save(os.path.join(out, "harmonic_bank_%d.onnx" % sr),
           [info("phi", T.FLOAT, [segments, hop]), info("blocks", T.FLOAT, [blocks]), info("harm", T.FLOAT, [blocks, count, 5])], [(y, "y", [segments, hop])])


def retime(sr: int, n: int, hw: dict, slots: int, out: str) -> None:
    marks, most = hw["retime"]["marks"], max(hw["retime"]["slots"])
    g = Graph()
    o = g.const(np.arange(n)[:, None], np.float32)
    rows = g.op("Gather", ["marks", g.cast(g.add(g.op("Unsqueeze", ["first", g.ints(1)]), g.const(np.arange(slots)[None, :], np.float32)), T.INT32)], axis=0)
    mark, offset, half = (g.take(rows, k, 2) for k in range(3))
    d = g.sub(o, mark)
    source = g.add(o, offset)
    last = g.sub(g.cast("length", T.FLOAT), g.scalar(1.0))
    covers = g.op("And", [g.op("Less", [g.op("Abs", [d]), half]), g.op("And", [g.op("GreaterOrEqual", [source, g.scalar(0.0)]), g.op("LessOrEqual", [source, last])])])
    window = g.mul(g.add(g.mul(g.op("Cos", [g.div(g.mul(d, g.scalar(math.pi)), half)]), g.scalar(0.5)), g.scalar(0.5)), g.cast(covers, T.FLOAT))
    grains = g.op("Gather", ["res", g.cast(g.op("Clip", [source, g.scalar(0.0), g.scalar(float(n - 1))]), T.INT32)], axis=0)
    total = g.op("ReduceSum", [g.mul(window, grains), g.ints(1)], keepdims=0)
    # Grains of one offset in a row add in amplitude, groups of them in power: the library's running group, slot by slot.
    group_offset, group, closed = g.scalar(1e9), g.scalar(0.0), g.scalar(0.0)
    for slot in range(slots):
        w, off, on = g.take(window, slot, 1), g.take(offset, slot, 1), g.take(covers, slot, 1)
        opens = g.op("And", [on, g.op("Not", [g.op("Equal", [off, group_offset])])])
        closed = g.add(closed, g.op("Where", [opens, g.mul(group, group), g.scalar(0.0)]))
        group = g.op("Where", [opens, w, g.add(group, w)])
        if slot + 1 < slots:
            group_offset = g.op("Where", [opens, off, group_offset])
    norm = g.op("Sqrt", [g.add(closed, g.mul(group, group))])
    moved = g.op("Where", [g.op("Greater", [norm, g.scalar(1e-3)]), g.div(total, g.op("Max", [norm, g.scalar(1e-3)])), "res"])
    y = g.add(g.mul(moved, "weight"), g.mul(g.sub(g.scalar(1.0), "weight"), "res"))
    g.save(os.path.join(out, "hnm_retime_%d_%d.onnx" % (slots, sr)),
           [info("res", T.FLOAT, [n]), info("first", T.FLOAT, [n]), info("marks", T.FLOAT, [marks + most, 3]), info("weight", T.FLOAT, [n]), info("length", T.INT64, [])],
           [(y, "y", [n])])


def build(sr: int, out: str) -> None:
    with open(os.path.join(out, "tables_%d.json" % sr), encoding="ascii") as file:
        tables = json.load(file)
    n, hw = tables["maxSamples"], tables["harmonic"]
    whisp_coarse(sr, n, hw, out)
    for i, cls in enumerate(hw["whisp"]["classes"]):
        whisp_fine(sr, n, hw, cls, i == 0, out)
    for cls in hw["hnm"]["classes"]:
        hnm_analysis(sr, n, hw, cls, out)
    bank(sr, hw, out)
    for slots in hw["retime"]["slots"]:
        retime(sr, n, hw, slots, out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(".scratch", "models", "gpu-dsp"))
    parser.add_argument("--rates", default="44100,48000")
    args = parser.parse_args()
    for sr in (int(r) for r in args.rates.split(",")):
        build(sr, args.out)


if __name__ == "__main__":
    main()
