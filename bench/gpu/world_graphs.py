"""world_graphs.py - the WORLD vocoder (src/world) as ONNX graphs for the GPU.

    node --experimental-strip-types --no-warnings bench/gpu/tables.ts   # first: the library's tables
    <python> bench/gpu/world_graphs.py [--out .scratch/models/gpu-dsp] [--rates 44100,48000]

Writes, per sample rate, the two graphs bench/gpu/world.ts runs on DirectML.
Shapes are fixed, as in graphs.py: N samples (the bench's longest clip), F
frames of 5 ms, P pulses per synthesis run.

  world_analysis_<sr>.onnx   x [1, N], length [], f0 [F] -> sp [F, H + 1],
                             ap [F, H + 1]: src/world/cheaptrick.ts and
                             src/world/d4c.ts for a given f0 (0 = unvoiced)
  world_synth_<sr>.onnx      sp, ap [F, H + 1], noise [N + S], pulses [P, 8]
                             -> y [N]: src/world/synthesis.ts, one response
                             per pulse, overlap-added. The pulse times come
                             from the library (getTimeBase); a pulse row is
                             lo, hi, a (the two frames it reads and the
                             weight of the second), vuv, delay (the
                             fractional-sample phase slope), noise start,
                             noise size, index. Unused rows have noise size
                             0, vuv 0 and an index in the dump region
                             (N + S), so they add nothing.

Differences from the TypeScript, all below float32's resolution of the
result or stated here:
  - float32 arithmetic (the library's is float64);
  - the windows' safeguard noise is a fixed table of the library's own
    generator (tables: world.dither) instead of a running stream, and
    CheapTrick's (1e-12, below float32's resolution of a sample) is a floor
    on the smoothed power;
  - rectangular smoothing (common.ts linearSmoothing) is a direct weighted
    sum over the bins the rectangle covers: the library's difference of two
    cumulative sums is the same integral, but cancels in float32;
  - D4C's band aperiodicity sums the bins below the (boundary + 1)-th
    largest instead of sorting.

The overlap-add has no scatter-add: pulse p goes to class p mod K, and the
responses of one class do not overlap (bench/gpu/world.ts checks that K
pulses span at least S samples), so each class is a plain scatter into its
own row and the rows are summed.
"""

import argparse
import json
import math
import os

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h

from graphs import Graph

Q1 = -0.15
LOVE_TRAIN_FLOOR = 40.0
D4C_FLOOR = 47.0
THRESHOLD = 0.85
BAND_HZ = 3000.0
SAFEGUARD_D4C = 1e-6


def to3(g: Graph, x: str) -> str:
    """[F, n] -> [1, F, n]."""
    return g.op("Unsqueeze", [x, g.ints(0)])


def total(g: Graph, x: str) -> str:
    """Sum over the last axis of [1, F, n], kept as [1, F, 1]."""
    return g.op("ReduceSum", [x, g.ints(2)], keepdims=1)


def power(g: Graph, wave: str, size: int) -> str:
    """|DFT|^2 of [B, F, n], bins 0..size/2."""
    re, im = half_dft(g, wave, size)
    return g.add(g.mul(re, re), g.mul(im, im))


def half_dft(g: Graph, wave: str, size: int):
    spec = g.slice(g.rdft(wave, size), 0, size // 2 + 1, 2)
    return g.take(spec, 0, 3), g.take(spec, 1, 3)


def mirrored(g: Graph, x: str, half: int) -> str:
    """Bins 0..half of an even spectrum -> all 2 * half of them."""
    return g.op("Concat", [x, g.slice(x, half - 1, 0, 2, step=-1)], axis=2)


def windowed(g: Graph, xs: str, last: str, f0: str, index: str, ratio: float, blackman: bool, sr: int, size: int, dither) -> str:
    """d4c.ts getWindowedWaveform, centred in `size` samples: f0 [1, F, 1], index [1, F, size] (floats, unclipped)."""
    j = np.arange(-(size // 2), size // 2, dtype=np.float64)[None, None, :]
    hw = g.op("Floor", [g.add(g.div(g.scalar(ratio * sr / 2), f0), g.scalar(0.5))])
    mask = g.cast(g.op("LessOrEqual", [g.const(np.abs(j), np.float32), hw]), T.FLOAT)
    seg = g.op("Gather", [xs, g.cast(g.op("Min", [g.op("Max", [index, g.scalar(0.0)]), last]), T.INT32)], axis=0)
    angle = g.mul(g.const(math.pi * 2 * j / ratio / sr, np.float32), f0)
    win = g.add(g.mul(g.op("Cos", [angle]), g.scalar(0.5)), g.scalar(0.42 if blackman else 0.5))
    if blackman:
        win = g.add(win, g.mul(g.op("Cos", [g.mul(angle, g.scalar(2.0))]), g.scalar(0.08)))
    win = g.mul(win, mask)
    wave = g.add(g.mul(seg, win), g.mul(g.const(np.asarray(dither)[None, None, :] * SAFEGUARD_D4C, np.float32), mask))
    return g.sub(wave, g.mul(win, g.div(total(g, wave), total(g, win))))


def dc_correction(g: Graph, p: str, f0: str, sr: int, size: int, reach: int) -> str:
    """common.ts dcCorrection of [1, F, size/2 + 1]; `reach`: bins that can lie below f0."""
    pos = g.mul(f0, g.scalar(size / sr))
    base = g.op("Floor", [pos])
    t = g.sub(pos, base)
    src = g.sub(base, g.const(np.arange(reach)[None, None, :], np.float32))
    below = g.cast(g.op("GreaterOrEqual", [src, g.scalar(0.0)]), T.FLOAT)
    at = g.op("Max", [src, g.scalar(0.0)])
    a = g.op("GatherElements", [p, g.cast(at, T.INT64)], axis=2)
    b = g.op("GatherElements", [p, g.cast(g.add(at, g.scalar(1.0)), T.INT64)], axis=2)
    replica = g.add(g.mul(a, g.sub(g.scalar(1.0), t)), g.mul(b, t))
    low = g.add(g.slice(p, 0, reach, 2), g.mul(replica, below))
    return g.op("Concat", [low, g.slice(p, reach, size // 2 + 1, 2)], axis=2)


def smoothed(g: Graph, p: str, width: str, frames: int, half: int, reach: int) -> str:
    """common.ts linearSmoothing of [1, frames, half + 1] over `width` bins [1, frames, 1], at most 2 * reach - 1 of them."""
    n = half + 1
    ext = g.op("Concat", [g.slice(p, reach, 0, 2, step=-1), p, g.slice(p, n - 2, n - 2 - reach, 2, step=-1)], axis=2)
    # Bin m's share of the rectangle: the overlap of [m - 1/2, m + 1/2] with [-width/2, width/2], over width.
    m = g.const(np.abs(np.arange(-reach, reach + 1))[None, None, :], np.float32)
    w2 = g.mul(width, g.scalar(0.5))
    overlap = g.sub(g.op("Min", [w2, g.add(m, g.scalar(0.5))]), g.op("Max", [g.op("Neg", [w2]), g.sub(m, g.scalar(0.5))]))
    weights = g.div(g.op("Relu", [overlap]), width)
    # One frame per channel, each with its own kernel: [1, F, n + 2 reach] * [F, 1, 2 reach + 1].
    return g.op("Conv", [ext, g.op("Transpose", [weights], perm=[1, 0, 2])], group=frames)




def cheaptrick(g: Graph, xs: str, last: str, f0: str, sr: int, w: dict) -> str:
    """cheaptrick.ts cheapTrick -> [1, F, half + 1]."""
    size = w["fftSize"]
    half = size // 2
    f0c = g.op("Where", [g.op("LessOrEqual", [f0, g.scalar(3 * sr / (size - 3))]), g.scalar(500.0), f0])
    j = np.arange(-half, half, dtype=np.float64)[None, None, :]
    hw = g.op("Floor", [g.add(g.div(g.scalar(1.5 * sr), f0c), g.scalar(0.5))])
    mask = g.cast(g.op("LessOrEqual", [g.const(np.abs(j), np.float32), hw]), T.FLOAT)
    index = g.const(np.asarray(w["origins"], dtype=np.float64)[None, :, None] + j, np.float32)
    seg = g.op("Gather", [xs, g.cast(g.op("Min", [g.op("Max", [index, g.scalar(0.0)]), last]), T.INT32)], axis=0)
    win = g.mul(g.add(g.mul(g.op("Cos", [g.mul(g.const(math.pi * j / 1.5 / sr, np.float32), f0c)]), g.scalar(0.5)), g.scalar(0.5)), mask)
    win = g.div(win, g.op("Sqrt", [total(g, g.mul(win, win))]))
    wave = g.mul(seg, win)
    wave = g.sub(wave, g.mul(win, g.div(total(g, wave), total(g, win))))
    p = dc_correction(g, power(g, wave, size), f0c, sr, size, w["dcReach"])
    p = smoothed(g, p, g.mul(f0c, g.scalar(2 / 3 * size / sr)), w["frames"], half, w["smoothReach"])
    # The power of the library's 1e-12 safeguard noise over a window: what a silent frame has.
    log_p = g.op("Log", [g.add(p, g.scalar(1e-21))])
    cep = g.slice(g.take(g.rdft(mirrored(g, log_p, half), size), 0, 3), 0, half + 1, 2)
    q = np.arange(half + 1, dtype=np.float64)[None, None, :] / sr
    angle = g.mul(g.const(math.pi * q, np.float32), f0c)
    sinc = g.op("Where", [g.const(q > 0, np.bool_), g.div(g.op("Sin", [angle]), g.op("Max", [angle, g.scalar(1e-30)])), g.scalar(1.0)])
    comp = g.add(g.mul(g.op("Cos", [g.mul(angle, g.scalar(2.0))]), g.scalar(2 * Q1)), g.scalar(1 - 2 * Q1))
    cep = g.mul(g.mul(cep, g.mul(sinc, comp)), g.scalar(1.0 / size))
    return g.op("Exp", [g.slice(g.take(g.rdft(mirrored(g, cep, half), size), 0, 3), 0, half + 1, 2)])


def d4c(g: Graph, xs: str, last: str, f0: str, sr: int, w: dict) -> str:
    """d4c.ts d4c -> [1, F, half + 1] (the envelope's bins)."""
    size = w["d4cFftSize"]
    half = size // 2
    frames = w["frames"]
    j = np.arange(-half, half, dtype=np.float64)[None, None, :]
    base = np.asarray(w["positions"], dtype=np.float64) * sr
    whole = np.floor(base)
    fixed = g.const(np.asarray(w["origins"], dtype=np.float64)[None, :, None] + j, np.float32)
    dither = np.asarray(w["dither"]).reshape(4, size)
    voiced = g.op("Greater", [f0, g.scalar(0.0)])

    # Love train: the share of the 100-7900 Hz power that lies below 4000 Hz.
    lt = power(g, windowed(g, xs, last, g.op("Max", [g.op("Where", [voiced, f0, g.scalar(500.0)]), g.scalar(LOVE_TRAIN_FLOOR)]), fixed, 3, True, sr, size, dither[0]), size)
    b0, b1, b2 = (math.ceil(hz * size / sr) for hz in (100, 4000, 7900))
    ap0 = g.div(total(g, g.slice(lt, b0 + 1, b1 + 1, 2)), g.op("Max", [total(g, g.slice(lt, b0 + 1, b2 + 1, 2)), g.scalar(1e-37)]))
    periodic = g.op("And", [voiced, g.op("Greater", [ap0, g.scalar(THRESHOLD)])])

    cf0 = g.op("Max", [f0, g.scalar(D4C_FLOOR)])
    quarter = g.div(g.scalar(0.25 * sr), cf0)
    centroid = None
    for sign, noise in ((-1.0, dither[1]), (1.0, dither[2])):
        # matlabRound((position -+ 1 / (4 f0)) fs + 0.001), the frame's whole samples kept apart from the rest.
        offset = g.op("Floor", [g.add(g.mul(quarter, g.scalar(sign)), g.const((base - whole)[None, :, None] + 0.001 + 0.5, np.float32))])
        index = g.add(g.const(whole[None, :, None] + j, np.float32), offset)
        wave = windowed(g, xs, last, cf0, index, 4, True, sr, size, noise)
        wave = g.div(wave, g.op("Sqrt", [g.op("Max", [total(g, g.mul(wave, wave)), g.scalar(1e-37)])]))
        hw = g.op("Floor", [g.add(g.div(g.scalar(2.0 * sr), cf0), g.scalar(0.5))])
        ramp = g.op("Relu", [g.add(g.add(g.const(j, np.float32), hw), g.scalar(1.0))])
        ar, ai = half_dft(g, wave, size)
        br, bi = half_dft(g, g.mul(wave, ramp), size)
        c = g.add(g.mul(br, ar), g.mul(ai, bi))
        centroid = c if centroid is None else g.add(centroid, c)
    centroid = dc_correction(g, centroid, cf0, sr, size, w["d4cDcReach"])

    width = g.mul(cf0, g.scalar(size / sr))
    reach = w["d4cSmoothReach"]
    pw = power(g, windowed(g, xs, last, cf0, fixed, 4, False, sr, size, dither[3]), size)
    pw = smoothed(g, dc_correction(g, pw, cf0, sr, size, w["d4cDcReach"]), width, frames, half, reach)
    gd = smoothed(g, g.div(centroid, g.op("Max", [pw, g.scalar(1e-37)])), g.mul(width, g.scalar(0.5)), frames, half, reach // 2 + 1)
    gd = g.sub(gd, smoothed(g, gd, width, frames, half, reach))

    # Coarse aperiodicity: one band per row of the batch axis.
    window = np.asarray(w["bandWindow"])
    count = w["bands"]
    hwin = len(window) // 2
    boundary = int(math.floor(size * 8 / len(window) + 0.5))
    bands = [g.slice(gd, c - hwin, c + hwin + 1, 2) for c in (int(BAND_HZ * (i + 1) * size / sr) for i in range(count))]
    bp = power(g, g.mul(g.op("Concat", bands, axis=0), g.const(window[None, None, :], np.float32)), size)
    top, unused = g.name("topk"), g.name("topk_index")
    g.nodes.append(h.make_node("TopK", [bp, g.ints(boundary + 1)], [top, unused], axis=2, largest=1, sorted=1))
    edge = g.slice(top, boundary, boundary + 1, 2)
    low = total(g, g.mul(bp, g.cast(g.op("Less", [bp, edge]), T.FLOAT)))
    ratio = g.div(g.op("Max", [low, g.scalar(1e-37)]), g.op("Max", [total(g, bp), g.scalar(1e-37)]))
    coarse = g.mul(g.op("Log", [ratio]), g.scalar(10 / math.log(10)))
    # [count, F, 1] -> [1, F, count]
    coarse = g.op("Transpose", [coarse], perm=[2, 1, 0])
    coarse = g.op("Min", [g.add(coarse, g.div(g.sub(cf0, g.scalar(100.0)), g.scalar(50.0))), g.scalar(0.0)])

    # interp1 over frequency: 0 Hz at -60 dB, the bands, fs/2 at -1e-12 dB.
    out_half = w["fftSize"] // 2
    axis = np.concatenate([np.arange(count + 1) * BAND_HZ, [sr / 2]])
    matrix = np.zeros((count + 2, out_half + 1))
    for i in range(out_half + 1):
        f = i * sr / w["fftSize"]
        k = min(count, int(np.searchsorted(axis, f, side="right")) - 1)
        s = (f - axis[k]) / (axis[k + 1] - axis[k])
        matrix[k, i] += 1 - s
        matrix[k + 1, i] += s
    ends = -60.0 * matrix[0] - 1e-12 * matrix[count + 1]
    db = g.add(g.op("MatMul", [coarse, g.const(matrix[1:count + 1], np.float32)]), g.const(ends[None, None, :], np.float32))
    ap = g.op("Exp", [g.mul(db, g.scalar(math.log(10) / 20))])
    return g.op("Where", [periodic, ap, g.scalar(1.0)]), frames


def minimum_phase(g: Graph, log_spec: str, size: int):
    """common.ts minimumPhaseSpectrum of [1, P, half + 1] -> re, im."""
    half = size // 2
    fold = np.zeros(size)
    fold[0] = fold[half] = 1
    fold[1:half] = 2
    cep = g.mul(g.take(g.rdft(mirrored(g, log_spec, half), size), 0, 3), g.const(fold[None, None, :], np.float32))
    re, im = half_dft(g, cep, size)
    mag = g.op("Exp", [g.mul(re, g.scalar(1.0 / size))])
    phase = g.mul(im, g.scalar(1.0 / size))
    return g.mul(mag, g.op("Cos", [phase])), g.mul(mag, g.op("Sin", [phase]))


def response(g: Graph, re: str, im: str, size: int) -> str:
    """The real inverse DFT (over size) of a half spectrum [1, P, half + 1], halves swapped (fftshift)."""
    half = size // 2
    inner = np.ones(half + 1)
    inner[0] = inner[half] = 0
    im = g.mul(im, g.const(inner[None, None, :], np.float32))
    full_re = mirrored(g, re, half)
    full_im = g.op("Concat", [im, g.op("Neg", [g.slice(im, half - 1, 0, 2, step=-1)])], axis=2)
    z = g.op("Concat", [g.op("Unsqueeze", [full_re, g.ints(3)]), g.op("Unsqueeze", [full_im, g.ints(3)])], axis=3)
    y = g.take(g.dft(z, size, inverse=True), 0, 3)
    return g.op("Concat", [g.slice(y, half, size, 2), g.slice(y, 0, half, 2)], axis=2)


def synthesis(g: Graph, sp: str, ap: str, noise: str, pulses: str, n: int, w: dict) -> str:
    """synthesis.ts worldSynthesis for the pulses of one run -> y [n]."""
    size = w["fftSize"]
    half = size // 2
    col = lambda k: g.op("Unsqueeze", [g.op("Unsqueeze", [g.take(pulses, k, 1), g.ints(0)]), g.ints(2)])  # [1, P, 1]
    rows = lambda k: g.cast(g.take(pulses, k, 1), T.INT32)
    a, vuv, delay, start, nsize, index = (col(k) for k in range(2, 8))
    keep = g.sub(g.scalar(1.0), a)
    mix = lambda t: g.add(g.mul(to3(g, g.op("Gather", [t, rows(0)], axis=0)), keep), g.mul(to3(g, g.op("Gather", [t, rows(1)], axis=0)), a))
    env = mix(g.op("Abs", [sp]))
    ap2 = mix(g.op("Clip", [ap, g.scalar(0.001), g.scalar(1.0)]))
    ap2 = g.mul(ap2, ap2)

    # Periodic response: minimum phase, a fractional-sample delay, DC removed.
    active = g.cast(g.op("And", [g.op("Greater", [vuv, g.scalar(0.5)]), g.op("LessOrEqual", [g.slice(ap2, 0, 1, 2), g.scalar(0.999)])]), T.FLOAT)
    log_p = g.mul(g.op("Log", [g.add(g.mul(env, g.sub(g.scalar(1.0), ap2)), g.scalar(1e-12))]), g.scalar(0.5))
    re, im = minimum_phase(g, log_p, size)
    theta = g.mul(delay, g.const(np.arange(half + 1)[None, None, :], np.float32))
    c, s = g.op("Cos", [theta]), g.op("Abs", [g.op("Sin", [theta])])
    shifted = response(g, g.add(g.mul(re, c), g.mul(im, s)), g.sub(g.mul(im, c), g.mul(re, s)), size)
    second = g.slice(shifted, half, size, 2)
    periodic = g.op("Pad", [second, g.ints(0, 0, half, 0, 0, 0)])
    periodic = g.sub(periodic, g.mul(total(g, second), g.const(np.asarray(w["dcRemover"])[None, None, :], np.float32)))
    periodic = g.mul(periodic, g.mul(active, g.op("Sqrt", [nsize])))

    # Aperiodic response: the pulse's stretch of noise, mean removed, through the minimum-phase filter.
    i = g.const(np.arange(size)[None, None, :], np.float32)
    inside = g.cast(g.op("Less", [i, nsize]), T.FLOAT)
    draw = g.mul(g.op("Gather", [noise, g.cast(g.add(start, i), T.INT32)], axis=0), inside)
    draw = g.mul(g.sub(draw, g.div(total(g, draw), g.op("Max", [nsize, g.scalar(1.0)]))), inside)
    nr, ni = half_dft(g, draw, size)
    log_a = g.mul(g.op("Log", [g.op("Where", [g.op("Greater", [vuv, g.scalar(0.0)]), g.mul(env, ap2), env])]), g.scalar(0.5))
    re, im = minimum_phase(g, log_a, size)
    aperiodic = response(g, g.sub(g.mul(re, nr), g.mul(im, ni)), g.add(g.mul(re, ni), g.mul(im, nr)), size)

    # Overlap-add: sample j of pulse p lands on index[p] - half + 1 + j.
    classes = w["classes"]
    slots = w["pulses"] // classes
    length = n + 2 * size
    by_class = lambda t: g.op("Reshape", [g.op("Transpose", [g.op("Reshape", [t, g.ints(slots, classes, size)])], perm=[1, 0, 2]), g.ints(classes, slots * size)])
    at = by_class(g.cast(g.add(index, g.const(np.arange(size)[None, None, :] + 1.0, np.float32)), T.INT64))
    zeros = g.op("Expand", [g.scalar(0.0), g.ints(classes, length)])
    spread = g.op("ScatterElements", [zeros, at, by_class(g.add(periodic, aperiodic))], axis=1)
    return g.slice(g.op("ReduceSum", [spread, g.ints(0)], keepdims=0), half, half + n, 0)


def build(sr: int, out: str) -> None:
    with open(os.path.join(out, "tables_%d.json" % sr), encoding="ascii") as file:
        tables = json.load(file)
    n, w = tables["maxSamples"], tables["world"]
    frames, bins = w["frames"], w["fftSize"] // 2 + 1
    info = lambda name, kind, shape: h.make_tensor_value_info(name, kind, shape)

    g = Graph()
    xs = g.op("Reshape", ["x", g.ints(n)])
    last = g.sub(g.cast("length", T.FLOAT), g.scalar(1.0))
    f0 = g.op("Reshape", ["f0", g.ints(1, frames, 1)])
    sp = cheaptrick(g, xs, last, f0, sr, w)
    ap, _ = d4c(g, xs, last, f0, sr, w)
    g.save(os.path.join(out, "world_analysis_%d.onnx" % sr),
           [info("x", T.FLOAT, [1, n]), info("length", T.INT64, []), info("f0", T.FLOAT, [frames])],
           [(g.op("Squeeze", [sp, g.ints(0)]), "sp", [frames, bins]), (g.op("Squeeze", [ap, g.ints(0)]), "ap", [frames, bins])])

    g = Graph()
    y = synthesis(g, "sp", "ap", "noise", "pulses", n, w)
    g.save(os.path.join(out, "world_synth_%d.onnx" % sr),
           [info("sp", T.FLOAT, [frames, bins]), info("ap", T.FLOAT, [frames, bins]), info("noise", T.FLOAT, [n + w["fftSize"]]), info("pulses", T.FLOAT, [w["pulses"], 8])],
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
