"""world_graphs.py - the WORLD vocoder (src/world) as ONNX graphs for the GPU.

    node --experimental-strip-types --no-warnings bench/gpu/tables.ts   # first: the library's tables
    <python> bench/gpu/world_graphs.py [--out .scratch/models/gpu-dsp] [--rates 44100,48000]

Writes, per sample rate, the graphs bench/gpu/world.ts runs on DirectML.
Shapes are fixed, as in graphs.py: N samples (the bench's longest clip), F
frames of 5 ms, P pulses per synthesis run.

  world_analysis_<sr>.onnx   x [1, N], length [], f0 [F] -> sp [F, H + 1],
                             ap [F, bands + 1]: src/world/cheaptrick.ts
                             and src/world/d4c.ts for a given f0 (0 =
                             unvoiced). ap is D4C before its last step:
                             the bands' aperiodicity in dB, then 1 where
                             the frame is periodic. The synthesis graph
                             does the step (interpolation over the bins),
                             so 5 MB less comes back from the device per
                             signal (2.5 ms) and goes up per run.
  world_synth_<sr>.onnx      sp [F, H + 1], ap [F, bands + 1], noise
  world_synth_small_<sr>     [N + S], pulses [P, 8] -> y [N]:
                             src/world/synthesis.ts, one response per
                             pulse, overlap-added; P is world.pulses, and
                             world.pulsesSmall for the small graph (most
                             clips need no more). The pulse times come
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
    largest instead of sorting;
  - the minimum phase (common.ts minimumPhaseSpectrum) is the log spectrum
    times a matrix: its two transforms are linear in the log spectrum, the
    magnitude they return is the spectrum they were given, and the phase is
    what the matrix holds (the transforms' response to each bin).

Where the time goes on DirectML decides the layout (measured on an RTX 3060,
1201 frames; .scratch/gpu-dsp/mw*.py):
  - a DFT of [F, 4096] costs 3.6 ms, real or complex input alike, so two
    real signals go through one transform as a + i b (pair_dft), and two
    real results come out of one inverse transform (synthesis);
  - a real signal of S samples also goes through a complex transform of
    S / 2 (real_dft), at half the cost;
  - a product with a constant matrix is cheaper than a DFT when the input
    is short (D4C's bands: 513 samples into 4096 bins), the sequence is
    even (CheapTrick's lifter) or two transforms collapse into one map
    (the minimum phase);
  - reading sp and ap [F, H + 1] back takes 5 ms;
  - TopK sorts the whole axis: 25 ms for 5 bands of 2049 bins, 4.5 ms for
    257 values, so the rank is found on block maxima first (kth_largest);
  - a grouped Conv is fast up to 49 taps (0.8 ms) and 7 ms and more above,
    so wider kernels run in pieces (smoothed).

The overlap-add has no scatter-add: the responses of one class of pulses do
not overlap (bench/gpu/world.ts checks that K pulses span at least S samples
and puts pulse p of a run in row (p mod K) * P / K + floor(p / K)), so each
class is a plain scatter into its own row and the rows are summed.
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
# The most taps DirectML's grouped Conv takes on its fast path (49 measured).
CONV_TAPS = 48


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


def pair_dft(g: Graph, a: str, b: str, size: int):
    """One transform for the DFTs A and B of real a and b [1, F, size] -> Re Z, Im Z, Re M, Im M over bins 0..size/2.

    Z = DFT(a + i b) = A + i B and M[k] = Z[-k], whose conjugate is A[k] - i B[k] since both are real:
      2 A = (Re Z + Re M) + i (Im Z - Im M)        2 B = (Im Z + Im M) + i (Re M - Re Z)
      2 Re(A conj B) = Im(Z M) = Re Z Im M + Im Z Re M
    """
    half = size // 2
    z = g.dft(g.op("Concat", [g.op("Unsqueeze", [a, g.ints(3)]), g.op("Unsqueeze", [b, g.ints(3)])], axis=3), size)
    m = g.op("Gather", [z, g.const((size - np.arange(half + 1)) % size, np.int32)], axis=2)
    z = g.slice(z, 0, half + 1, 2)
    return g.take(z, 0, 3), g.take(z, 1, 3), g.take(m, 0, 3), g.take(m, 1, 3)


def reach_of(sr: int, w: dict) -> int:
    """Samples a window can lie from a frame's centre: half of D4C's transform and a quarter period of its lowest f0."""
    return w["d4cFftSize"] // 2 + math.ceil(0.25 * sr / D4C_FLOOR) + 2


def extended(g: Graph, xs: str, last: str, n: int, pad: int) -> str:
    """The signal with `pad` samples before it and after its n, read as the library reads past the ends (the first and the last sample again)."""
    index = g.op("Min", [g.const(np.maximum(np.arange(-pad, n + pad + 1), 0), np.float32), last])
    return g.op("Gather", [xs, g.cast(index, T.INT32)], axis=0)


def segment(g: Graph, xe: str, pad: int, centre: str, size: int) -> str:
    """The `size` samples of `extended` around each frame's centre [1, F, 1] (int32) -> [1, F, size]."""
    return g.op("Gather", [xe, g.add(g.const(np.arange(-(size // 2), size // 2)[None, None, :] + pad, np.int32), centre)], axis=0)


def taper(g: Graph, f0: str, ratio: float, sr: int, size: int):
    """d4c.ts getWindowedWaveform's window over `size` centred samples, f0 [1, F, 1] -> its half width, mask and cosine."""
    j = np.arange(-(size // 2), size // 2, dtype=np.float64)[None, None, :]
    hw = g.op("Floor", [g.add(g.div(g.scalar(ratio * sr / 2), f0), g.scalar(0.5))])
    mask = g.cast(g.op("LessOrEqual", [g.const(np.abs(j), np.float32), hw]), T.FLOAT)
    return hw, mask, g.op("Cos", [g.mul(g.const(math.pi * 2 * j / ratio / sr, np.float32), f0)])


def hanning(g: Graph, mask: str, cos: str):
    """-> the window and its sum."""
    win = g.mul(g.add(g.mul(cos, g.scalar(0.5)), g.scalar(0.5)), mask)
    return win, total(g, win)


def blackman(g: Graph, mask: str, cos: str):
    """-> the window and its sum. 0.42 + 0.5 cos a + 0.08 cos 2a, with cos 2a as 2 cos^2 a - 1."""
    win = g.mul(g.add(g.mul(g.add(g.mul(cos, g.scalar(0.16)), g.scalar(0.5)), cos), g.scalar(0.34)), mask)
    return win, total(g, win)


def windowed(g: Graph, seg: str, window, mask: str, dither) -> str:
    """d4c.ts getWindowedWaveform of a segment [1, F, size] under `window` (hanning or blackman above)."""
    win, win_sum = window
    wave = g.add(g.mul(seg, win), g.mul(g.const(np.asarray(dither)[None, None, :] * SAFEGUARD_D4C, np.float32), mask))
    return g.sub(wave, g.mul(win, g.div(total(g, wave), win_sum)))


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
    taps = 2 * reach + 1
    ext = g.op("Concat", [g.slice(p, reach, 0, 2, step=-1), p, g.slice(p, n - 2, n - 2 - reach, 2, step=-1)], axis=2)
    # Bin m's share of the rectangle: the overlap of [m - 1/2, m + 1/2] with [-width/2, width/2], over width.
    m = g.const(np.abs(np.arange(-reach, reach + 1))[None, None, :], np.float32)
    w2 = g.mul(width, g.scalar(0.5))
    overlap = g.sub(g.op("Min", [w2, g.add(m, g.scalar(0.5))]), g.op("Max", [g.op("Neg", [w2]), g.sub(m, g.scalar(0.5))]))
    # One frame per channel, each with its own kernel: [1, F, n + 2 reach] * [F, 1, 2 reach + 1].
    kernel = g.op("Transpose", [g.div(g.op("Relu", [overlap]), width)], perm=[1, 0, 2])
    if taps <= CONV_TAPS:
        return g.op("Conv", [ext, kernel], group=frames)
    # In pieces of CONV_TAPS taps: sum_t ext[i + t] k[t] over t in [a, b) is the piece's kernel on ext from a on.
    out = None
    for a in range(0, taps, CONV_TAPS):
        b = min(taps, a + CONV_TAPS)
        part = g.op("Conv", [g.slice(ext, a, a + n + b - a - 1, 2), g.slice(kernel, a, b, 2)], group=frames)
        out = part if out is None else g.add(out, part)
    return out


def kth_largest(g: Graph, x: str, k: int, n: int) -> str:
    """The k-th largest value along axis 2 of x [1, R, n] (no negative values) -> [1, R, 1].

    The k largest values lie in the k blocks with the largest maxima, so each TopK sees few
    values: the maxima of the blocks of 8, then of the halves of the k blocks it keeps, then the
    values of the k halves it keeps.
    """
    coarse, fine = 8, 4
    count = -(-n // coarse)
    if count < k:
        raise ValueError("kth_largest: %d values make %d blocks of %d, fewer than k = %d" % (n, count, coarse, k))
    padded = g.op("Pad", [x, g.ints(0, 0, 0, 0, 0, count * coarse - n)])

    def largest(values: str):
        """The k largest along axis 2, in no order, and their positions."""
        top, index = g.name("topk"), g.name("topk_index")
        g.nodes.append(h.make_node("TopK", [values, g.ints(k)], [top, index], axis=2, largest=1, sorted=0))
        return top, index

    def children(index: str, per: int) -> str:
        """[1, R, k] block numbers -> [1, R, k * per]: the numbers of the `per` parts of each."""
        spread = g.add(g.mul(g.op("Unsqueeze", [index, g.ints(3)]), g.scalar(per, np.int64)), g.const(np.arange(per)[None, None, None, :], np.int64))
        return g.op("Reshape", [spread, g.ints(0, 0, k * per)])

    _, blocks = largest(g.op("MaxPool", [padded], kernel_shape=[coarse], strides=[coarse]))
    halves = children(blocks, coarse // fine)
    _, best = largest(g.op("GatherElements", [g.op("MaxPool", [padded], kernel_shape=[fine], strides=[fine]), halves], axis=2))
    values = g.op("GatherElements", [padded, children(g.op("GatherElements", [halves, best], axis=2), fine)], axis=2)
    top, _ = largest(values)
    return g.op("ReduceMin", [top], axes=[2], keepdims=1)


def cheaptrick(g: Graph, xe: str, f0: str, sr: int, w: dict) -> str:
    """cheaptrick.ts cheapTrick of the extended signal -> [1, F, half + 1]."""
    size = w["fftSize"]
    half = size // 2
    f0c = g.op("Where", [g.op("LessOrEqual", [f0, g.scalar(3 * sr / (size - 3))]), g.scalar(500.0), f0])
    j = np.arange(-half, half, dtype=np.float64)[None, None, :]
    hw = g.op("Floor", [g.add(g.div(g.scalar(1.5 * sr), f0c), g.scalar(0.5))])
    mask = g.cast(g.op("LessOrEqual", [g.const(np.abs(j), np.float32), hw]), T.FLOAT)
    seg = segment(g, xe, reach_of(sr, w), g.const(np.asarray(w["origins"])[None, :, None], np.int32), size)
    win = g.mul(g.add(g.mul(g.op("Cos", [g.mul(g.const(math.pi * j / 1.5 / sr, np.float32), f0c)]), g.scalar(0.5)), g.scalar(0.5)), mask)
    win = g.div(win, g.op("Sqrt", [total(g, g.mul(win, win))]))
    wave = g.mul(seg, win)
    wave = g.sub(wave, g.mul(win, g.div(total(g, wave), total(g, win))))
    p = dc_correction(g, power(g, wave, size), f0c, sr, size, w["dcReach"])
    p = smoothed(g, p, g.mul(f0c, g.scalar(2 / 3 * size / sr)), w["frames"], half, w["smoothReach"])
    # The power of the library's 1e-12 safeguard noise over a window: what a silent frame has.
    log_p = g.op("Log", [g.add(p, g.scalar(1e-21))])
    # The DFT of a mirrored (even) sequence, bins 0..half, is a product with cosines, and so is the way back.
    # The lifter is 1 at quefrency 0, so the frame's level goes around it: float32 keeps its digits for the shape.
    level = g.op("ReduceMean", [log_p], axes=[2], keepdims=1)
    weight = np.full(half + 1, 2.0)
    weight[0] = weight[half] = 1
    cosines = g.const(weight[:, None] * np.cos(2 * math.pi * np.arange(half + 1)[:, None] * np.arange(half + 1)[None, :] / size), np.float32)
    cep = g.op("MatMul", [g.sub(log_p, level), cosines])
    q = np.arange(half + 1, dtype=np.float64)[None, None, :] / sr
    angle = g.mul(g.const(math.pi * q, np.float32), f0c)
    sinc = g.op("Where", [g.const(q > 0, np.bool_), g.div(g.op("Sin", [angle]), g.op("Max", [angle, g.scalar(1e-30)])), g.scalar(1.0)])
    comp = g.add(g.mul(g.op("Cos", [g.mul(angle, g.scalar(2.0))]), g.scalar(2 * Q1)), g.scalar(1 - 2 * Q1))
    cep = g.mul(g.mul(cep, g.mul(sinc, comp)), g.scalar(1.0 / size))
    return g.op("Exp", [g.add(g.op("MatMul", [cep, cosines]), level)])


def d4c(g: Graph, xe: str, f0: str, sr: int, w: dict) -> str:
    """d4c.ts d4c of the extended signal up to its bands -> [1, F, bands + 1]: the bands' aperiodicity in dB, then 1 where the frame is periodic."""
    size = w["d4cFftSize"]
    pad = reach_of(sr, w)
    half = size // 2
    frames = w["frames"]
    base = np.asarray(w["positions"], dtype=np.float64) * sr
    whole = np.floor(base)
    dither = np.asarray(w["dither"]).reshape(4, size)
    voiced = g.op("Greater", [f0, g.scalar(0.0)])
    cf0 = g.op("Max", [f0, g.scalar(D4C_FLOOR)])
    # The two windows of 4 periods: Blackman for the centroids, Hanning for the power.
    hw, mask, cos = taper(g, cf0, 4, sr, size)
    black = blackman(g, mask, cos)
    centred = segment(g, xe, pad, g.const(np.asarray(w["origins"])[None, :, None], np.int32), size)

    # Love train (the share of the 100-7900 Hz power that lies below 4000 Hz) and the power spectrum, in one transform.
    lt_f0 = g.op("Max", [g.op("Where", [voiced, f0, g.scalar(500.0)]), g.scalar(LOVE_TRAIN_FLOOR)])
    _, lt_mask, lt_cos = taper(g, lt_f0, 3, sr, size)
    lt_wave = windowed(g, centred, blackman(g, lt_mask, lt_cos), lt_mask, dither[0])
    zr, zi, mr, mi = pair_dft(g, lt_wave, windowed(g, centred, hanning(g, mask, cos), mask, dither[3]), size)
    b0, b1, b2 = (math.ceil(hz * size / sr) for hz in (100, 4000, 7900))
    band = lambda t: g.slice(t, b0 + 1, b2 + 1, 2)
    lr, li = g.add(band(zr), band(mr)), g.sub(band(zi), band(mi))
    lt = g.add(g.mul(lr, lr), g.mul(li, li))
    ap0 = g.div(total(g, g.slice(lt, 0, b1 - b0, 2)), g.op("Max", [total(g, lt), g.scalar(1e-37)]))
    periodic = g.op("And", [voiced, g.op("Greater", [ap0, g.scalar(THRESHOLD)])])
    pr, pi = g.add(zi, mi), g.sub(mr, zr)
    pw = g.mul(g.add(g.mul(pr, pr), g.mul(pi, pi)), g.scalar(0.25))

    # Static centroid: the wave and the wave under a ramp, a quarter period either side, one transform each.
    quarter = g.div(g.scalar(0.25 * sr), cf0)
    # The ramp (j + hw + 1 from the window's first sample on) over hw + 1, so that both signals of a pair
    # have the same scale; the wave is zero where the ramp would be negative.
    steps = g.add(hw, g.scalar(1.0))
    ramp = g.add(g.div(g.const(np.arange(-half, half)[None, None, :], np.float32), steps), g.scalar(1.0))
    centroid = None
    for sign, noise in ((-1.0, dither[1]), (1.0, dither[2])):
        # matlabRound((position -+ 1 / (4 f0)) fs + 0.001), the frame's whole samples kept apart from the rest.
        offset = g.op("Floor", [g.add(g.mul(quarter, g.scalar(sign)), g.const((base - whole)[None, :, None] + 0.001 + 0.5, np.float32))])
        seg = segment(g, xe, pad, g.cast(g.add(offset, g.const(whole[None, :, None], np.float32)), T.INT32), size)
        wave = windowed(g, seg, black, mask, noise)
        zr, zi, mr, mi = pair_dft(g, wave, g.mul(wave, ramp), size)
        # The library scales the wave to unit energy first: both spectra by 1 / sqrt(energy).
        c = g.div(g.add(g.mul(zr, mi), g.mul(zi, mr)), g.op("Max", [total(g, g.mul(wave, wave)), g.scalar(1e-37)]))
        centroid = c if centroid is None else g.add(centroid, c)
    # pair_dft's factor of 2 and the ramp's scale.
    centroid = g.mul(centroid, g.mul(steps, g.scalar(0.5)))
    centroid = dc_correction(g, centroid, cf0, sr, size, w["d4cDcReach"])

    width = g.mul(cf0, g.scalar(size / sr))
    reach = w["d4cSmoothReach"]
    pw = smoothed(g, dc_correction(g, pw, cf0, sr, size, w["d4cDcReach"]), width, frames, half, reach)
    gd = smoothed(g, g.div(centroid, g.op("Max", [pw, g.scalar(1e-37)])), g.mul(width, g.scalar(0.5)), frames, half, reach // 2 + 1)
    gd = g.sub(gd, smoothed(g, gd, width, frames, half, reach))

    # Coarse aperiodicity. A band's spectrum is its even part times cosines and its odd part times sines
    # (the library's window is symmetric and is part of both tables).
    window = np.asarray(w["bandWindow"], dtype=np.float64)
    count = w["bands"]
    hwin = len(window) // 2
    if len(window) != 2 * hwin + 1 or np.abs(window - window[::-1]).max() > 1e-12:
        raise ValueError("the band transform takes D4C's window as symmetric about its middle sample")
    boundary = int(math.floor(size * 8 / len(window) + 0.5))
    centres = np.asarray([int(BAND_HZ * (i + 1) * size / sr) for i in range(count)])[:, None]
    right = g.op("Gather", [gd, g.const(centres + np.arange(hwin + 1)[None, :], np.int32)], axis=2)
    left = g.op("Gather", [gd, g.const(centres - np.arange(hwin + 1)[None, :], np.int32)], axis=2)
    turn = 2 * math.pi * np.arange(hwin + 1)[:, None] * np.arange(half + 1)[None, :] / size
    cosines = window[hwin:, None] * np.cos(turn)
    cosines[0] *= 0.5
    re = g.op("MatMul", [g.add(right, left), g.const(cosines, np.float32)])
    im = g.op("MatMul", [g.sub(right, left), g.const(window[hwin:, None] * np.sin(turn), np.float32)])
    # [1, F, count, half + 1] -> one row per frame and band.
    bp = g.op("Reshape", [g.add(g.mul(re, re), g.mul(im, im)), g.ints(1, frames * count, half + 1)])
    edge = kth_largest(g, bp, boundary + 1, half + 1)
    low = total(g, g.op("Where", [g.op("Less", [bp, edge]), bp, g.scalar(0.0)]))
    ratio = g.div(g.op("Max", [low, g.scalar(1e-37)]), g.op("Max", [total(g, bp), g.scalar(1e-37)]))
    coarse = g.op("Reshape", [g.mul(g.op("Log", [ratio]), g.scalar(10 / math.log(10))), g.ints(1, frames, count)])
    coarse = g.op("Min", [g.add(coarse, g.div(g.sub(cf0, g.scalar(100.0)), g.scalar(50.0))), g.scalar(0.0)])
    return g.op("Concat", [coarse, g.cast(periodic, T.FLOAT)], axis=2)


def aperiodicity(g: Graph, bands: str, sr: int, w: dict) -> str:
    """d4c.ts d4c's last step, from the analysis graph's ap [F, bands + 1] -> the aperiodicity of the envelope's bins [F, half + 1]."""
    count = w["bands"]
    coarse = g.slice(bands, 0, count, 1)
    periodic = g.op("Greater", [g.slice(bands, count, count + 1, 1), g.scalar(0.5)])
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
    db = g.add(g.op("MatMul", [coarse, g.const(matrix[1:count + 1], np.float32)]), g.const(ends[None, :], np.float32))
    ap = g.op("Exp", [g.mul(db, g.scalar(math.log(10) / 20))])
    return g.op("Where", [periodic, ap, g.scalar(1.0)])


def phase_matrix(size: int):
    """common.ts minimumPhaseSpectrum's phase as a map: [half + 1, half + 1], log power spectrum (bins 0..half) times it.

    Row k is what the library's two transforms return for a log spectrum that is 1 at bin k: the
    cepstrum of the mirrored spectrum, folded onto its causal half, transformed back; the imaginary
    part over `size`. The library takes half the log power; the half is in the matrix.
    """
    half = size // 2
    unit = np.eye(half + 1)
    fold = np.zeros(size)
    fold[0] = fold[half] = 1
    fold[1:half] = 2
    cep = np.real(np.fft.fft(np.concatenate([unit, unit[:, half - 1:0:-1]], axis=1), axis=1)) * fold[None, :]
    return np.imag(np.fft.fft(cep, axis=1))[:, :half + 1] / size / 2


def real_dft(g: Graph, x: str, size: int):
    """The DFT of real x [1, P, size], bins 0..size/2, from a complex transform of half the size -> re, im.

    The even samples as real parts and the odd ones as imaginary parts: Z = E + i O over size/2 bins, E and
    O the transforms of the two (pair_dft's algebra takes them apart), and X[k] = E[k] + exp(-2 pi i k / size) O[k].
    """
    half = size // 2
    k = np.arange(half + 1)
    z = g.dft(g.op("Reshape", [x, g.ints(0, 0, half, 2)]), half)
    zk, zm = g.op("Gather", [z, g.const(k % half, np.int32)], axis=2), g.op("Gather", [z, g.const((half - k) % half, np.int32)], axis=2)
    zr, zi, mr, mi = g.take(zk, 0, 3), g.take(zk, 1, 3), g.take(zm, 0, 3), g.take(zm, 1, 3)
    # Twice E and O; the halves are in the turn's tables.
    er, ei, o_r, oi = g.add(zr, mr), g.sub(zi, mi), g.add(zi, mi), g.sub(mr, zr)
    cos, sin = (g.const(0.5 * f(2 * math.pi * k / size)[None, None, :], np.float32) for f in (np.cos, np.sin))
    re = g.add(g.mul(er, g.scalar(0.5)), g.add(g.mul(o_r, cos), g.mul(oi, sin)))
    im = g.add(g.mul(ei, g.scalar(0.5)), g.sub(g.mul(oi, cos), g.mul(o_r, sin)))
    return re, im


def synthesis(g: Graph, sp: str, bands: str, noise: str, pulses: str, n: int, count: int, sr: int, w: dict) -> str:
    """synthesis.ts worldSynthesis for the `count` pulses of one run, from the analysis graph's sp and ap -> y [n]."""
    ap = aperiodicity(g, bands, sr, w)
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

    # The two minimum-phase spectra, periodic then aperiodic: [2, P, half + 1].
    active = g.cast(g.op("And", [g.op("Greater", [vuv, g.scalar(0.5)]), g.op("LessOrEqual", [g.slice(ap2, 0, 1, 2), g.scalar(0.999)])]), T.FLOAT)
    power_p = g.add(g.mul(env, g.sub(g.scalar(1.0), ap2)), g.scalar(1e-12))
    power_a = g.op("Where", [g.op("Greater", [vuv, g.scalar(0.0)]), g.mul(env, ap2), env])
    both = g.op("Concat", [power_p, power_a], axis=0)
    log_both = g.op("Log", [both])
    # A level has no phase: without the row's mean the product keeps float32's digits for the shape.
    log_both = g.sub(log_both, g.op("ReduceMean", [log_both], axes=[2], keepdims=1))
    phase = g.op("MatMul", [log_both, g.const(phase_matrix(size), np.float32)])
    # The periodic response's fractional-sample delay: the library turns the spectrum by cos(d k) and
    # sqrt(1 - cos^2), which is sin(d k) for the delays it has (d k in [0, pi]).
    turn = np.zeros((2, 1, half + 1))
    turn[0, 0] = np.arange(half + 1)
    phase = g.sub(phase, g.mul(delay, g.const(turn, np.float32)))
    mag = g.op("Sqrt", [both])
    re, im = g.mul(mag, g.op("Cos", [phase])), g.mul(mag, g.op("Sin", [phase]))
    pr, ar = g.slice(re, 0, 1, 0), g.slice(re, 1, 2, 0)
    pi, ai = g.slice(im, 0, 1, 0), g.slice(im, 1, 2, 0)

    # Aperiodic: the pulse's stretch of noise, mean removed, through the minimum-phase filter.
    i = g.const(np.arange(size)[None, None, :], np.float32)
    inside = g.cast(g.op("Less", [i, nsize]), T.FLOAT)
    draw = g.mul(g.op("Gather", [noise, g.cast(g.add(start, i), T.INT32)], axis=0), inside)
    draw = g.mul(g.sub(draw, g.div(total(g, draw), g.op("Max", [nsize, g.scalar(1.0)]))), inside)
    nr, ni = real_dft(g, draw, size)
    ar, ai = g.sub(g.mul(ar, nr), g.mul(ai, ni)), g.add(g.mul(ar, ni), g.mul(ai, nr))

    # Both responses from one inverse transform: W = P + i A over all `size` bins (each the real
    # inverse's Hermitian spectrum, no imaginary part at bins 0 and half) has the periodic response
    # as its real part and the aperiodic one as its imaginary part.
    inner = np.ones(half + 1)
    inner[0] = inner[half] = 0
    inner = g.const(inner[None, None, :], np.float32)
    pi, ai = g.mul(pi, inner), g.mul(ai, inner)
    upper = lambda x: g.slice(x, half - 1, 0, 2, step=-1)
    w_re = g.op("Concat", [g.sub(pr, ai), upper(g.add(pr, ai))], axis=2)
    w_im = g.op("Concat", [g.add(pi, ar), upper(g.sub(ar, pi))], axis=2)
    y = g.dft(g.op("Concat", [g.op("Unsqueeze", [w_re, g.ints(3)]), g.op("Unsqueeze", [w_im, g.ints(3)])], axis=3), size, inverse=True)

    # The library's frame is the inverse's halves swapped (fftshift); here sample t stays where it is and
    # lands half a frame later (t < half) or earlier. Periodic: the first half only, its DC removed.
    first = g.slice(g.take(y, 0, 3), 0, half, 2)
    scale = g.mul(active, g.op("Sqrt", [nsize]))
    remover = np.roll(np.asarray(w["dcRemover"]), -half)[None, None, :]
    periodic = g.sub(g.op("Pad", [g.mul(first, scale), g.ints(0, 0, 0, 0, 0, half)]), g.mul(g.mul(total(g, first), scale), g.const(remover, np.float32)))
    frame = g.add(g.take(y, 1, 3), periodic)

    # Overlap-add: the library's sample j of a pulse lands on index - half + 1 + j; one row per class.
    classes = w["classes"]
    length = n + 2 * size
    land = np.where(np.arange(size) < half, np.arange(size) + half, np.arange(size) - half) + 1.0
    at = g.cast(g.add(index, g.const(land[None, None, :], np.float32)), T.INT32)
    by_class = lambda t: g.op("Reshape", [t, g.ints(classes, count // classes * size)])
    zeros = g.op("Expand", [g.scalar(0.0), g.ints(classes, length)])
    spread = g.op("ScatterElements", [zeros, by_class(at), by_class(frame)], axis=1)
    return g.slice(g.op("ReduceSum", [spread, g.ints(0)], keepdims=0), half, half + n, 0)


def analysis_inputs(g: Graph, n: int, sr: int, w: dict):
    """The analysis graph's inputs x [1, n], length [], f0 [F] -> the extended signal and f0 [1, F, 1]."""
    last = g.sub(g.cast("length", T.FLOAT), g.scalar(1.0))
    xe = extended(g, g.op("Reshape", ["x", g.ints(n)]), last, n, reach_of(sr, w))
    return xe, g.op("Reshape", ["f0", g.ints(1, w["frames"], 1)])


def build(sr: int, out: str) -> None:
    with open(os.path.join(out, "tables_%d.json" % sr), encoding="ascii") as file:
        tables = json.load(file)
    n, w = tables["maxSamples"], tables["world"]
    frames, bins = w["frames"], w["fftSize"] // 2 + 1
    info = lambda name, kind, shape: h.make_tensor_value_info(name, kind, shape)

    g = Graph()
    xe, f0 = analysis_inputs(g, n, sr, w)
    sp = cheaptrick(g, xe, f0, sr, w)
    ap = d4c(g, xe, f0, sr, w)
    g.save(os.path.join(out, "world_analysis_%d.onnx" % sr),
           [info("x", T.FLOAT, [1, n]), info("length", T.INT64, []), info("f0", T.FLOAT, [frames])],
           [(g.op("Squeeze", [sp, g.ints(0)]), "sp", [frames, bins]), (g.op("Squeeze", [ap, g.ints(0)]), "ap", [frames, w["bands"] + 1])])

    for count, name in ((w["pulses"], "world_synth_%d.onnx" % sr), (w["pulsesSmall"], "world_synth_small_%d.onnx" % sr)):
        g = Graph()
        y = synthesis(g, "sp", "ap", "noise", "pulses", n, count, sr, w)
        g.save(os.path.join(out, name),
               [info("sp", T.FLOAT, [frames, bins]), info("ap", T.FLOAT, [frames, w["bands"] + 1]), info("noise", T.FLOAT, [n + w["fftSize"]]), info("pulses", T.FLOAT, [count, 8])],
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
