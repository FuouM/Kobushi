"""pv_graphs.py - the phase-vocoder pitch shift (src/phaseVocoder.ts) as ONNX graphs for the GPU.

    node --experimental-strip-types --no-warnings bench/gpu/tables.ts   # first: the library's tables
    <python> bench/gpu/pv_graphs.py [--out .scratch/models/gpu-dsp] [--rates 44100,48000]

Writes, per sample rate, the graphs bench/gpu/pv.ts runs on DirectML. Shapes
are fixed, as in graphs.py, and each graph is sized for the largest ratio of
its size in the tables (pv.sizes): n samples (the bench's longest clip), K
frames of N samples and B = N/2 + 1 bins, S stretched samples, T resampler
taps. A shift runs on the smallest size that holds its ratio: the cost goes
with K, and a ratio up to 1 needs half the frames of one up to 2. A size is
named by its largest shift: s0, s7 and s12 semitones.

  pv_<size>_<sr>.onnx   pvShift(x, sr, ratio) with preserveFormants:
                 the stretch (pvStretchMapped with identity phase locking,
                 the harmonic envelope in voiced frames and the cepstral one
                 elsewhere) and resampleByStep. Without preserveFormants it
                 is the same graph fed an envelope correction of exactly 1
                 (lo = hi = b, t = 0, gain = 1): a graph of its own would be
                 a quarter faster and hold as much GPU memory again.

Inputs. The ratio enters only through what bench/gpu/pv.ts derives from it
in doubles, so the graph holds no ratio:
  x [1, n]      the signal, zeros after its end
  pos [K]       int32, frame k's first sample in the signal padded by N/2 in
                front (posAt(k)); frames past the stretch's last: 0
  ha [K]        the analysis hop max(1, pos[k] - pos[k - 1]) (ha[0]: any)
  length []     the stretch's sample count Lo
  base [n]      int32, floor(m * ratio): the stretched sample output m reads
  frac [n]      m * ratio - base
  fc []         the resampler's cutoff, min(1, 1 / ratio) * rolloff
and for the envelope correction:
  voiced [K]    1 where the frame has an f0
  left, right [K]  int32, where the search for the next harmonic starts in
                the tables of running maxima (see harmonic_envelope)
  last [K]      the last bin b the search continues from (b + f0 bins <
                N/2 - 1)
  lo, hi [B]    int32, the envelope bins either side of b * ratio
  t [B]         the weight of `hi`
  gain [B]      sqrt(ratio), 0 where b * ratio >= N/2
Output: y [n].

How the sequential parts of the TypeScript become parallel:
  - Phase propagation. With R_k[b] = phS_k[b] - phA_k[b] (the rotation frame
    k applies to bin b), the library's loop is R_k[b] = D_k[p] + R_(k-1)[p]
    for p the peak that owns b (b itself in a frame without peaks), D_k[p]
    the peak's phase advance less its change of analysis phase. A frame is
    then the pair (map b -> p, D_k[p]), pairs compose associatively, and the
    running composition over frames takes log2(K) rounds of GatherElements.
    Rotations are kept as unit complex numbers, so nothing has to be wrapped
    and float32 holds them however long the signal.
  - Regions of influence. The first minimum between two peaks comes from two
    running minima, one from the peak below and one up to the peak above
    (log2(B) doubling rounds each): b belongs to the lower peak when every
    bin before it is above the smallest one from it on.
  - Harmonic peaks. The search for the next harmonic depends only on the bin
    of the last one, so it is a map G over bins (a windowed first argmax),
    and the harmonics are the orbit of bin 0 under G: log2(B) rounds of
    doubling G while scattering the marks.

Differences from the TypeScript: float32 arithmetic (the library's is
float64; a peak or harmonic decided by less than float32 resolves can fall
on the neighbouring bin), atan2 from Atan, and princArg's result at exactly
+/- pi.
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
PEAK_NEIGHBOURS = 2
PEAK_THRESHOLD = 1e-5
LOG_FLOOR = 1e-9


def cmul(g: Graph, a, b):
    """The product of two complex tensors, each a (re, im) pair."""
    return g.sub(g.mul(a[0], b[0]), g.mul(a[1], b[1])), g.add(g.mul(a[0], b[1]), g.mul(a[1], b[0]))


def shift(g: Graph, x: str, d: int, size: int, fill, axis: int = 2, dtype=np.float32) -> str:
    """x [1, K, B] moved d places up its axis of `size` (down for d < 0), `fill` entering."""
    pads = [0] * 6
    if d > 0:
        kept = g.slice(x, 0, size - d, axis)
        pads[axis] = d
    else:
        kept = g.slice(x, -d, size, axis)
        pads[3 + axis] = -d
    return g.op("Pad", [kept, g.ints(*pads), g.scalar(fill, dtype)])


def at(g: Graph, x: str, index: str) -> str:
    """x[..., index[...]] along the bins."""
    return g.op("GatherElements", [x, index], axis=2)


def neighbours(g: Graph, mask: str, frames: int, bins: int, exists: bool = True):
    """mask [1, K, B] of 0/1 -> the marked bin at or below each bin, the one at or above, and (with `exists`) whether each exists.

    The c-th marked bin of a frame is written to slot c of a table (the unmarked ones to a spare slot), and a
    bin reads the slots of its running count.
    """
    count = g.running_sum(mask, bins, 3, RUN_BLOCK)
    marked = g.op("Greater", [mask, g.scalar(0.5)])
    slot = g.cast(g.op("Where", [marked, count, g.scalar(float(bins + 1))]), T.INT32)
    index = g.op("Expand", [g.const(np.arange(bins)[None, None, :], np.float32), g.ints(1, frames, bins)])
    table = g.op("ScatterElements", [g.op("Expand", [g.scalar(0.0), g.ints(1, frames, bins + 2)]), slot, index], axis=2)
    above = g.sub(g.add(count, g.scalar(1.0)), mask)
    found = at(g, table, g.cast(count, T.INT32)), at(g, table, g.cast(above, T.INT32))
    if not exists:
        return found
    total = g.slice(count, bins - 1, bins, 2)
    return found + (g.op("Greater", [count, g.scalar(0.5)]), g.op("LessOrEqual", [above, total]))


def owners(g: Graph, mag: str, frames: int, bins: int) -> str:
    """The peak whose region of influence each bin is in (the bin itself in a frame without peaks) -> int32 [1, K, B]."""
    nb = PEAK_NEIGHBOURS
    mid = g.slice(mag, nb, bins - nb, 2)
    floor = g.mul(g.op("ReduceMax", [mag], axes=[2], keepdims=1), g.scalar(PEAK_THRESHOLD))
    is_peak = g.op("Greater", [mid, floor])
    for d in range(1, nb + 1):
        is_peak = g.op("And", [is_peak, g.op("Greater", [mid, g.slice(mag, nb - d, bins - nb - d, 2)])])
        is_peak = g.op("And", [is_peak, g.op("GreaterOrEqual", [mid, g.slice(mag, nb + d, bins - nb + d, 2)])])
    peak = g.op("Pad", [g.cast(is_peak, T.FLOAT), g.ints(0, 0, nb, 0, 0, nb)])
    below, above, has_below, has_above = neighbours(g, peak, frames, bins)
    b = np.arange(bins)[None, None, :]
    below = g.op("Where", [has_below, below, g.scalar(-1.0)])
    above = g.op("Where", [has_above, above, g.scalar(float(bins))])
    big = g.scalar(BIG)
    start = g.op("Where", [g.op("Greater", [peak, g.scalar(0.5)]), big, mag])
    # before[b]: the smallest magnitude from the peak below (excluded) to b; onward[b]: from b to the peak above (excluded).
    before, onward = start, start
    d = 1
    while d < bins:
        same = g.op("Greater", [g.const(b - d, np.float32), below])
        before = g.op("Min", [before, g.op("Where", [same, shift(g, before, d, bins, BIG), big])])
        same = g.op("Less", [g.const(b + d, np.float32), above])
        onward = g.op("Min", [onward, g.op("Where", [same, shift(g, onward, -d, bins, BIG), big])])
        d *= 2
    before = g.op("Where", [g.op("Greater", [g.const(b - 1, np.float32), below]), shift(g, before, 1, bins, BIG), big])
    # The region ends at the first minimum: b is at or before it when all the bins before b are above the least from b on.
    between = g.op("Where", [g.op("Greater", [before, onward]), below, above])
    alone = g.op("Where", [has_below, below, g.const(b, np.float32)])
    return g.cast(g.op("Where", [has_above, g.op("Where", [has_below, between, above]), alone]), T.INT32)


def angle(g: Graph, c: str, s: str) -> str:
    """atan2(s, c) of a unit complex number."""
    wide = g.op("GreaterOrEqual", [g.op("Abs", [c]), g.op("Abs", [s])])
    a = g.op("Atan", [g.div(g.op("Where", [wide, s, c]), g.op("Where", [wide, c, s]))])
    turn = g.op("Where", [g.op("Less", [c, g.scalar(0.0)]),
                          g.op("Where", [g.op("Less", [s, g.scalar(0.0)]), g.scalar(-math.pi), g.scalar(math.pi)]), g.scalar(0.0)])
    quarter = g.op("Where", [g.op("Less", [s, g.scalar(0.0)]), g.scalar(-math.pi / 2), g.scalar(math.pi / 2)])
    return g.op("Where", [wide, g.add(a, turn), g.sub(quarter, a)])


def rotations(g: Graph, u, owner: str, ha: str, size: int, hop: int, frames: int, bins: int):
    """e^(i R_k[b]) for the analysis phases u = e^(i phA) [1, K, B] and each frame's owner map."""
    b = np.arange(bins)[None, None, :]
    prev = (shift(g, u[0], 1, frames, 0.0, axis=1), shift(g, u[1], 1, frames, 0.0, axis=1))
    # omega * Ha = 2 pi (b * Ha mod N) / N, the product exact in float32.
    turns = g.mul(g.const(b, np.float32), ha)
    turns = g.sub(turns, g.mul(g.op("Floor", [g.mul(turns, g.scalar(1.0 / size))]), g.scalar(float(size))))
    theta = g.mul(turns, g.scalar(2 * math.pi / size))
    step = cmul(g, u, (prev[0], g.op("Neg", [prev[1]])))
    step = cmul(g, step, (g.op("Cos", [theta]), g.op("Neg", [g.op("Sin", [theta])])))
    # (omega + dphi / Ha) * Hs: omega * Hs is b quarter turns for a hop of N / 4.
    phi = g.mul(angle(g, step[0], step[1]), g.div(g.scalar(float(hop)), ha))
    whole = 2 * math.pi * ((b * hop) % size) / size
    advance = cmul(g, (g.op("Cos", [phi]), g.op("Sin", [phi])), (g.const(np.cos(whole), np.float32), g.const(np.sin(whole), np.float32)))
    # D = advance + phA_(k-1) - phA_k.
    d = cmul(g, advance, cmul(g, prev, (u[0], g.op("Neg", [u[1]]))))
    # Frame 0 keeps its analysis phases.
    first = np.arange(frames)[None, :, None] == 0
    v = (g.op("Where", [g.const(first, np.bool_), g.scalar(1.0), at(g, d[0], owner)]),
         g.mul(at(g, d[1], owner), g.const(~first, np.float32)))
    # Running composition over frames: (v, m) of frame k with that of frame k - span.
    m = owner
    span = 1
    while span < frames:
        earlier = (shift(g, v[0], span, frames, 1.0, axis=1), shift(g, v[1], span, frames, 0.0, axis=1))
        v = cmul(g, v, (at(g, earlier[0], m), at(g, earlier[1], m)))
        if span * 2 < frames:
            reached = g.const(np.arange(frames)[None, :, None] >= span, np.bool_)
            m = g.op("Where", [reached, at(g, shift(g, m, span, frames, 0, axis=1, dtype=np.int32), m), m])
        span *= 2
    return v


def mirrored(g: Graph, x: str, half: int) -> str:
    """Bins 0..half of an even spectrum -> all 2 * half of them."""
    return g.op("Concat", [x, g.slice(x, half - 1, 0, 2, step=-1)], axis=2)


def cepstral_envelope(g: Graph, log_mag: str, size: int, order: int) -> str:
    """cepstralEnvelope without iterations: the log spectrum with quefrencies above `order` removed."""
    half = size // 2
    n = np.arange(size)
    keep = (n <= order) | (n >= size - order)
    cep = g.mul(g.take(g.rdft(mirrored(g, log_mag, half), size), 0, 3), g.const(keep[None, None, :] / size, np.float32))
    return g.slice(g.take(g.rdft(cep, size), 0, 3), 0, half + 1, 2)


def harmonic_envelope(g: Graph, log_mag: str, left: str, right: str, last: str, frames: int, bins: int, reach: int, levels: int) -> str:
    """harmonicEnvelope: the harmonic peaks' log magnitudes joined by straight lines.

    The search after a harmonic at bin b takes the first largest bin of [b + a, b + c] (a, c: f0 in bins -/+
    the search width, rounded). Table j holds, per bin, the first largest of the 2^j bins from it on; the
    window is two of those, from b + a and up to b + c, and `left` / `right` are their offsets in the
    concatenated tables. Bin 0 and the bins past N/2 never win.
    """
    width = bins + reach
    low = g.scalar(-BIG)
    value = g.op("Pad", [g.slice(log_mag, 1, bins, 2), g.ints(0, 0, 1, 0, 0, reach), low])
    where = g.op("Expand", [g.const(np.arange(width)[None, None, :], np.float32), g.ints(1, frames, width)])
    values, wheres = [value], [where]
    for j in range(levels - 1):
        other, other_at = shift(g, value, -(1 << j), width, -BIG), shift(g, where, -(1 << j), width, 0.0)
        first = g.op("GreaterOrEqual", [value, other])
        value, where = g.op("Where", [first, value, other]), g.op("Where", [first, where, other_at])
        values.append(value)
        wheres.append(where)
    values, wheres = g.op("Concat", values, axis=2), g.op("Concat", wheres, axis=2)
    b = g.const(np.arange(bins)[None, None, :], np.int32)
    col = lambda t: g.op("Reshape", [t, g.ints(1, frames, 1)])
    il, ir = g.add(b, col(left)), g.add(b, col(right))
    first = g.op("GreaterOrEqual", [at(g, values, il), at(g, values, ir)])
    nxt = g.op("Where", [first, at(g, wheres, il), at(g, wheres, ir)])
    # Past `last` the search has ended: bin B, which maps to itself.
    nxt = g.op("Where", [g.op("LessOrEqual", [g.const(np.arange(bins)[None, None, :], np.float32), col(last)]), nxt, g.scalar(float(bins))])
    jump = g.cast(g.op("Pad", [nxt, g.ints(0, 0, 0, 0, 0, 1), g.scalar(float(bins))]), T.INT32)
    # The orbit of bin 0: each round marks where the marked bins' jumps land, then doubles the jumps.
    marks = g.op("Expand", [g.const(np.arange(bins + 1)[None, None, :] == 0, np.float32), g.ints(1, frames, bins + 1)])
    zeros = g.op("Expand", [g.scalar(0.0), g.ints(1, frames, bins + 1)])
    span = 1
    while True:
        target = g.op("Where", [g.op("Greater", [marks, g.scalar(0.5)]), jump, g.scalar(bins, np.int32)])
        marks = g.op("Max", [marks, g.op("ScatterElements", [zeros, target, marks], axis=2)])
        span *= 2
        if span >= bins:
            break
        jump = at(g, jump, jump)
    harmonic = g.op("Pad", [g.slice(marks, 1, bins, 2), g.ints(0, 0, 1, 0, 0, 0)])
    below, above, has_below, has_above = neighbours(g, harmonic, frames, bins)
    lo, hi = at(g, log_mag, g.cast(below, T.INT32)), at(g, log_mag, g.cast(above, T.INT32))
    t = g.div(g.sub(g.const(np.arange(bins)[None, None, :], np.float32), below), g.op("Max", [g.sub(above, below), g.scalar(1.0)]))
    line = g.add(lo, g.mul(t, g.sub(hi, lo)))
    return g.op("Where", [has_below, g.op("Where", [has_above, line, lo]), hi])


def analysis(g: Graph, n: int, p: dict):
    """The frames' spectra -> magnitudes [1, K, B] and unit phases (re, im)."""
    size, frames = p["fftSize"], p["frames"]
    half = size // 2
    bins = half + 1
    win = np.asarray(p["window"], dtype=np.float64)
    # Frame k is x[pos[k] - N/2 ...], zeros outside the signal.
    padded = g.op("Pad", [g.op("Reshape", ["x", g.ints(n)]), g.ints(half, 4 * size - half)])
    index = g.add(g.op("Reshape", ["pos", g.ints(frames, 1)]), g.const(np.arange(size)[None, :], np.int32))
    seg = g.op("Unsqueeze", [g.mul(g.op("Gather", [padded, index], axis=0), g.const(win[None, :], np.float32)), g.ints(0)])
    spec = g.slice(g.rdft(seg, size), 0, bins, 2)
    re, im = g.take(spec, 0, 3), g.take(spec, 1, 3)
    mag = g.op("Sqrt", [g.add(g.mul(re, re), g.mul(im, im))])
    # atan2(0, 0) = 0.
    nonzero = g.op("Greater", [mag, g.scalar(0.0)])
    safe = g.op("Where", [nonzero, mag, g.scalar(1.0)])
    return mag, (g.op("Where", [nonzero, g.div(re, safe), g.scalar(1.0)]), g.div(im, safe))


def corrected(g: Graph, mag: str, p: dict) -> str:
    """The synthesis magnitudes: the analysis ones times E(ratio * f) / E(f), clamped, and the loudness gain."""
    size, frames = p["fftSize"], p["frames"]
    bins = size // 2 + 1
    col = lambda t: g.op("Reshape", [t, g.ints(1, frames, 1)])
    log_mag = g.op("Log", [g.add(mag, g.scalar(LOG_FLOOR))])
    env = g.op("Where", [g.op("Greater", [col("voiced"), g.scalar(0.5)]),
                         harmonic_envelope(g, log_mag, "left", "right", "last", frames, bins, p["harmonicReach"], p["harmonicLevels"]),
                         cepstral_envelope(g, log_mag, size, p["cepstralOrder"])])
    # The envelope read between bins.
    lo, hi = g.op("Gather", [env, "lo"], axis=2), g.op("Gather", [env, "hi"], axis=2)
    moved = g.add(lo, g.mul(g.sub(hi, lo), "t"))
    gain = g.op("Exp", [g.op("Min", [g.sub(moved, env), g.scalar(p["maxLogGain"])])])
    return g.mul(g.mul(mag, gain), "gain")


def synthesis(g: Graph, smag: str, s, p: dict) -> str:
    """The Hermitian spectrum's inverse, windowed, overlap-added at k * hop -> the stretched signal [S], zeros from `length` on."""
    size, hop, frames, out_len = p["fftSize"], p["hop"], p["frames"], p["stretched"]
    half = size // 2
    bins = half + 1
    win = np.asarray(p["window"], dtype=np.float64)
    inner = np.ones(bins)
    inner[0] = inner[half] = 0
    out_re, out_im = g.mul(smag, s[0]), g.mul(g.mul(smag, s[1]), g.const(inner[None, None, :], np.float32))
    full_im = g.op("Concat", [out_im, g.op("Neg", [g.slice(out_im, half - 1, 0, 2, step=-1)])], axis=2)
    z = g.op("Concat", [g.op("Unsqueeze", [mirrored(g, out_re, half), g.ints(3)]), g.op("Unsqueeze", [full_im, g.ints(3)])], axis=3)
    wave = g.mul(g.take(g.dft(z, size, inverse=True), 0, 3), g.const(win[None, None, :], np.float32))
    overlap = size // hop
    if overlap * hop != size:
        raise ValueError("the overlap-add takes a hop that divides the frame: %d, %d" % (size, hop))
    parts = g.op("Reshape", [wave, g.ints(frames, overlap, hop)])
    total = None
    for j in range(overlap):
        part = g.op("Pad", [g.op("Reshape", [g.slice(parts, j, j + 1, 1), g.ints(frames, hop)]), g.ints(j, 0, overlap - 1 - j, 0)])
        total = part if total is None else g.add(total, part)
    wsum = np.zeros((frames + overlap - 1) * hop)
    for k in range(frames):
        wsum[k * hop:k * hop + size] += win * win
    # Scaled in rows: with the one-dimensional slice scaled instead, DirectML refused the graph ("The parameter is incorrect").
    total = g.mul(total, g.const((1 / np.maximum(wsum, 0.1)).reshape(frames + overlap - 1, hop), np.float32))
    y = g.slice(g.op("Reshape", [total, g.ints((frames + overlap - 1) * hop)]), half, half + out_len, 0)
    return g.op("Where", [g.op("Less", [g.const(np.arange(out_len), np.float32), "length"]), y, g.scalar(0.0)])


def stretch(g: Graph, n: int, p: dict) -> str:
    """pvStretchMapped -> the stretched signal [S], zeros from `length` on."""
    size, hop, frames = p["fftSize"], p["hop"], p["frames"]
    bins = size // 2 + 1
    mag, u = analysis(g, n, p)
    ha = g.op("Reshape", ["ha", g.ints(1, frames, 1)])
    rot = rotations(g, u, owners(g, mag, frames, bins), ha, size, hop, frames, bins)
    return synthesis(g, corrected(g, mag, p), cmul(g, u, rot), p)


# Fractions of a sample the resampler's weights are made at; between two of them they are linear.
PHASES = 512


def resample(g: Graph, y: str, p: dict) -> str:
    """resampleByStep: output m is the kernel-weighted sum of the `taps` stretched samples from base[m] + tapLo on.

    The weights depend on m only through frac[m]: they are read from the kernel once per phase and tap, and a
    sample takes two neighbouring phases' rows (reading the kernel per sample and tap is most of its time).
    """
    taps, lo, res = p["taps"], p["tapLo"], p["kernelRes"]
    table = np.asarray(p["kernel"], dtype=np.float32)
    # The table ends in zeros, which every tap past the kernel's reach reads.
    end = len(table) - 2
    if table[end] != 0 or table[end + 1] != 0:
        raise ValueError("the kernel table is expected to end in two zeros")
    j = np.arange(lo, lo + taps)
    padded = g.op("Pad", [y, g.ints(-lo, taps + lo)])
    seg = g.op("Gather", [padded, g.add(g.op("Unsqueeze", ["base", g.ints(1)]), g.const(j[None, :] - lo, np.int32))], axis=0)
    v = g.mul(g.const(np.abs(np.arange(PHASES + 1)[:, None] / PHASES - j[None, :]), np.float32), g.mul("fc", g.scalar(float(res))))
    whole = g.op("Min", [g.op("Floor", [v]), g.scalar(float(end))])
    at_whole = g.cast(whole, T.INT32)
    weights = g.add(g.op("Gather", [g.const(table, np.float32), at_whole], axis=0),
                    g.mul(g.sub(v, whole), g.op("Gather", [g.const(table[1:].astype(np.float64) - table[:-1], np.float32), at_whole], axis=0)))
    steps = g.sub(g.slice(weights, 1, PHASES + 1, 0), g.slice(weights, 0, PHASES, 0))
    at = g.mul(g.op("Unsqueeze", ["frac", g.ints(1)]), g.scalar(float(PHASES)))
    row = g.op("Min", [g.op("Floor", [at]), g.scalar(float(PHASES - 1))])
    row_index = g.op("Squeeze", [g.cast(row, T.INT32), g.ints(1)])
    weight = g.add(g.op("Gather", [weights, row_index], axis=0), g.mul(g.sub(at, row), g.op("Gather", [steps, row_index], axis=0)))
    return g.mul(g.op("ReduceSum", [g.mul(seg, weight), g.ints(1)], keepdims=0), "fc")


def build(sr: int, out: str) -> None:
    with open(os.path.join(out, "tables_%d.json" % sr), encoding="ascii") as file:
        tables = json.load(file)
    n = tables["maxSamples"]
    info = lambda name, kind, shape: h.make_tensor_value_info(name, kind, shape)
    for size in tables["pv"]["sizes"]:
        p = dict(tables["pv"], **size)
        frames, bins = p["frames"], p["fftSize"] // 2 + 1
        inputs = [info("x", T.FLOAT, [1, n]), info("pos", T.INT32, [frames]), info("ha", T.FLOAT, [frames]), info("length", T.FLOAT, []),
                  info("base", T.INT32, [n]), info("frac", T.FLOAT, [n]), info("fc", T.FLOAT, []),
                  info("voiced", T.FLOAT, [frames]), info("left", T.INT32, [frames]), info("right", T.INT32, [frames]), info("last", T.FLOAT, [frames]),
                  info("lo", T.INT32, [bins]), info("hi", T.INT32, [bins]), info("t", T.FLOAT, [bins]), info("gain", T.FLOAT, [bins])]
        g = Graph()
        y = resample(g, stretch(g, n, p), p)
        g.save(os.path.join(out, "pv_%s_%d.onnx" % (p["name"], sr)), inputs, [(y, "y", [n])])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(".scratch", "models", "gpu-dsp"))
    parser.add_argument("--rates", default="44100,48000")
    args = parser.parse_args()
    for sr in (int(r) for r in args.rates.split(",")):
        build(sr, args.out)


if __name__ == "__main__":
    main()
