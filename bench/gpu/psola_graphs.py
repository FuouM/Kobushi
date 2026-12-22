"""psola_graphs.py - PSOLA's overlap-add (src/psola.ts psolaRender) as an ONNX graph for the GPU.

    node --experimental-strip-types --no-warnings bench/gpu/tables.ts   # first: the library's tables
    <python> bench/gpu/psola_graphs.py [--out .scratch/models/gpu-dsp] [--rates 44100,48000]

psola_<sr>.onnx renders the grains bench/gpu/psola.ts lays out on the CPU
(psolaGrains: the pitch marks and their alignment are a chain from mark to
mark). Each grain goes to the class whose last grain ended earliest, and
the grains of a class do not overlap, so each output sample takes at most
one grain per class: the last one started at or before it (the running
count of the class's grain starts). Per class C, grain slot G:

  x [n], length []          the signal (zeros after it) and its samples
  vstart, vend [Cv, Gv]     int32, a voiced grain's first and last output
                            sample (slots without a grain: n and -1)
  vdst [Cv, Gv]             int32, floor(dst); vfrac the rest
  vshift [Cv, Gv]           int32, floor(src - dst): output d reads around
                            d + vshift
  vphase [Cv, Gv]           int32, the interpolator's row, round(256 *
                            (src - dst - vshift))
  vleft, vright, vgain      the window's reach either side, and the gain
  ustart, uend, upos, uleft, uright [Cu, Gu]   the unvoiced grains (in
                            place, whole samples)
Output: y [n].

Hann grains, formants kept (the bench's psola and lpc); bench/gpu/psola.ts
refuses other options.
"""

import argparse
import json
import math
import os

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h

from graphs import Graph


def owners(g: Graph, start: str, classes: int, grains: int, n: int) -> str:
    """The number (from 1) of the last grain of each class that starts at or before each sample, 0 before the first -> [C, n].

    A class's grains start in order at distinct samples (they do not overlap), so that is the count of its starts at
    or before the sample (slots without a grain start at n, past the end): a running sum (a doubling running maximum
    over every sample takes twice as long)."""
    ones = g.op("Expand", [g.scalar(1.0), g.ints(classes, grains)])
    marks = g.op("ScatterElements", [g.op("Expand", [g.scalar(0.0), g.ints(classes, n + 1)]), start, ones], axis=1)
    return g.running_sum(g.slice(marks, 0, n, 1), n, 2, BLOCK)


#: Samples per block of the owners' running sum.
BLOCK = 256


def grain_of(g: Graph, owner: str):
    """A reader of a [C, G] parameter at each sample's grain, and whether the sample has one."""
    index = g.cast(g.op("Max", [g.sub(owner, g.scalar(1.0)), g.scalar(0.0)]), T.INT32)
    return (lambda p: g.op("GatherElements", [p, index], axis=1)), g.op("Greater", [owner, g.scalar(0.5)])


def hann(g: Graph, j: str, left: str, right: str) -> str:
    """taper('hann', pi j / (j < 0 ? left : right))."""
    reach = g.op("Where", [g.op("Less", [j, g.scalar(0.0)]), left, right])
    return g.add(g.scalar(0.5), g.mul(g.scalar(0.5), g.op("Cos", [g.div(g.mul(j, g.scalar(math.pi)), reach)])))


def render(g: Graph, p: dict, n: int) -> str:
    taps, phases = p["taps"], p["phases"]
    cv, gv, cu, gu = p["voicedClasses"], p["voicedGrains"], p["unvoicedClasses"], p["unvoicedGrains"]
    d = g.const(np.arange(n)[None, :], np.int32)
    df = g.const(np.arange(n)[None, :], np.float32)
    inside = g.op("Less", [df, "length"])
    # Voiced grains.
    read, has = grain_of(g, owners(g, g.op("Min", ["vstart", g.scalar(n, np.int32)]), cv, gv, n))
    j = g.sub(g.cast(g.sub(d, read("vdst")), T.FLOAT), read("vfrac"))
    at = g.add(d, read("vshift"))
    valid = g.op("And", [g.op("And", [has, inside]), g.op("LessOrEqual", [d, read("vend")])])
    valid = g.op("And", [valid, g.op("And", [g.op("GreaterOrEqual", [at, g.scalar(0, np.int32)]), g.op("Less", [g.cast(at, T.FLOAT), "length"])])])
    # x[at - taps/2 + 1 + q] times row `phase` of the interpolator, zeros outside the signal: every start's taps
    # through every row at once (a [n + 1, rows] table, one MatMul), then each sample's entry.
    front = taps // 2 - 1
    rows = phases + 1
    padded = g.op("Pad", [g.op("Reshape", ["x", g.ints(n)]), g.ints(front, taps)])
    windows = g.op("Gather", [padded, g.add(g.const(np.arange(n + 1)[:, None], np.int32), g.const(np.arange(taps)[None, :], np.int32))], axis=0)
    table = np.asarray(p["interpolator"], dtype=np.float64).reshape(rows, taps)
    poly = g.op("Reshape", [g.op("MatMul", [windows, g.const(table.T, np.float32)]), g.ints((n + 1) * rows)])
    start = g.op("Min", [g.op("Max", [at, g.scalar(0, np.int32)]), g.scalar(n, np.int32)])
    value = g.op("Gather", [poly, g.add(g.mul(start, g.scalar(rows, np.int32)), read("vphase"))], axis=0)
    w = g.op("Where", [valid, g.mul(read("vgain"), hann(g, j, read("vleft"), read("vright"))), g.scalar(0.0)])
    y = g.op("ReduceSum", [g.mul(w, value), g.ints(0)], keepdims=0)
    cover = g.op("ReduceSum", [w, g.ints(0)], keepdims=0)
    # Unvoiced grains, in place, where the voiced ones leave room.
    read, has = grain_of(g, owners(g, g.op("Min", ["ustart", g.scalar(n, np.int32)]), cu, gu, n))
    ju = g.cast(g.sub(d, read("upos")), T.FLOAT)
    valid = g.op("And", [g.op("And", [has, inside]), g.op("LessOrEqual", [d, read("uend")])])
    wu = g.op("ReduceSum", [g.op("Where", [valid, hann(g, ju, read("uleft"), read("uright")), g.scalar(0.0)]), g.ints(0)], keepdims=0)
    room = g.op("Max", [g.sub(g.scalar(1.0), cover), g.scalar(0.0)])
    return g.add(y, g.mul(g.mul(wu, room), g.op("Reshape", ["x", g.ints(n)])))


def build(sr: int, out: str) -> None:
    with open(os.path.join(out, "tables_%d.json" % sr), encoding="ascii") as file:
        tables = json.load(file)
    n = tables["maxSamples"]
    p = tables["psola"]
    cv, gv, cu, gu = p["voicedClasses"], p["voicedGrains"], p["unvoicedClasses"], p["unvoicedGrains"]
    info = lambda name, kind, shape: h.make_tensor_value_info(name, kind, shape)
    inputs = [info("x", T.FLOAT, [n]), info("length", T.FLOAT, [])]
    inputs += [info(name, T.INT32, [cv, gv]) for name in ("vstart", "vend", "vdst", "vshift", "vphase")]
    inputs += [info(name, T.FLOAT, [cv, gv]) for name in ("vfrac", "vleft", "vright", "vgain")]
    inputs += [info(name, T.INT32, [cu, gu]) for name in ("ustart", "uend", "upos")]
    inputs += [info(name, T.FLOAT, [cu, gu]) for name in ("uleft", "uright")]
    g = Graph()
    y = render(g, p, n)
    g.save(os.path.join(out, "psola_%d.onnx" % sr), inputs, [(y, "y", [n])])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(".scratch", "models", "gpu-dsp"))
    parser.add_argument("--rates", default="44100,48000")
    args = parser.parse_args()
    for sr in (int(r) for r in args.rates.split(",")):
        build(sr, args.out)


if __name__ == "__main__":
    main()
