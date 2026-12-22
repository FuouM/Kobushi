"""wsola_graphs.py - WSOLA's pitch shift (src/wsola.ts wsolaShift at its defaults) as ONNX graphs for the GPU.

    node --experimental-strip-types --no-warnings bench/gpu/tables.ts   # first: the library's tables
    <python> bench/gpu/wsola_graphs.py [--out .scratch/models/gpu-dsp] [--rates 44100,48000]

Each frame's segment is searched around its nominal position for the best
match with the natural continuation of the previous frame's segment, so the
positions form a chain. bench/gpu/wsola.ts walks it on the CPU; the graphs do
the work around it:

  wsola_coarse_<sr>.onnx   the coarse search (every 4th lag, every 2nd
                 sample) for every previous position a frame can follow:
                 F frames per run, D = 2 delta + 1 previous positions each.
                 Inputs: x [P] the padded signal (wsolaPadded), tmpl [F]
                 int32 the first template's start (the previous frame's
                 lowest position + Hs; template i starts i later), lo [F]
                 int32 the first candidate, count [F] int32 the candidates
                 (lo, lo + 4, ...). Output: best [F, D] int32, the winning
                 candidate's index for each previous position (the first of
                 equal scores, as the library's search).
  wsola_r<maxRatio>_<sr>.onnx   the overlap-add of the chosen segments and
                 resampleByStep (pv_graphs.py's resampler). Inputs: x [P],
                 pos [K] int32 each frame's position (frames past the
                 stretch's last: 0), length [] the stretch's samples, and the
                 resampler's base [n], frac [n], fc []. Output: y [n].

The library's search scores in float32 sums of its own order and slides the
candidate energy in doubles; a winner decided below float32's resolution can
differ, and the chain continues from the other segment.
"""

import argparse
import json
import os

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h

from graphs import Graph
from pv_graphs import BIG, resample


def coarse(g: Graph, p: dict) -> str:
    frames, domain, cands, length, padded = p["chunk"], p["domain"], p["candidates"], p["coarseLength"], p["padded"]
    last = g.scalar(padded - 1, np.int32)
    col = lambda t: g.op("Reshape", [t, g.ints(frames, 1, 1)])

    def strip(start: str, offsets: np.ndarray) -> str:
        """x[start[f] + offsets] [F, ...]: frame f's stretch of x (clamped at its end) read at the offsets."""
        reach = int(offsets.max()) + 1
        index = g.op("Min", [g.add(g.op("Reshape", [start, g.ints(frames, 1)]), g.const(np.arange(reach)[None, :], np.int32)), last])
        return g.op("Gather", [g.op("Gather", ["x", index], axis=0), g.const(offsets, np.int32)], axis=1)

    # Template i of frame f: x[tmpl[f] + i + 2 n]; candidate j: x[lo[f] + 4 j + 2 n]. Rows past a frame's domain read
    # clamped indices (their winners are never looked up).
    templates = strip("tmpl", np.arange(domain)[:, None] + 2 * np.arange(length)[None, :])
    candidates = strip("lo", 4 * np.arange(cands)[:, None] + 2 * np.arange(length)[None, :])
    energy = g.op("ReduceSumSquare", [candidates], axes=[2], keepdims=0)
    dots = g.op("MatMul", [templates, g.op("Transpose", [candidates], perm=[0, 2, 1])])
    # c / sqrt(e), 0 where e <= 1e-20; candidates past count never win.
    live = g.op("Greater", [energy, g.scalar(1e-20)])
    norm = g.op("Where", [live, g.op("Sqrt", [energy]), g.scalar(1.0)])
    scale = g.op("Unsqueeze", [g.op("Where", [live, g.op("Reciprocal", [norm]), g.scalar(0.0)]), g.ints(1)])
    score = g.mul(dots, scale)
    exists = g.op("Less", [g.const(np.arange(cands)[None, None, :], np.int32), col("count")])
    score = g.op("Where", [exists, score, g.scalar(-BIG)])
    # ArgMax takes the first of equal values.
    return g.cast(g.op("ArgMax", [score], axis=2, keepdims=0), T.INT32)


def synthesis(g: Graph, p: dict) -> str:
    size, hop, frames, out_len, padded = p["frameSize"], p["hop"], p["frames"], p["stretched"], p["padded"]
    if size != 2 * hop:
        raise ValueError("the overlap-add takes a hop of half the frame: %d, %d" % (size, hop))
    win = np.asarray(p["window"], dtype=np.float64)
    index = g.op("Min", [g.add(g.op("Reshape", ["pos", g.ints(frames, 1)]), g.const(np.arange(size)[None, :], np.int32)), g.scalar(padded - 1, np.int32)])
    seg = g.mul(g.op("Gather", ["x", index], axis=0), g.const(win[None, :], np.float32))
    # Frame k's first half lands on hop block k, its second on block k + 1.
    first = g.op("Pad", [g.slice(seg, 0, hop, 1), g.ints(0, 0, 1, 0)])
    second = g.op("Pad", [g.slice(seg, hop, size, 1), g.ints(1, 0, 0, 0)])
    total = g.op("Reshape", [g.add(first, second), g.ints((frames + 1) * hop)])
    y = g.slice(total, size // 2, size // 2 + out_len, 0)
    return g.op("Where", [g.op("Less", [g.const(np.arange(out_len), np.float32), "length"]), y, g.scalar(0.0)])


def build(sr: int, out: str) -> None:
    with open(os.path.join(out, "tables_%d.json" % sr), encoding="ascii") as file:
        tables = json.load(file)
    n = tables["maxSamples"]
    w = tables["wsola"]
    info = lambda name, kind, shape: h.make_tensor_value_info(name, kind, shape)
    frames = w["chunk"]
    g = Graph()
    best = coarse(g, w)
    g.save(os.path.join(out, "wsola_coarse_%d.onnx" % sr),
           [info("x", T.FLOAT, [w["padded"]]), info("tmpl", T.INT32, [frames]), info("lo", T.INT32, [frames]), info("count", T.INT32, [frames])],
           [(best, "best", [frames, w["domain"]], T.INT32)])
    for size in w["sizes"]:
        p = dict(tables["pv"], **w)
        p.update(size)
        g = Graph()
        y = resample(g, synthesis(g, p), p)
        g.save(os.path.join(out, "wsola_r%d_%d.onnx" % (p["maxRatio"], sr)),
               [info("x", T.FLOAT, [w["padded"]]), info("pos", T.INT32, [p["frames"]]), info("length", T.FLOAT, []),
                info("base", T.INT32, [n]), info("frac", T.FLOAT, [n]), info("fc", T.FLOAT, [])],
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
