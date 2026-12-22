"""wsola_graphs.py - WSOLA's pitch shift (src/wsola.ts wsolaShift at its defaults) as ONNX graphs for the GPU.

    node --experimental-strip-types --no-warnings bench/gpu/tables.ts   # first: the library's tables
    <python> bench/gpu/wsola_graphs.py [--out .scratch/models/gpu-dsp] [--rates 44100,48000]

Each frame's segment is searched around its nominal position for the best
match with the natural continuation of the previous frame's segment, so the
positions form a chain, which bench/gpu/wsola.ts walks on the CPU with the
library's own search. The graph does the rest:

  wsola_<size>_<sr>.onnx   the overlap-add of the chosen segments and
                 resampleByStep (pv_graphs.py's resampler). Inputs: x [P]
                 the padded signal (wsolaPadded), pos [K] int32 each frame's
                 position (frames past the stretch's last: 0), length [] the
                 stretch's samples, and the resampler's base [n], frac [n],
                 fc []. Output: y [n].
"""

import argparse
import json
import os

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h

from graphs import Graph
from pv_graphs import resample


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
    for size in w["sizes"]:
        p = dict(tables["pv"], **w)
        p.update(size)
        g = Graph()
        y = resample(g, synthesis(g, p), p)
        g.save(os.path.join(out, "wsola_%s_%d.onnx" % (p["name"], sr)),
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
