"""lpc_graphs.py - LPC's inverse filter (src/lpc.ts lpcShift at its defaults, step 4) as an ONNX graph for the GPU.

    node --experimental-strip-types --no-warnings bench/gpu/tables.ts   # first: the library's tables
    <python> bench/gpu/lpc_graphs.py [--out .scratch/models/gpu-dsp] [--rates 44100,48000]

lpc_<sr>.onnx: e[n] = xp[n] + sum_j a_b[j] xp[n - j] over the blocks b = n //
subBlock, one batched MatMul. bench/gpu/lpc.ts runs the rest: the frames'
all-pole models and the blocks' coefficients in float64 on the CPU (in
float32 they move the coefficients of sharp-formant frames enough to change
the output by -25 dB: Levinson-Durbin of order 48 to 52 with a -60 dB
noise floor), the pitch marks (a chain from mark to mark) and the synthesis
filter 1/A(z) (a recursion from sample to sample) on the CPU, the residual's
PSOLA overlap-add on the GPU.

Inputs: xp [n] the pre-emphasised signal (zeros after it), a [B, p] the
blocks' coefficients a[1..p]. Output: e [B * subBlock], the residual (past
the signal's end for the last block).
"""

import argparse
import json
import os

import numpy as np
from onnx import TensorProto as T
from onnx import helper as h

from graphs import Graph


def inverse_filter(g: Graph, p: dict, n: int) -> str:
    order, blocks, sub = p["order"], p["blocks"], p["subBlock"]
    xp = g.op("Reshape", ["xp", g.ints(n)])
    # Block b reads its strip xp[b sub - p ... b sub + sub), zeros before the signal.
    ahead = blocks * sub + order - n
    strip_index = (np.arange(blocks) * sub)[:, None] + np.arange(sub + order)[None, :]
    strips = g.op("Gather", [g.op("Pad", [xp, g.ints(order, ahead)]), g.const(strip_index, np.int32)], axis=0)
    taps = order + np.arange(sub)[:, None] - np.arange(1, order + 1)[None, :]
    past = g.op("Gather", [strips, g.const(taps, np.int32)], axis=1)
    prediction = g.op("Reshape", [g.op("MatMul", [past, g.op("Unsqueeze", ["a", g.ints(2)])]), g.ints(blocks * sub)])
    # Over whole blocks: DirectML refused a one-dimensional slice of it back to n ("The parameter is incorrect").
    return g.add(g.op("Pad", [xp, g.ints(0, blocks * sub - n)]), prediction)


def build(sr: int, out: str) -> None:
    with open(os.path.join(out, "tables_%d.json" % sr), encoding="ascii") as file:
        tables = json.load(file)
    n = tables["maxSamples"]
    p = tables["lpc"]
    info = lambda name, kind, shape: h.make_tensor_value_info(name, kind, shape)
    g = Graph()
    e = inverse_filter(g, p, n)
    g.save(os.path.join(out, "lpc_%d.onnx" % sr), [info("xp", T.FLOAT, [n]), info("a", T.FLOAT, [p["blocks"], p["order"]])],
           [(e, "e", [p["blocks"] * p["subBlock"]])])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(".scratch", "models", "gpu-dsp"))
    parser.add_argument("--rates", default="44100,48000")
    args = parser.parse_args()
    for sr in (int(r) for r in args.rates.split(",")):
        build(sr, args.out)


if __name__ == "__main__":
    main()
