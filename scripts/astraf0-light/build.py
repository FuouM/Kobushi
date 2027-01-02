"""build.py - AstraF0_Light as WebAssembly, for src/astraf0-light.ts.

    git clone https://github.com/KdaiP/AstraF0_light .scratch/AstraF0_light
    git -C .scratch/AstraF0_light checkout 9da4e74
    pip install ziglang==0.17.1
    python scripts/astraf0-light/build.py [--source .scratch/AstraF0_light]

Only needed to take over a new version of the package: the result is part of
Kobushi. Compiles the package's own C++ and weights (MIT, KdaiP/AstraF0_light),
unchanged, with the few files of this folder: module.cpp has the exported
functions, weights.inc unpacks the weights, and shim/ maps the SSE2 intrinsics
of the package's "sse2" backend to WebAssembly SIMD and stands in for the
thread headers. Writes
.scratch/models/astraf0_light.wasm and embeds it in src/astraf0-light-wasm.ts.

-Os is on purpose. It is as fast as -O3 here, and it adds numbers up in the
order of the package's Linux build, so that the results agree.
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = ["backend", "signal_ops", "inference", "windows", "audio", "model/weights"]
HEADER = (
    "AstraF0_Light (1.08 M parameters), https://github.com/KdaiP/AstraF0_light, compiled to WebAssembly\\n"
    "Copyright (c) 2026 AstraF0_Light contributors. MIT License; see THIRD_PARTY_NOTICES.md.\\n"
    "Built by scripts/astraf0-light/build.py."
)

ap = argparse.ArgumentParser()
ap.add_argument("--source", type=Path, default=ROOT / ".scratch/AstraF0_light")
ap.add_argument("--wasm", type=Path, default=ROOT / ".scratch/models/astraf0_light.wasm")
args = ap.parse_args()
args.wasm.parent.mkdir(parents=True, exist_ok=True)

with tempfile.TemporaryDirectory() as tmp:
    # zig 0.17.1 fails on #embed, so the weights go in as a list of numbers.
    Path(tmp, "model.inc").write_text(",".join(map(str, (args.source / "weights/model.bin").read_bytes())))
    subprocess.run(
        [
            *(sys.executable, "-m", "ziglang", "c++", "-target", "wasm32-wasi", "-mexec-model=reactor"),
            *("-std=c++17", "-Os", "-msimd128", "-s", "-DNDEBUG"),
            *("-fno-rtti", "-fignore-exceptions", "-fno-math-errno", "-fopenmp-simd", "-Wno-pass-failed"),
            # The package's "sse2" backend. Its weights only take that backend's layout on x86.
            *("-DAF_TARGET=baseline", "-DAF_DSP=baseline", "-D__SSE2__", "-D_M_IX86"),
            *(f"-I{p}" for p in (HERE / "shim", HERE, tmp, *(args.source / d for d in ("cpp", "weights", "include")))),
            str(HERE / "module.cpp"),
            *(str(args.source / f"cpp/{name}.cpp") for name in SOURCES),
            *("-o", str(args.wasm)),
        ],
        check=True,
    )
subprocess.run(
    [
        *("node", "--experimental-strip-types", "--no-warnings", str(ROOT / "scripts/embed-model.ts")),
        *(str(args.wasm), str(ROOT / "src/astraf0-light-wasm.ts"), "ASTRAF0_LIGHT_WASM_BASE64", HEADER),
    ],
    check=True,
)
