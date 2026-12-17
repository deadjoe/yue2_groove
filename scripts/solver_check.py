"""Does the GGUF engine's abm3 solver still land where it should?  Run after a yue2.cpp upgrade.

Renders the semantic tokens and noise of saved runs three ways with the installed engine and
compares the latents with a fourth, near-exact solution:

  reference   midpoint, 128 steps (256 network evaluations)
  midpoint    32 steps (64 evaluations): the protocol's setting, the yardstick
  abm3        24 evaluations: what GROOVE runs

A song passes when abm3 is at most 1.25 times as far from the reference as midpoint is, or within
1 % of it.  Only the solver differs between the renders, so a failure means the solver or its
glue broke, not that the model sounds different.

  .venv/bin/python scripts/solver_check.py RUN_DIR [RUN_DIR ...]

The first --seconds (60) of each song are rendered: about 5 minutes a song on an M1 Max.  Take
three or more songs of different styles; docs/GGUF_ENGINE.md §1 lists what was measured.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from yue2_groove import config, gguf_engine

RENDERS = {"reference": ("midpoint", 128), "midpoint": ("midpoint", 32), "abm3": ("abm3", 24)}


def render(run: Path, frames: int, solver: str, steps: int, gguf: tuple[Path, Path]) -> np.ndarray:
    saved = json.loads((run / "request.json").read_text(encoding="utf-8"))
    score = run / "score.abc"
    request = SimpleNamespace(**{**saved, "abc": None})
    if saved["cot"] != "off":
        request.abc = score.read_text(encoding="utf-8")
    sampling = gguf_engine._SEMANTIC_DEFAULTS  # unused: the tokens are given
    payload = gguf_engine.build_request(
        request,
        abc_sampling=sampling,
        semantic_sampling=sampling,
        steps=steps,
        solver=solver,
        semantic_tokens=np.load(run / "semantic.npy")[:frames].tolist(),
    )
    with tempfile.TemporaryDirectory(dir=gguf[0].parent) as tmp:
        work = Path(tmp)
        (work / "request.json").write_text(json.dumps(payload), encoding="utf-8")
        argv = [gguf_engine.binary("yue-synth"), "--model", gguf[0], "--vae", gguf[1]]
        argv += ["--request", work / "request.json", "--out", work / "audio.wav"]
        argv += ["--latent", work / "latent.vae"]
        done = subprocess.run(
            [str(a) for a in argv], capture_output=True, check=False, **config.SUBPROCESS_TEXT
        )
        if done.returncode != 0:
            raise SystemExit(f"yue-synth failed:\n{done.stderr[-2000:]}")
        return np.fromfile(work / "latent.vae", dtype=np.float32)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", nargs="+", type=Path, help="run directories (semantic.npy …)")
    parser.add_argument("--seconds", type=float, default=60.0, help="how much of each song")
    args = parser.parse_args(argv)

    config.load_env()
    if "--solver" not in gguf_engine._banner():
        raise SystemExit("the installed yue2.cpp has no abm3 solver")
    gguf = gguf_engine.ready_made(gguf_engine.gguf_dir(), gguf_engine.quant())
    if gguf is None:
        raise SystemExit("set YUE2_GROOVE_GGUF to a folder with the published GGUF files")
    print(f"yue2.cpp {gguf_engine.engine_version()}, {gguf[0].name}")

    failed = 0
    for run in args.runs:
        frames = int(args.seconds * gguf_engine.FRAME_RATE)
        latents = {name: render(run, frames, *how, gguf) for name, how in RENDERS.items()}
        exact = latents["reference"]
        error = {
            name: float(np.sqrt(np.mean((latents[name] - exact) ** 2)) / exact.std())
            for name in ("midpoint", "abm3")
        }
        ok = error["abm3"] <= max(0.01, 1.25 * error["midpoint"])  # False for NaN too
        failed += not ok
        print(
            f"{'ok  ' if ok else 'FAIL'} {run.name}: abm3 {error['abm3']:.2%}, "
            f"midpoint {error['midpoint']:.2%} from the reference"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
