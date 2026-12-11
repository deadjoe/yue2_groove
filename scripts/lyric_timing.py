"""Time the lyric lines of saved runs with YuE2's own attention (yue2_groove.lyric_timing).

  python scripts/lyric_timing.py --model MODEL_DIR RUN_DIR [RUN_DIR ...]

MODEL_DIR is the YuE2-3B folder; each RUN_DIR needs request.json, prefix.npy and
semantic.npy (any finished run).  Writes RUN_DIR/lyrics-timing.json and prints the
lines with their times.  PyTorch engine only (CUDA or MPS; CPU works but is slow).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from yue2_groove import adapter, lyric_timing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--vae", type=Path, help="default: YuE2-Vae next to the model")
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    pipe, _ = adapter.load_pipeline(
        str(args.model),
        vae=str(args.vae or args.model.parent / "YuE2-Vae"),
        device=device,
        dtype="bfloat16",
        backend="torch-eager" if device == "cpu" else "torch",
        quantization="none",
        offload_ar=False,
        memory_budget_gib=24,
        ode_steps=32,
        vae_core_frames=None,
        revision=None,
        vae_revision=None,
        local_files_only=True,
    )
    for run in args.runs:
        start = time.perf_counter()
        lines = lyric_timing.compute(pipe, run)
        print(f"\n{run.name}: {len(lines)} lines in {time.perf_counter() - start:.1f}s")
        for line in lines:
            when = (
                "    --     "
                if line["start"] is None
                else f"{line['start']:5.1f}-{line['end']:5.1f}"
            )
            print(f"  {when} {' ' if line['show'] else 'x'} {line['text']}")


if __name__ == "__main__":
    main()
