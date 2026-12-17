"""scripts/solver_check.py must fail when the engine did not run the solver under test.

A stub yue-synth answers with the engine's log lines and latents; no model, no GPU."""

from __future__ import annotations

import importlib.util
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from yue2_groove import config, gguf_engine

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "solver_check.py"
FRAMES = 50

STUB = """
import json, sys
from pathlib import Path
import numpy as np

flags = dict(zip(sys.argv[1::2], sys.argv[2::2]))
request = json.loads(Path(flags["--request"]).read_text(encoding="utf-8"))
solver, steps, fault = request["solver"], request["steps"], FAULT
frames = len(request["semantic_tokens"].split(","))
exact = np.random.default_rng(0).standard_normal(frames * 64).astype(np.float32)
error = {"abm3": 0.02, "midpoint": 0.02 if steps == 32 else 0.0}[solver]
ending = ", 9000 ms (1.0 ms/step)"
solved = "[NAR] Solved: T_lat=50, 1 variations, "
planned = 3 if solver == "abm3" and fault in ("lost", "repeated") else 1
print(f"[NAR] Song 0: 50 frames (2.0 s), prefix 9, {planned} chunk{'s' if planned > 1 else ''} of 50, 1 variation", file=sys.stderr)
if solver == "abm3":
    if fault == "fallback":
        print("[NAR] Fallback: abm3 gave no usable result, solving with midpoint in 32 steps", file=sys.stderr)
    if fault in ("fallback", "ignored"):
        print(f"{solved}32 steps{ending}", file=sys.stderr)
    elif fault != "silent":
        done = 12 if fault == "steps" else steps
        for _ in range({"lost": 1, "repeated": 4}.get(fault, 1)):
            print(f"{solved}{done} steps of abm3{ending}", file=sys.stderr)
    if fault == "far":
        error = 0.2
else:
    print(f"{solved}{steps} steps{ending}", file=sys.stderr)
latent = exact * (1 + error)
if solver == "abm3" and fault == "short":
    latent = latent[:64]
if solver == "abm3" and fault == "nan":
    latent[7] = np.nan
latent.astype(np.float32).tofile(flags["--latent"])
sys.exit(3 if solver == "abm3" and fault == "crash" else 0)
"""


@pytest.fixture
def check(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("solver_check", SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    run = tmp_path / "song"
    run.mkdir()
    saved = {"style": "pop", "lyrics": "la", "cot": "full", "seed": 3, "cfg_scale": None}
    (run / "request.json").write_text(json.dumps(saved), encoding="utf-8")
    (run / "score.abc").write_text("X:1\nK:C\n", encoding="utf-8")
    np.save(run / "semantic.npy", np.arange(FRAMES))
    gguf = (tmp_path / "backbone.gguf", tmp_path / "vae.gguf")
    monkeypatch.setattr(config, "load_env", lambda: None)
    monkeypatch.setattr(gguf_engine, "_banner", lambda path=None: "--solver <name>")
    monkeypatch.setattr(gguf_engine, "ready_made", lambda *a: gguf)
    real_popen = gguf_engine.subprocess.Popen
    monkeypatch.setattr(
        gguf_engine.subprocess,
        "Popen",
        lambda argv, **kwargs: real_popen([sys.executable, *argv], **kwargs),
    )

    def run_with(fault: str | None) -> int:
        stub = tmp_path / "yue-synth.py"
        stub.write_text(textwrap.dedent(STUB).replace("FAULT", repr(fault)), encoding="utf-8")
        monkeypatch.setattr(gguf_engine, "binary", lambda name: stub)
        return module.main([str(run)])

    return run_with


def test_a_sound_solver_passes(check, capsys):
    assert check(None) == 0
    assert capsys.readouterr().out.splitlines()[-1].startswith("ok ")


@pytest.mark.parametrize(
    ("fault", "says"),
    [
        ("fallback", "fell back to midpoint"),  # midpoint compared with itself would pass
        ("ignored", "asked for ('abm3', 24)"),
        ("steps", "asked for ('abm3', 24)"),
        ("silent", "reports nothing"),
        ("lost", "announced 3 chunks and reports 1 solved"),
        ("repeated", "announced 3 chunks and reports 4 solved"),
        ("short", "64 latent values for 50 frames"),
        ("nan", "not finite"),
        ("crash", "exit 3"),
        ("far", "from the reference"),
    ],
)
def test_anything_else_fails(check, capsys, fault, says):
    assert check(fault) == 1
    out = capsys.readouterr().out
    assert says in out[out.index("\nFAIL ") :]
