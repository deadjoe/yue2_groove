#!/usr/bin/env python3
"""Blind listening test of INSTRUMENTAL variants on the styles that still leak a voice.

Four variants of groove's INSTRUMENTAL, same style and seed:
  base   as shipped: upstream's wording ("…, no vocals, no singing, no choir, no spoken
         words."), CFG off (the protocol default 1.0 for plan mode full/melody)
  cfg    the same score rendered with CFG 1.5 (upstream's negative branch: instruction +
         the same score, no style), so the style text weighs more
  words  positive wording only, no voice word anywhere: "Instrumental, …, instruments only."
  both   words + cfg

base and cfg share one planned score (CFG only acts on the render), as do words and both.
Run with an environment that has YuE2 + groove's dependencies and the weights:

    python scripts/instrumental_variants.py --engine gguf --out ~/instrumental-ab/variants

Writes listen.html (per style and seed the four clips as 1-4 in random order, clean /
vocal / unsure buttons, Download answers), key.json (do not open before listening) and
made.json.  Re-running skips clips already made.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import instrumental_ab as ab  # noqa: E402

# The styles whose INSTRUMENTAL take still had a voice in the first GGUF round.
LEAKY = [2, 4, 8, 10, 12]
CFG = 1.5
POSITIVE = ("instruments only",)
VARIANTS = {"base": (False, None), "cfg": (False, CFG), "words": (True, None), "both": (True, CFG)}


def render(args, mods, style, seed, positive, renders, out, names):
    """Plan once for *positive* wording, then render each (variant, cfg) in *renders*."""
    adapter, instrumental, runtime, pipe, abc, sem = mods
    todo = [(v, c) for v, c in renders if not (out / names[v] / "audio.flac").is_file()]
    if not todo:
        return
    saved = instrumental.NO_VOICE
    instrumental.NO_VOICE = POSITIVE if positive else saved
    try:
        t0 = time.perf_counter()
        request = adapter.song_request(style=style, lyrics="", cot="full", seed=seed, id="var")
        prepared = instrumental.prepare(pipe, request, abc_sampling=abc)
        plan_seconds = time.perf_counter() - t0
    finally:
        instrumental.NO_VOICE = saved
    for variant, cfg in todo:
        outdir = out / names[variant]
        outdir.mkdir(parents=True, exist_ok=True)
        t1 = time.perf_counter()
        song_req = dataclasses.replace(prepared.request, cfg_scale=cfg)
        sem_fit, _ = runtime.fit_semantic_budget(pipe, song_req, abc, sem)
        song = adapter.generate(pipe, song_req, abc_sampling=abc, semantic_sampling=sem_fit)
        instrumental.save(prepared, outdir)
        song.save_artifacts(outdir)
        record = {
            "variant": variant,
            "style": style,
            "seed": seed,
            "render_style": song_req.style,
            "cfg_scale": cfg,
            "method": prepared.method,
            "attempts": len(prepared.record.get("attempts", [])),
            "vocal_notes_moved": (prepared.record.get("transfer") or {}).get("vocal_notes_before"),
            "plan_seconds": round(plan_seconds, 1),
            "render_seconds": round(time.perf_counter() - t1, 1),
        }
        (outdir / "made.json").write_text(json.dumps(record, indent=2))
        print(f"  {variant}: {record['render_seconds']} s (plan {record['plan_seconds']} s)",
              flush=True)  # fmt: skip


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--groove", default=str(HERE.parent))
    cli.add_argument("--engine", choices=("gguf", "torch"), required=True)
    cli.add_argument("--out", required=True)
    cli.add_argument("--model", default="")
    cli.add_argument("--seeds", type=int, default=2, help="seeds per style")
    cli.add_argument("--seed", type=int, default=20261300)
    args = cli.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    mods = ab.load(args)
    rng = random.Random(args.seed)
    rows, key = [], {}
    cases = [(i, k) for k in range(args.seeds) for i in LEAKY]
    for number, (index, take) in enumerate(cases, 1):
        style = ab.STYLES[index - 1]
        seed = args.seed + 10 * index + take
        names = {}
        for variant in VARIANTS:
            found = [
                p.name
                for p in out.glob(f"s{index:02d}t{take}-*")
                if (p / "made.json").is_file()
                and json.loads((p / "made.json").read_text())["variant"] == variant
            ]
            fresh = f"s{index:02d}t{take}-{rng.randrange(16**6):06x}"
            names[variant] = found[0] if found else fresh
        print(f"[{number}/{len(cases)}] style {index}, seed {seed}", flush=True)
        for positive in (False, True):
            renders = [(v, c) for v, (p, c) in VARIANTS.items() if p == positive]
            try:
                render(args, mods, style, seed, positive, renders, out, names)
            except Exception:  # noqa: BLE001 — record and go on with the next case
                where = out / f"s{index:02d}t{take}-{'words' if positive else 'base'}.error.txt"
                where.write_text(traceback.format_exc())
                print(f"  FAILED, see {where.name}", flush=True)
        clips = [n for v, n in names.items() if (out / n / "audio.flac").is_file()]
        key.update({names[v]: v for v in VARIANTS if names[v] in clips})
        rng.shuffle(clips)
        rows.append((f"{style} (take {take + 1})", [(str(i), c) for i, c in enumerate(clips, 1)]))
        (out / "key.json").write_text(json.dumps(key, indent=2))
        ab.page("variants", rows, out)
    print(f"done: open {out / 'listen.html'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
