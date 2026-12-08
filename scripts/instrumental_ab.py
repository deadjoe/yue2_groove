#!/usr/bin/env python3
"""Blind A/B listening test: groove INSTRUMENTAL vs the plain recipe Aulo uses today.

Run with the Python of an environment that has YuE2 + groove's dependencies and the model
weights (Pinokio's or a repo .venv); --groove picks the groove checkout to test (default:
the one this script is in):

    python scripts/instrumental_ab.py --engine gguf --out ~/instrumental-ab/gguf
    python scripts/instrumental_ab.py --engine torch --out ~/instrumental-ab/torch --limit 6

For every style it makes two clips with the same seed and length:
  plain        voice words out of the style + "instrumental, no vocals", empty sections
               ([Verse][Chorus][Bridge][Outro]), cot=full  (Aulo's bridge.py today)
  instrumental groove's INSTRUMENTAL (plan -> Vocal notes to Ins -> render)
and writes listen.html: per style the two clips as "1" and "2" in random order, with
clean / vocal / unsure buttons and a download of the answers.  key.json says which is
which; do not open it before listening.  Re-running skips clips already made.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path

STYLES = [
    "warm solo piano, gentle and lyrical, slow, 70 BPM",
    "cinematic orchestral, strings and french horns, epic build, 100 BPM",
    "lo-fi hip hop beat, dusty drums, mellow electric piano, vinyl crackle, 82 BPM",
    "upbeat synth pop, bright synths, punchy drums, female vocals, 118 BPM",
    "acoustic folk, fingerpicked guitar, harmonica, warm, 96 BPM",
    "Chinese pop ballad, piano and strings, emotional, 72 BPM",
    "smooth jazz, saxophone lead, upright bass, brushed drums, 90 BPM",
    "ambient soundscape, airy pads, soft textures, slow evolving",
    "hard rock, distorted electric guitars, driving drums, 140 BPM",
    "EDM, festival progressive house, big synth leads, 128 BPM",
    "bossa nova, nylon guitar, light percussion, 120 BPM",
    "epic trailer music, choir-free, taiko drums, brass hits, 90 BPM",
]
PLAIN_LYRICS = "[Verse]\n\n[Chorus]\n\n[Bridge]\n\n[Outro]\n"
SECONDS = 60
TOKENS_PER_SECOND = 25


def plain_style(instrumental, style: str) -> str:
    parts = [p.strip() for p in style.split(",")]
    kept = [p for p in parts if p and not instrumental._is_voice_part(p)]
    text = ", ".join(kept)
    for hint in ("instrumental", "no vocals"):
        if hint not in text.lower():
            text += ", " + hint
    return text


def load(args):
    sys.path.insert(0, str(Path(args.groove).expanduser().resolve()))
    from yue2_groove import adapter, config, instrumental
    from yue2_groove.webui import runtime

    settings = runtime.RuntimeSettings(
        "auto", "bfloat16", args.engine, "none", False, 24.0, 32, "auto",
        args.model or config.default_model(), "standard", "", "", "", True,
    )  # fmt: skip
    pipe, note = runtime.load_pipeline(settings)
    print(note, flush=True)
    abc = adapter.sampling(**runtime.ABC_DEFAULTS)
    sem_fields = dict(runtime.SEM_DEFAULTS, max_tokens=SECONDS * TOKENS_PER_SECOND)
    sem = adapter.sampling(**sem_fields)
    return adapter, instrumental, runtime, pipe, abc, sem


def make(args, which, style, seed, outdir, mods):
    adapter, instrumental, runtime, pipe, abc, sem = mods
    if (outdir / "audio.flac").is_file():
        return json.loads((outdir / "made.json").read_text())
    outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    record = {"which": which, "style": style, "seed": seed}
    if which == "plain":
        request = adapter.song_request(
            style=plain_style(instrumental, style), lyrics=PLAIN_LYRICS, cot="full", seed=seed,
            id="plain",
        )  # fmt: skip
        sem_fit, _ = runtime.fit_semantic_budget(pipe, request, abc, sem)
        song = adapter.generate(pipe, request, abc_sampling=abc, semantic_sampling=sem_fit)
    else:
        request = adapter.song_request(style=style, lyrics="", cot="full", seed=seed, id="instr")
        prepared = instrumental.prepare(pipe, request, abc_sampling=abc)
        instrumental.save(prepared, outdir)
        sem_fit, _ = runtime.fit_semantic_budget(pipe, prepared.request, abc, sem)
        song = adapter.generate(pipe, prepared.request, abc_sampling=abc, semantic_sampling=sem_fit)
        record["method"] = prepared.method
        record["attempts"] = len(prepared.record.get("attempts", []))
    song.save_artifacts(outdir)
    record["seconds"] = round(time.perf_counter() - t0, 1)
    (outdir / "made.json").write_text(json.dumps(record, indent=2))
    return record


PAGE = """<!doctype html><meta charset=utf-8><title>Instrumental A/B ({engine})</title>
<style>body{{font:16px/1.5 system-ui;max-width:860px;margin:30px auto;padding:0 16px}}
.case{{border-top:1px solid #ccc;padding:12px 0}} .clip{{display:flex;gap:10px;align-items:center;margin:6px 0}}
audio{{flex:1}} button.on{{background:#222;color:#fff}} small{{color:#666}}</style>
<h1>Instrumental A/B ({engine})</h1>
<p>For each clip: <b>clean</b> = no human voice at all; <b>vocal</b> = any singing, words, humming,
choir or spoken voice; <b>unsure</b> otherwise. Then press <b>Download answers</b> and send the file.</p>
{cases}
<p><button onclick="save()">Download answers</button></p>
<script>
const answers = {{}};
function pick(clip, value, el) {{
  answers[clip] = value;
  el.parentNode.querySelectorAll('button').forEach(b => b.classList.remove('on'));
  el.classList.add('on');
}}
function save() {{
  const blob = new Blob([JSON.stringify(answers, null, 2)], {{type: 'application/json'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob); a.download = 'answers-{engine}.json'; a.click();
}}
</script>
"""


def page(engine, rows, out):
    cases = []
    for index, (style, clips) in enumerate(rows, 1):
        items = []
        for label, clip in clips:
            buttons = "".join(
                f"<button onclick=\"pick('{clip}','{v}',this)\">{v}</button>"
                for v in ("clean", "vocal", "unsure")
            )
            items.append(
                f"<div class=clip><b>{label}</b><audio controls preload=none "
                f'src="{clip}/audio.flac"></audio>{buttons}</div>'
            )
        cases.append(
            f"<div class=case><div>{index}. {html.escape(style)}</div>{''.join(items)}</div>"
        )
    (out / "listen.html").write_text(PAGE.format(engine=engine, cases="".join(cases)))


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--groove", default=str(Path(__file__).resolve().parent.parent))
    cli.add_argument("--engine", choices=("gguf", "torch"), required=True)
    cli.add_argument("--out", required=True)
    cli.add_argument("--model", default="")
    cli.add_argument("--limit", type=int, default=len(STYLES))
    cli.add_argument("--seed", type=int, default=20261208)
    args = cli.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    mods = load(args)
    rng = random.Random(args.seed)
    rows, key, log = [], {}, []
    for index, style in enumerate(STYLES[: args.limit], 1):
        seed = args.seed + index
        clips = []
        for which in ("plain", "instrumental"):
            name = f"c{index:02d}-{rng.randrange(16**6):06x}"
            existing = [p.name for p in out.glob(f"c{index:02d}-*") if (p / "made.json").is_file()
                        and json.loads((p / "made.json").read_text())["which"] == which]  # fmt: skip
            name = existing[0] if existing else name
            try:
                made = make(args, which, style, seed, out / name, mods)
            except Exception:  # noqa: BLE001 — record and go on with the next clip
                (out / f"{name}.error.txt").write_text(traceback.format_exc())
                print(f"[{index}] {which} FAILED, see {name}.error.txt", flush=True)
                continue
            key[name] = which
            log.append(made)
            clips.append(name)
            print(f"[{index}/{args.limit}] {which}: {made['seconds']} s {made.get('method', '')}",
                  flush=True)  # fmt: skip
        rng.shuffle(clips)
        rows.append((style, [(str(i), c) for i, c in enumerate(clips, 1)]))
        (out / "key.json").write_text(json.dumps(key, indent=2))
        (out / "made.json").write_text(json.dumps(log, indent=2))
        page(args.engine, rows, out)
    print(f"done: open {out / 'listen.html'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
