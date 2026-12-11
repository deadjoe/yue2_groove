"""INSTRUMENTAL: upstream's score-transfer recipe (yue2-music skill v1.2.0) as one call.

Model-free: planning and rendering are replaced by fakes; the score conversion is
upstream's own vendored code running on real YuE2-dialect scores.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from yue2_groove import adapter, instrumental

pytest.importorskip("yue2")

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "yue2_groove" / "vendor" / "instrumental"
MELODY = (ROOT / "yue2_groove" / "examples" / "melody.abc").read_text(encoding="utf-8")

# Byte-identical copies of skills/yue2-music/instrumental/scripts at YuE 1116bea (and the
# skill's LICENSE).  A change here must be a deliberate re-vendor, recorded in NOTICE.
VENDORED = {
    "abc_tools.py": "2c14660882d6ac4014fd802acc9b4af346567c81a3107eddd2aaf98da342386b",
    "common.py": "2929619bd37a176c87c37fdcde9864613d4d5172ca2d89d724aa450a4d7053be",
    "compile_score.py": "c4eec7f68e3f09b93b45d568a8af640b3f10bb47d31ef6d3b6ce4ae23ac1dea3",
    "instrumentalize.py": "a769111656f418cf4298841dc4a7f6be1a50bfae1e66b1bccfaca3eacf948681",
}

# A YuE2 full-mode score: chords on Vocal, a sung line, an Ins line that overlaps it.
CHORDS = """X:1
T:
M:4/4
L:1/16
Q:1/4=96
V: Vocal clef=treble name="Vocal Melody" snm="Vocal"
V: Ins clef=treble name="Ins Melody" snm="Inst."
K:C
% intro
V: Vocal
"C"z16|"G"z16|
V: Ins
c4e4g4e4|d4B4G8|
% verse
V: Vocal
"C"E2G2A2G2E2D2C4|"G"D2E2G2E2D2C2D4|
V: Ins
Z|G,8z8|
% chorus
V: Vocal
"F"A2c2B2A2G2E2D4|"C"E2G2A2G2E2D2C4|
V: Ins
Z2|
"""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ── the vendored code ───────────────────────────────────────────────────────


def test_vendored_helpers_are_upstreams_files() -> None:
    for name, digest in VENDORED.items():
        assert _sha(VENDOR / name) == digest, f"{name} differs from the vendored upstream copy"
    assert (VENDOR / "LICENSE").read_text(encoding="utf-8").startswith("MIT License")
    notice = (ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "yue2_groove/vendor/instrumental/" in notice


def test_loading_the_helpers_leaves_no_bare_module_names() -> None:
    instrumental.convert(MELODY)
    for name in ("abc_tools", "common", "compile_score", "instrumentalize"):
        assert name not in sys.modules
        assert f"yue2_groove.vendor.instrumental.{name}" in sys.modules


# ── texts ───────────────────────────────────────────────────────────────────


def test_style_drops_voice_parts_and_adds_the_skills_conditions() -> None:
    style = instrumental.instrumental_style(
        "English, warm piano pop, expressive female voice, acoustic piano, 88 BPM"
    )
    assert style == (
        "Instrumental, warm piano pop, acoustic piano, 88 BPM, "
        "no vocals, no singing, no choir, no spoken words."
    )


def test_style_keeps_a_leading_instrumental_and_existing_conditions() -> None:
    style = instrumental.instrumental_style("instrumental lo-fi beat, no vocals.")
    assert style.startswith("instrumental lo-fi beat, ")
    assert style.count("no vocals") == 1
    assert style.endswith("no singing, no choir, no spoken words.")


def test_style_never_says_instrumental_twice() -> None:
    for typed in (
        "Epic orchestral, Instrumental",
        "Instrumental, epic orchestral",
        "epic, instrumental.",
    ):
        style = instrumental.instrumental_style(typed)
        assert style.lower().count("instrumental") == 1, style
        assert style.lower().startswith("instrumental, epic")


def test_style_only_voices_falls_back_to_the_skill_default() -> None:
    assert instrumental.instrumental_style("Mandarin, male vocals").startswith(
        "Instrumental, Expressive instrumental music, no vocals"
    )


def test_planning_lyrics_keep_section_tags_only() -> None:
    assert instrumental.planning_lyrics("") == instrumental.PLAN_LYRICS
    assert instrumental.planning_lyrics("[Verse]\nla la\n[Chorus]") == "[Verse]\n\n[Chorus]\n"
    assert not instrumental.has_words("[Intro]\n\n[Outro]\n")
    assert instrumental.has_words("[Verse]\nla la")


def test_render_lyrics_are_the_scores_section_tags() -> None:
    assert instrumental.section_lyrics(CHORDS) == "[Intro]\n\n[Verse]\n\n[Chorus]\n"


# ── the conversion ──────────────────────────────────────────────────────────


def _parse(text):
    return instrumental._vendored()["abc_tools"].parse_abc(text)


@pytest.mark.parametrize("source", [MELODY, CHORDS], ids=["melody", "full"])
def test_convert_moves_every_vocal_note_to_ins(source) -> None:
    before = _parse(source)
    converted, transfer = instrumental.convert(source)
    after = _parse(converted)
    assert not after.voices["Vocal"].notes
    for note in before.voices["Vocal"].notes:
        assert note in after.voices["Ins"].notes
    assert after.bpm == before.bpm
    assert transfer["vocal_notes_before"] == len(before.voices["Vocal"].notes)
    assert transfer["vocal_notes_after"] == 0
    instrumental.check_score(converted)  # what the render accepts


def test_overlapping_ins_notes_yield_to_the_melody_and_are_recorded() -> None:
    _, transfer = instrumental.convert(CHORDS)
    assert transfer["overlap_policy"] == "vocal"
    assert transfer["affected_ins_notes"]  # the G, under the verse melody


def test_check_score_refuses_a_sung_vocal_line() -> None:
    with pytest.raises(ValueError, match="Vocal"):
        instrumental.check_score(MELODY)


# ── prepare / generate with fake engines ────────────────────────────────────


def _request(**fields):
    base = {"style": "warm piano pop, female voice", "lyrics": "", "cot": "full", "seed": 7}
    base.update(fields)
    return adapter.song_request(**base)


def _plans(monkeypatch, *scores):
    """adapter.plan returns *scores* in turn (None = cut off); the calls are recorded."""
    calls = []
    queue = list(scores)

    def fake_plan(pipe, request, *, abc_sampling, cancelled=None, on_token=None):
        calls.append(request)
        score = queue.pop(0)
        return SimpleNamespace(abc=score, truncated=score is None)

    monkeypatch.setattr(adapter, "plan", fake_plan)
    return calls


def test_prepare_plans_converts_and_renders_the_fixed_score(monkeypatch) -> None:
    calls = _plans(monkeypatch, CHORDS)
    prepared = instrumental.prepare(object(), _request(), abc_sampling=None)
    (planned,) = calls
    assert planned.abc is None and planned.seed == 7
    assert planned.lyrics == instrumental.PLAN_LYRICS
    assert "female voice" not in planned.style and planned.style.startswith("Instrumental, ")
    render = prepared.request
    assert prepared.method == "score-transfer"
    assert render.abc == prepared.score and not _parse(render.abc).voices["Vocal"].notes
    assert render.cot == "full"  # the planned score has chords
    assert render.lyrics == "[Intro]\n\n[Verse]\n\n[Chorus]\n"
    assert render.seed == 7 and render.style == planned.style
    assert prepared.plan_abc == CHORDS
    assert prepared.record["score_origin"] == "YuE2"


def test_the_score_stage_cost_is_recorded_and_shown(monkeypatch) -> None:
    def fake_plan(pipe, request, *, abc_sampling, cancelled=None, on_token=None):
        timing = {"output_tokens": 812, "seconds": 9.5, "ttft_seconds": 0.1}
        return SimpleNamespace(abc=CHORDS, truncated=False, timing=timing)

    from yue2_groove.webui import runtime

    monkeypatch.setattr(adapter, "plan", fake_plan)
    prepared = instrumental.prepare(object(), _request(), abc_sampling=None)
    (attempt,) = prepared.record["attempts"]
    assert attempt == {"seed": 7, "outcome": "converted", "output_tokens": 812, "seconds": 9.5}
    # the render stage gets a fixed score (ABC=0 tokens there), so say where they went
    assert "score planned separately: 812 ABC tokens" in runtime.instrumental_status(prepared)


def test_a_melody_only_score_renders_with_cot_melody(monkeypatch) -> None:
    _plans(monkeypatch, MELODY)
    prepared = instrumental.prepare(object(), _request(cot="melody"), abc_sampling=None)
    assert prepared.request.cot == "melody"


def test_an_unusable_score_is_planned_again_with_the_next_seed(monkeypatch) -> None:
    calls = _plans(monkeypatch, None, CHORDS)
    prepared = instrumental.prepare(object(), _request(), abc_sampling=None)
    assert [c.seed for c in calls] == [7, 8]
    assert prepared.method == "score-transfer"
    assert prepared.record["plan_seed"] == 8
    assert prepared.request.seed == 7  # the render keeps the user's seed
    assert [a["outcome"] for a in prepared.record["attempts"]] == ["unusable", "converted"]


def test_no_usable_score_falls_back_to_the_plain_recipe(monkeypatch) -> None:
    _plans(monkeypatch, None, "X:1\nnot a score\n")
    prepared = instrumental.prepare(
        object(), _request(lyrics="[Verse]\n\n[Chorus]\n"), abc_sampling=None
    )
    assert prepared.method == "fallback"
    assert prepared.request.abc is None and prepared.request.cot == "full"
    assert prepared.request.lyrics == "[Verse]\n\n[Chorus]\n"
    assert prepared.request.style.endswith("no spoken words.")
    assert len(prepared.record["attempts"]) == 2


def test_a_given_score_is_converted_without_planning(monkeypatch) -> None:
    calls = _plans(monkeypatch)
    prepared = instrumental.prepare(object(), _request(abc=CHORDS), abc_sampling=None)
    assert calls == []
    assert prepared.record["score_origin"] == "provided"
    assert prepared.plan_abc == CHORDS


def test_a_given_score_that_cannot_convert_is_an_error_not_a_fallback(monkeypatch) -> None:
    _plans(monkeypatch)
    with pytest.raises(ValueError):
        instrumental.prepare(object(), _request(abc="X:1\nnonsense\n"), abc_sampling=None)


def test_a_preview_score_budget_is_raised_so_the_score_is_not_cut(monkeypatch) -> None:
    budgets = []

    def fake_plan(pipe, request, *, abc_sampling, cancelled=None, on_token=None):
        budgets.append(abc_sampling.max_tokens)
        return SimpleNamespace(abc=CHORDS, truncated=False)

    monkeypatch.setattr(adapter, "plan", fake_plan)
    preview = adapter.sampling(
        temperature=0.7, top_p=0.9, top_k=30, repetition_penalty=1.005,
        penalty_window=100, min_tokens=32, max_tokens=700,
    )  # fmt: skip
    prepared = instrumental.prepare(object(), _request(), abc_sampling=preview)
    assert budgets == [instrumental.PLAN_MIN_TOKENS]
    assert "raised" in prepared.record["score_budget"]
    full = instrumental.planning_sampling(instrumental.planning_sampling(preview))
    assert full.max_tokens == instrumental.PLAN_MIN_TOKENS and full.temperature == 0.7


def test_plan_mode_off_is_refused() -> None:
    with pytest.raises(ValueError, match="cot"):
        instrumental.prepare(object(), _request(cot="off"), abc_sampling=None)


def test_generate_renders_the_prepared_request(monkeypatch) -> None:
    _plans(monkeypatch, CHORDS)
    rendered = []
    monkeypatch.setattr(
        adapter, "generate", lambda pipe, request, **kwargs: rendered.append(request) or "song"
    )
    song, prepared = instrumental.generate(
        object(), _request(), abc_sampling=None, semantic_sampling=None
    )
    assert song == "song"
    assert rendered == [prepared.request]


def test_save_writes_the_record_and_the_planned_score(monkeypatch, tmp_path) -> None:
    _plans(monkeypatch, CHORDS)
    prepared = instrumental.prepare(object(), _request(), abc_sampling=None)
    instrumental.save(prepared, tmp_path)
    record = json.loads((tmp_path / "instrumental.json").read_text(encoding="utf-8"))
    assert record["method"] == "score-transfer"
    assert "listen" in record["guarantee"]
    assert (tmp_path / "instrumental" / "plan.abc").read_text(encoding="utf-8") == CHORDS


def test_adapter_plan_passes_token_progress_to_both_engines() -> None:
    assert "on_token" in inspect.signature(adapter.plan).parameters
    from yue2_groove import gguf_engine

    assert "on_token" in inspect.signature(gguf_engine.GgufPipeline.plan).parameters


# ── 01 GENERATE wiring ──────────────────────────────────────────────────────


def _webui():
    pytest.importorskip("gradio")
    return pytest.importorskip("yue2_groove.webui")


def test_generate_receives_the_instrumental_box_in_signature_order() -> None:
    webui = _webui()
    from yue2_groove.webui import generate_tab

    demo = webui.build_ui(
        {"device": "cpu", "dtype": "float32", "model": "m", "vae": "standard", "tab": 0}
        | {"status": ""}
    )
    fns = demo.fns.values() if isinstance(demo.fns, dict) else demo.fns
    (wired,) = [f for f in fns if getattr(f, "fn", None) is generate_tab.generate]
    params = [p for p in inspect.signature(generate_tab.generate).parameters if p != "progress"]
    assert len(wired.inputs) == len(params)
    box = wired.inputs[params.index("as_instrumental")]
    assert box.label == "INSTRUMENTAL" and box.value is False


def test_the_instrumental_tip_says_vocals_are_not_guaranteed_gone() -> None:
    _webui()
    from yue2_groove.webui import frontend

    assert "NOT guaranteed" in frontend.TIPS["INSTRUMENTAL"]


def test_instrumental_texts_accept_tags_and_refuse_words() -> None:
    _webui()
    import gradio as gr

    from yue2_groove.webui import generate_tab

    assert generate_tab.instrumental_texts("piano", "", "full") == ("piano", "")
    assert generate_tab.instrumental_texts("piano", "[Verse]\n[Chorus]", "melody") == (
        "piano",
        "[Verse]\n\n[Chorus]\n",
    )
    for style, lyrics, cot in (("", "", "full"), ("piano", "", "off"), ("piano", "la", "full")):
        with pytest.raises(gr.Error):
            generate_tab.instrumental_texts(style, lyrics, cot)


def test_run_instrumental_saves_the_record_then_renders(monkeypatch, tmp_path) -> None:
    _webui()
    from yue2_groove.webui import runtime

    _plans(monkeypatch, CHORDS)
    rendered = []

    def fake_run_generation(pipe, request, outdir, **kwargs):
        assert (Path(outdir) / "instrumental.json").is_file()  # saved before the render
        rendered.append(request)
        return "song", {"audio_seconds": 1.0}, 0.5

    monkeypatch.setattr(runtime, "run_generation", fake_run_generation)
    sampling = adapter.sampling(
        temperature=0.7, top_p=0.9, top_k=30, repetition_penalty=1.005,
        penalty_window=100, min_tokens=32, max_tokens=4096,
    )  # fmt: skip
    song, _result, _elapsed, prepared = runtime.run_instrumental(
        object(),
        _request(),
        tmp_path / "run",
        abc_sampling=sampling,
        semantic_sampling=sampling,
        progress=lambda *a, **k: None,
        note="",
    )
    assert song == "song" and rendered == [prepared.request]
    assert "listen before use" in runtime.instrumental_status(prepared)
