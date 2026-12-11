"""UI handler tests for 02 COVER and 03 EDIT — Gradio updates, no model.

The handlers are plain functions, so they can be called with values directly.
Model work is mocked at the ``adapter``/``sheetsage_adapter`` boundary; these
tests verify the state machine: guards, yields, button re-enabling, states.
"""

from __future__ import annotations

import json
import os
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

gr = pytest.importorskip("gradio")

edit_flow = pytest.importorskip("yue2_groove.edit_flow")
library = pytest.importorskip("yue2_groove.library")
webui = pytest.importorskip("yue2_groove.webui")
abc_tools = pytest.importorskip("yue2_groove.vendor.abc_tools")

BASE_ABC = textwrap.dedent("""\
    X:1
    T:
    M:4/4
    L:1/16
    Q:1/4=88
    V: Vocal clef=treble name="Vocal Melody" snm="Vocal"
    V: Ins clef=treble name="Ins Melody" snm="Inst."
    K:C
    % verse
    V: Vocal
    "C"E2G2A2G2E2D2C4|"Am"D2E2G2E2D2C2D4|
    V: Ins
    Z2|
""")
CHORD_FREE = BASE_ABC.replace('"C"', "").replace('"Am"', "")


@pytest.fixture(autouse=True)
def isolated_runs(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(webui.runtime, "RUNS", tmp_path / "runs")
    (tmp_path / "runs").mkdir()
    return tmp_path / "runs"


def make_work(root: Path, name: str = "20260901-120000-source") -> Path:
    directory = root / name
    directory.mkdir(parents=True)
    (directory / "score.abc").write_text(BASE_ABC, encoding="utf-8")
    (directory / "request.json").write_text(
        json.dumps(
            {
                "id": "source",
                "style": "English piano pop",
                "lyrics": "[Verse]\nla",
                "cot": "full",
                "seed": 5,
            }
        ),
        encoding="utf-8",
    )
    (directory / "result.json").write_text(json.dumps({"status": "complete"}), encoding="utf-8")
    return directory


# ── cover ────────────────────────────────────────────────────────────────


def test_score_panel_marks_the_textarea_label() -> None:
    html = webui.frontend.score_panel("COVER ABC", "nothing here")
    assert 'data-bb-abc="COVER ABC"' in html and "bb-score-inner" in html
    assert "nothing here" in html


def test_cover_strip_and_send_flow() -> None:
    stripped, status = webui.cover_tab.cover_strip(BASE_ABC, "both")
    assert '"C"' not in stripped and "verified" in status

    (score_update, cot_update, style_update, lyrics_update, score_input, tab_update, status) = (
        webui.cover_tab.cover_send_to_generate(
            BASE_ABC, "melody-full", "English jazz", "[Verse]\nla", "both"
        )
    )
    assert '"C"' not in score_update["value"] and score_update["value"].startswith("X:1")
    assert cot_update["value"] == "melody" and tab_update["selected"] == "gen"
    assert style_update["value"] == "English jazz" and lyrics_update["value"] == "[Verse]\nla"
    assert score_input["open"] is True  # the attached score is visible
    assert "STYLE, LYRICS" in status and "chord-free" in status and "GENERATE" in status

    # empty target fields do not wipe what 01 GENERATE already has
    (score_update, cot_update, style_update, lyrics_update, _score_input, _tab, status) = (
        webui.cover_tab.cover_send_to_generate(BASE_ABC, "full", "", "  ", "both")
    )
    assert '"C"' in score_update["value"] and cot_update["value"] == "full"
    assert "value" not in style_update and "value" not in lyrics_update
    assert "STYLE, LYRICS" not in status and "full score" in status

    with pytest.raises(gr.Error, match="Cannot send"):
        webui.cover_tab.cover_send_to_generate("   ", "melody-full", "", "", "both")


def test_cover_check_environment_reports_missing_configuration(monkeypatch) -> None:
    monkeypatch.delenv("YUE2_GROOVE_SHEETSAGE_PYTHON", raising=False)
    message = webui.cover_tab.cover_check_environment()
    assert "not ready" in message and "YUE2_GROOVE_SHEETSAGE_PYTHON" in message


def test_cover_transcribe_yields_result_and_frees_the_lock(monkeypatch, tmp_path: Path) -> None:
    audio = tmp_path / "ref.wav"
    audio.write_bytes(b"RIFF")
    transcript = webui.runtime.RUNS / "transcriptions" / "reference"
    transcript.mkdir(parents=True)
    (transcript / "score.abc").write_text(CHORD_FREE, encoding="utf-8")
    seen = {}

    def fake_transcribe(audio_path, **kwargs):
        seen.update(kwargs)
        return {
            "abc": CHORD_FREE,
            "warnings": ["low confidence"],
            "task": "melody-full",
            "melody_only": True,
            "output_dir": str(transcript),
            "device": "cpu",
            "dtype": "fp32",
        }

    monkeypatch.setattr(webui.cover_tab.sheetsage_adapter, "transcribe", fake_transcribe)
    yields = list(
        webui.cover_tab.cover_transcribe(
            str(audio),
            "melody-full",
            0,
            "m-a-p/SheetSage2",
            "auto",
            "auto",
            "",
            "/mert-snapshot",
            False,
            False,
        )
    )
    assert all(len(chunk) == 13 for chunk in yields)  # + current_bridge
    abc, files, status, *controls = yields[-1]
    assert len(controls) == 10
    assert controls[9] == str(transcript)  # transcription sets current work
    assert controls[7]["open"] is True  # GENERATE COVER surfaced
    assert controls[8]["value"] == "transcriptions/reference"  # new transcription preselected
    assert abc == CHORD_FREE and files and str(transcript / "score.abc") in files
    assert "low confidence" in status
    assert all(button["interactive"] is True for button in controls[:7])  # controls re-enabled
    assert seen["cancelled"] is not None and seen["base_model"] == "/mert-snapshot"
    assert seen["keep_warm"] is False
    assert seen["output_dir"].parent == webui.runtime.RUNS / "transcriptions"
    # the lock was released: a second transcription can start
    assert list(
        webui.cover_tab.cover_transcribe(
            str(audio), "melody-full", 0, "m", "auto", "auto", "", "", False, False
        )
    )


def test_cover_transcribe_honours_the_transcriptions_override(monkeypatch, tmp_path: Path) -> None:
    audio = tmp_path / "ref.wav"
    audio.write_bytes(b"RIFF")
    transcript = tmp_path / "transcript"
    transcript.mkdir()
    seen = {}
    monkeypatch.setenv("YUE2_GROOVE_TRANSCRIPTIONS", str(tmp_path / "custom-place"))

    def fake_transcribe(audio_path, **kwargs):
        seen.update(kwargs)
        return {
            "abc": CHORD_FREE,
            "warnings": [],
            "task": "melody-full",
            "melody_only": True,
            "output_dir": str(transcript),
            "device": "cpu",
            "dtype": "fp32",
        }

    monkeypatch.setattr(webui.cover_tab.sheetsage_adapter, "transcribe", fake_transcribe)
    list(
        webui.cover_tab.cover_transcribe(
            str(audio), "melody-full", 0, "m", "auto", "auto", "", "", False, False
        )
    )
    assert Path(seen["output_dir"]).parent == tmp_path / "custom-place"


def test_cover_transcribe_refuses_without_audio_and_when_busy() -> None:
    with pytest.raises(gr.Error, match="Upload a source audio"):
        next(
            webui.cover_tab.cover_transcribe(
                "", "melody-full", 0, "", "auto", "auto", "", "", False, False
            )
        )
    webui.runtime.RUNNING.acquire()
    try:
        yields = list(
            webui.cover_tab.cover_transcribe(
                "/tmp/x.wav", "melody-full", 0, "", "auto", "auto", "", "", False, False
            )
        )
        assert "already running" in yields[0][2]
    finally:
        webui.runtime.RUNNING.release()


# ── edit ─────────────────────────────────────────────────────────────────


def test_edit_load_fills_the_baseline(isolated_runs: Path) -> None:
    make_work(isolated_runs)
    (style, lyrics, abc, baseline_abc, rel, check_state, baseline_state, info, status) = (
        webui.edit_tab.edit_load("20260901-120000-source")
    )
    assert style["value"].startswith("English") and lyrics["value"].startswith("[Verse]")
    assert abc["value"] == BASE_ABC.strip() and baseline_abc == BASE_ABC.strip()
    assert rel == "20260901-120000-source" and check_state == {} and baseline_state is None
    assert "not frozen yet" in info and "Loaded" in status
    with pytest.raises(gr.Error, match="Pick a source work"):
        webui.edit_tab.edit_load("")


def test_edit_freeze_and_check_guards(isolated_runs: Path) -> None:
    make_work(isolated_runs)
    with pytest.raises(gr.Error, match="press LOAD first"):
        webui.edit_tab.edit_freeze("20260901-120000-source", "20260901-129999-other")
    record, info, status = webui.edit_tab.edit_freeze(
        "20260901-120000-source", "20260901-120000-source"
    )
    assert record["schema"] == "yue2-groove-baseline-v1" and "untouched" in info
    assert "frozen" in status
    with pytest.raises(gr.Error, match="Load a source work"):
        webui.edit_tab.edit_freeze("")

    with pytest.raises(gr.Error, match="Freeze the baseline"):
        webui.edit_tab.edit_check(BASE_ABC, BASE_ABC, "both", False, None, "exact", False)
    output, state = webui.edit_tab.edit_check(
        BASE_ABC, BASE_ABC, "both", False, record, "exact", False
    )
    assert json.loads(output)["match"] is True and state["sha256"]
    output, state = webui.edit_tab.edit_check(
        BASE_ABC, CHORD_FREE, "both", False, record, "exact", False
    )
    assert json.loads(output)["match"] is True  # chord-only edits pass
    with pytest.raises(gr.Error, match="Load a source work"):
        webui.edit_tab.edit_check("", BASE_ABC, "both", False, record, "exact", False)


class FakeSong:
    abc = BASE_ABC

    def __init__(self):
        self.timing = {
            "nar_seconds": 1.0,
            "vae_seconds": 0.5,
            "semantic": {"output_tps": 9.0},
            "abc": {"output_tokens": 10},
        }


def fake_run_generation(pipe, request, outdir, *args, **kwargs):
    Path(outdir).mkdir(parents=True, exist_ok=True)
    (Path(outdir) / "audio.flac").write_bytes(b"fLaC")
    manifest = kwargs.get("extra_manifest") or {}
    if manifest:
        (Path(outdir) / "edit_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return FakeSong(), {"audio_seconds": 12.5, "truncated": False}, 2.0


def edit_generate_args(**overrides):
    args = dict(  # noqa: C408 — test fixture builder
        style="jazz",
        lyrics="la",
        cot="full",
        seed=831001,
        cfg_scale=0,
        abc_text=BASE_ABC,
        baseline_abc=BASE_ABC,
        source_rel="20260901-120000-source",
        check_state={
            "sha256": edit_flow.sha256_text(edit_flow.clean_abc(BASE_ABC)),
            "match": True,
            "result": {"match": True},
            "voices": "both",
            "allow_tempo_change": False,
        },
        allow_changes=False,
        baseline_state={"schema": "yue2-groove-baseline-v1", "baseline": {"path": "/tmp/baseline"}},
        abc_temp=0.7,
        abc_p=0.9,
        abc_k=30,
        abc_rep=1.005,
        abc_win=100,
        abc_min=32,
        abc_max=4096,
        sem_temp=1.0,
        sem_p=0.95,
        sem_k=100,
        sem_rep=1.2,
        sem_win=50,
        sem_min=200,
        sem_max=9000,
        device="cpu",
        dtype="float32",
        backend="torch",
        quantization="none",
        offload_ar=False,
        budget=24,
        ode_steps=32,
        vae_core_frames="auto",
        model="m-a-p/YuE2-3B",
        vae_choice="standard",
        vae_custom="",
        revision="",
        vae_revision="",
        offline=False,
    )
    args.update(overrides)
    return [
        args[name]
        for name in (
            "style",
            "lyrics",
            "cot",
            "seed",
            "cfg_scale",
            "abc_text",
            "baseline_abc",
            "source_rel",
            "check_state",
            "allow_changes",
            "baseline_state",
            "abc_temp",
            "abc_p",
            "abc_k",
            "abc_rep",
            "abc_win",
            "abc_min",
            "abc_max",
            "sem_temp",
            "sem_p",
            "sem_k",
            "sem_rep",
            "sem_win",
            "sem_min",
            "sem_max",
            "device",
            "dtype",
            "backend",
            "quantization",
            "offload_ar",
            "budget",
            "ode_steps",
            "vae_core_frames",
            "model",
            "vae_choice",
            "vae_custom",
            "revision",
            "vae_revision",
            "offline",
        )
    ]


def test_edit_generate_guards(isolated_runs: Path, monkeypatch) -> None:
    with pytest.raises(gr.Error, match="cannot be used"):
        next(webui.edit_tab.edit_generate(*edit_generate_args(abc_text="   ")))
    with pytest.raises(gr.Error, match="Run CHECK INVARIANTS"):
        next(webui.edit_tab.edit_generate(*edit_generate_args(check_state={})))
    with pytest.raises(gr.Error, match="did not pass"):
        next(
            webui.edit_tab.edit_generate(
                *edit_generate_args(
                    check_state={
                        "sha256": edit_flow.sha256_text(edit_flow.clean_abc(BASE_ABC)),
                        "match": False,
                        "result": {"differences": ["Vocal: sounding notes differ"]},
                        "voices": "both",
                        "allow_tempo_change": False,
                    }
                )
            )
        )
    with pytest.raises(gr.Error, match="Freeze the baseline"):
        next(webui.edit_tab.edit_generate(*edit_generate_args(baseline_state=None)))
    with pytest.raises(gr.Error, match="Load a source work"):
        next(
            webui.edit_tab.edit_generate(*edit_generate_args(baseline_abc="", baseline_state=None))
        )
    # the override only lets a *failing* check through; freeze and the check stay mandatory
    with pytest.raises(gr.Error, match="Load a source work"):
        next(
            webui.edit_tab.edit_generate(
                *edit_generate_args(baseline_abc="", baseline_state=None, allow_changes=True)
            )
        )
    with pytest.raises(gr.Error, match="Freeze the baseline"):
        next(
            webui.edit_tab.edit_generate(
                *edit_generate_args(baseline_state=None, allow_changes=True)
            )
        )
    with pytest.raises(gr.Error, match="Run CHECK INVARIANTS"):
        next(webui.edit_tab.edit_generate(*edit_generate_args(check_state={}, allow_changes=True)))
    monkeypatch.setattr(webui.runtime, "get_pipe", lambda *a, **k: (object(), "note"))
    monkeypatch.setattr(webui.runtime, "run_generation", fake_run_generation)
    failing = {
        "sha256": edit_flow.sha256_text(edit_flow.clean_abc(BASE_ABC)),
        "match": False,
        "result": {"match": False, "differences": ["Vocal: sounding notes differ"]},
        "voices": "both",
        "allow_tempo_change": False,
    }
    yields = list(
        webui.edit_tab.edit_generate(*edit_generate_args(check_state=failing, allow_changes=True))
    )
    assert all(len(chunk) == 11 for chunk in yields)  # matches the 11 wired outputs
    audio, _abc, _files, _status, *rest = yields[-1]
    assert len(rest) == 7  # 6 idle buttons + last run
    assert audio.endswith("audio.flac") and rest[0]["interactive"] is True
    last_run = rest[-1]
    assert Path(last_run, "edit_manifest.json").is_file()
    manifest = json.loads(Path(last_run, "edit_manifest.json").read_text(encoding="utf-8"))
    assert manifest["permitted"]["changes_override"] is True
    assert manifest["source"]["frozen"] is True  # never null on this path
    assert manifest["invariants"]["match"] is False  # the permitted difference is recorded
    assert manifest["abc"]["after_sha256"]


def test_edit_generate_happy_path_writes_a_manifest(isolated_runs: Path, monkeypatch) -> None:
    monkeypatch.setattr(webui.runtime, "get_pipe", lambda *a, **k: (object(), "note"))
    monkeypatch.setattr(webui.runtime, "run_generation", fake_run_generation)
    yields = list(webui.edit_tab.edit_generate(*edit_generate_args()))
    assert all(len(chunk) == 11 for chunk in yields)
    audio, result_abc, _files, status, *rest = yields[-1]
    # the editor is not an output: only the separate RESULT ABC box receives song.abc
    assert audio.endswith("audio.flac") and result_abc == FakeSong.abc
    assert all(button["interactive"] is True for button in rest[:-1])  # 6 idle buttons
    assert "edit_manifest.json" in status
    last_run = rest[-1]
    manifest = json.loads(Path(last_run, "edit_manifest.json").read_text(encoding="utf-8"))
    assert manifest["source"]["rel"] == "20260901-120000-source"
    assert manifest["invariants"]["match"] is True
    assert manifest["abc"]["after_sha256"] == edit_flow.sha256_text(edit_flow.clean_abc(BASE_ABC))


def test_edit_generate_event_targets_the_result_box_not_the_editor(isolated_runs: Path) -> None:
    """Regression: GENERATE EDITED must never write back into EDITED ABC."""
    demo = webui.build_ui(
        {
            "device": "cpu",
            "dtype": "float32",
            "model": "m-a-p/YuE2-3B",
            "vae": "standard",
            "tab": 2,
            "status": "",
        }
    )
    components = {
        c.elem_id: c
        for c in demo.blocks.values()
        if getattr(c, "elem_id", None) in ("bb-edit-abc", "bb-edit-result-abc")
    }
    events = [f for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "edit_generate"]
    assert len(events) == 1
    assert components["bb-edit-result-abc"] in events[0].outputs
    assert components["bb-edit-abc"] not in events[0].outputs


def test_edit_compare_requires_both_sides(isolated_runs: Path) -> None:
    with pytest.raises(gr.Error, match="Load a source work"):
        webui.edit_tab.edit_compare("", "/tmp/x")
    with pytest.raises(gr.Error, match="Generate an edited version"):
        webui.edit_tab.edit_compare("20260901-120000-source", "")


def test_edit_source_choices_skip_non_works(isolated_runs: Path) -> None:
    make_work(isolated_runs)
    (isolated_runs / "transcriptions").mkdir()
    (isolated_runs / "baselines").mkdir()
    (isolated_runs / "20260902-000000-run").mkdir()
    (isolated_runs / "20260902-000000-run" / "latent.npy").write_bytes(b"npy")
    scanned = {Path(p).name for p in webui.runtime.scan_runs()}
    assert scanned == {"20260902-000000-run", "20260901-120000-source"}
    assert "transcriptions" not in scanned and "baselines" not in scanned
    choices = webui.edit_tab.edit_choices()["choices"]
    assert any(rel == "20260901-120000-source" for _label, rel in choices)


# ── helpers / layout ─────────────────────────────────────────────────────


def test_score_panel_escapes_data_attributes() -> None:
    html_text = webui.frontend.score_panel('OP"EN', 'quote " and <tag> & more', elem_id="bb-x")
    assert 'data-bb-abc="OP&quot;EN"' in html_text
    assert 'data-bb-empty="quote &quot; and &lt;tag&gt; &amp; more"' in html_text
    assert "<tag>" not in html_text


def test_sampling_summary_mirrors_the_shared_sliders() -> None:
    text = webui.cover_tab.sampling_summary(
        0.7, 0.9, 30, 1.005, 100, 32, 4096, 1.0, 0.95, 100, 1.2, 50, 200, 9000
    )
    assert text.splitlines()[0].startswith("ABC")
    assert "max=4096" in text and text.splitlines()[1].startswith("SEM") and "max=9000" in text


# ── direct cover generation ──────────────────────────────────────────────


def cover_generate_args(**overrides):
    args = dict(  # noqa: C408 — test fixture builder
        style="English jazz",
        lyrics="[Verse]\nla",
        abc_text=BASE_ABC,
        task="melody-full",
        keep_voice="both",
        seed=831001,
        cfg_scale=0,
        as_instrumental=False,
        abc_temp=0.7,
        abc_p=0.9,
        abc_k=30,
        abc_rep=1.005,
        abc_win=100,
        abc_min=32,
        abc_max=4096,
        sem_temp=1.0,
        sem_p=0.95,
        sem_k=100,
        sem_rep=1.2,
        sem_win=50,
        sem_min=200,
        sem_max=9000,
        device="cpu",
        dtype="float32",
        backend="torch",
        quantization="none",
        offload_ar=False,
        budget=24,
        ode_steps=32,
        vae_core_frames="auto",
        model="m-a-p/YuE2-3B",
        vae_choice="standard",
        vae_custom="",
        revision="",
        vae_revision="",
        offline=False,
    )
    args.update(overrides)
    return [
        args[name]
        for name in (
            "style",
            "lyrics",
            "abc_text",
            "task",
            "keep_voice",
            "seed",
            "cfg_scale",
            "as_instrumental",
            "abc_temp",
            "abc_p",
            "abc_k",
            "abc_rep",
            "abc_win",
            "abc_min",
            "abc_max",
            "sem_temp",
            "sem_p",
            "sem_k",
            "sem_rep",
            "sem_win",
            "sem_min",
            "sem_max",
            "device",
            "dtype",
            "backend",
            "quantization",
            "offload_ar",
            "budget",
            "ode_steps",
            "vae_core_frames",
            "model",
            "vae_choice",
            "vae_custom",
            "revision",
            "vae_revision",
            "offline",
        )
    ]


def test_cover_generate_runs_directly_from_the_cover_tab(isolated_runs: Path, monkeypatch) -> None:
    captured = {}

    def fake_run_generation(pipe, request, outdir, **kwargs):
        captured["cot"] = request.cot
        captured["abc"] = request.abc
        Path(outdir).mkdir(parents=True, exist_ok=True)
        (Path(outdir) / "audio.flac").write_bytes(b"fLaC")
        return FakeSong(), {"audio_seconds": 12.5, "truncated": False}, 1.0

    monkeypatch.setattr(webui.runtime, "get_pipe", lambda *a, **k: (object(), "note"))
    monkeypatch.setattr(webui.runtime, "run_generation", fake_run_generation)

    yields = list(webui.cover_tab.cover_generate(*cover_generate_args()))
    assert all(len(chunk) == 12 for chunk in yields)  # + cover_last_run for OPEN IN LIBRARY
    status, audio, result_abc, _files, *rest = yields[-1]
    assert Path(rest[-1]).name.startswith("2") and "cover-" in Path(rest[-1]).name  # run dir kept
    buttons = rest[:-1]
    assert captured["cot"] == "melody" and '"C"' not in captured["abc"]
    assert audio.endswith("audio.flac") and result_abc == FakeSong.abc
    assert len(buttons) == 7 and all(b["interactive"] is True for b in buttons)
    assert "run directory" in status

    # a full-score transcription keeps its chord symbols and uses cot=full
    list(webui.cover_tab.cover_generate(*cover_generate_args(task="full")))
    assert captured["cot"] == "full" and '"C"' in captured["abc"]

    with pytest.raises(gr.Error, match="score-conditioned"):
        next(webui.cover_tab.cover_generate(*cover_generate_args(abc_text="   ")))


# ── comparison builders ──────────────────────────────────────────────────


def test_edit_compare_feeds_the_source_and_last_run_to_the_builder(
    isolated_runs: Path, monkeypatch
) -> None:
    make_work(isolated_runs)
    captured = {}

    def fake_make_comparison(paths_text, progress=None):
        captured["paths"] = paths_text
        return "/tmp/index.html", "<a>link</a>", "page: /tmp/index.html"

    monkeypatch.setattr(webui.tools_tab, "make_comparison", fake_make_comparison)
    result = webui.edit_tab.edit_compare("20260901-120000-source", "/tmp/runs/edit-1")
    source = str((isolated_runs / "20260901-120000-source").resolve())
    assert captured["paths"] == f"{source}\n/tmp/runs/edit-1"
    assert result == ("/tmp/index.html", "<a>link</a>", "page: /tmp/index.html")


def test_make_comparison_builds_a_real_listening_bundle(isolated_runs: Path) -> None:
    sources = []
    for name in ("20260901-120000-a", "20260901-120001-b"):
        d = isolated_runs / name
        d.mkdir()
        (d / "result.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "truncated": False,
                    "sample_rate": 48000,
                    "audio_seconds": 1.0,
                }
            ),
            encoding="utf-8",
        )
        (d / "request.json").write_text(
            json.dumps({"id": name, "style": "test", "lyrics": "la", "cot": "full", "seed": 1}),
            encoding="utf-8",
        )
        (d / "audio.flac").write_bytes(b"fLaC" + b"\x00" * 64)
        sources.append(str(d))

    html_path, link, status = webui.tools_tab.make_comparison("\n".join(sources))
    outdir = Path(html_path).parent
    assert (outdir / "index.html").is_file() and (outdir / "manifest.json").is_file()
    assert (outdir / "case-001").is_dir() and (outdir / "case-002").is_dir()
    assert "gradio_api/file=" in link and "cases" in status


def test_cover_transcribe_cancel_explains_the_stopped_worker(monkeypatch, tmp_path: Path) -> None:
    audio = tmp_path / "ref.wav"
    audio.write_bytes(b"RIFF")

    def fake_transcribe(audio_path, **kwargs):
        raise InterruptedError("Transcription cancelled")

    monkeypatch.setattr(webui.cover_tab.sheetsage_adapter, "transcribe", fake_transcribe)
    yields = list(
        webui.cover_tab.cover_transcribe(
            str(audio), "melody-full", 0, "m", "auto", "auto", "", "", True, False
        )
    )
    status = yields[-1][2]
    assert "Cancelled" in status and "worker was stopped" in status
    assert (
        list(
            webui.cover_tab.cover_transcribe(
                str(audio), "melody-full", 0, "m", "auto", "auto", "", "", False, False
            )
        )[-1][2].count("worker was stopped")
        == 0
    )


def test_sampling_mirror_load_event_returns_one_value_per_output() -> None:
    """Regression: demo.load updated two mirrors with a single return value."""
    pair = webui.cover_tab.sampling_summary_pair(*range(14))
    assert len(pair) == 2 and pair[0] == pair[1] and "ABC" in pair[0]

    demo = webui.build_ui(
        {
            "device": "cpu",
            "dtype": "float32",
            "model": "m-a-p/YuE2-3B",
            "vae": "standard",
            "tab": 0,
            "status": "",
        }
    )
    events = [
        f for f in demo.fns.values() if getattr(f.fn, "__name__", "") == "sampling_summary_pair"
    ]
    assert len(events) == 1
    assert len(events[0].outputs) == 2


def test_baselines_are_not_library_works(isolated_runs: Path) -> None:
    baseline = isolated_runs / "baselines" / "20260901-120000-source-baseline"
    baseline.mkdir(parents=True)
    (baseline / "baseline.json").write_text("{}", encoding="utf-8")
    (baseline / "score.abc").write_text(BASE_ABC, encoding="utf-8")
    make_work(isolated_runs)
    rels = {item["rel"] for item in library.scan(isolated_runs)}
    assert rels == {"20260901-120000-source"}  # no baseline entries
    assert all(
        not rel.startswith("baselines/")
        for rel in (rel for _label, rel in webui.edit_tab.edit_choices()["choices"])
    )


def test_cover_load_fills_from_a_work_and_from_a_transcription(isolated_runs: Path) -> None:
    make_work(isolated_runs)
    abc_update, style_update, lyrics_update, status = webui.cover_tab.cover_load(
        "20260901-120000-source"
    )
    assert abc_update["value"] == BASE_ABC.strip()
    assert style_update["value"].startswith("English") and lyrics_update["value"].startswith(
        "[Verse]"
    )
    assert "Loaded" in status

    d = isolated_runs / "transcriptions" / "20260901-130000-reference"
    d.mkdir(parents=True)
    (d / "result.json").write_text(
        json.dumps({"task": "melody-full", "abc": "X:1"}), encoding="utf-8"
    )
    (d / "score.abc").write_text(CHORD_FREE, encoding="utf-8")
    abc_update, style_update, lyrics_update, status = webui.cover_tab.cover_load(
        "transcriptions/20260901-130000-reference"
    )
    assert abc_update["value"] == CHORD_FREE.strip()
    assert "value" not in style_update and "value" not in lyrics_update  # nothing to copy
    assert "TRANSCRIPTION" in status or "transcription" in status

    with pytest.raises(gr.Error, match="Pick a SOURCE WORK"):
        webui.cover_tab.cover_load("")
    with pytest.raises(gr.Error, match="no ABC"):
        empty = isolated_runs / "20260901-140000-empty"
        empty.mkdir()
        (empty / "result.json").write_text("{}", encoding="utf-8")
        webui.cover_tab.cover_load("20260901-140000-empty")


def test_cover_send_to_edit_hands_over_the_source(isolated_runs: Path) -> None:
    make_work(isolated_runs)
    edited = BASE_ABC.replace('"C"E2G2A2G2E2D2C4', '"C"F2G2A2G2E2D2C4')
    (
        abc_update,
        baseline,
        style_update,
        lyrics_update,
        rel,
        check_state,
        baseline_state,
        info,
        status,
        source_update,
        source_path,
        tab_update,
    ) = webui.cover_tab.cover_send_to_edit(edited, "20260901-120000-source", "jazz", "")
    assert abc_update["value"] == edited.strip()
    assert baseline == BASE_ABC.strip()  # checked against the frozen source
    assert rel == "20260901-120000-source" and check_state == {} and baseline_state is None
    assert style_update["value"] == "jazz"  # COVER wins...
    assert lyrics_update["value"].startswith("[Verse]")  # ...source fills the rest
    assert "FREEZE BASELINE" in status and "FREEZE BASELINE" in info
    assert source_update["value"] == "20260901-120000-source"  # visible dropdown stays in sync
    assert source_path == str((isolated_runs / "20260901-120000-source").resolve())
    assert tab_update["selected"] == "edit"

    with pytest.raises(gr.Error, match="Transcribe or load"):
        webui.cover_tab.cover_send_to_edit("  ", "20260901-120000-source", "", "")
    with pytest.raises(gr.Error, match="LOAD a source work"):
        webui.cover_tab.cover_send_to_edit(BASE_ABC, "", "", "")
    with pytest.raises(gr.Error, match="no longer exists"):
        webui.cover_tab.cover_send_to_edit(BASE_ABC, "does-not-exist", "", "")


def test_cover_choices_lists_works_and_transcriptions(isolated_runs: Path) -> None:
    make_work(isolated_runs)
    d = isolated_runs / "transcriptions" / "20260901-130000-reference"
    d.mkdir(parents=True)
    (d / "result.json").write_text(json.dumps({"task": "melody-full"}), encoding="utf-8")
    (d / "score.abc").write_text(BASE_ABC, encoding="utf-8")
    values = {value for _label, value in webui.cover_tab.cover_choices()["choices"]}
    assert {"20260901-120000-source", "transcriptions/20260901-130000-reference"} <= values


def test_request_texts_requires_explicit_input() -> None:
    with pytest.raises(gr.Error, match="STYLE and LYRICS empty"):
        webui.runtime.request_texts("", "  ")
    with pytest.raises(gr.Error, match="LYRICS empty"):
        webui.runtime.request_texts("pop", "")
    assert webui.runtime.request_texts("  pop ", " la ") == ("pop", "la")
    style, lyrics = webui.runtime.request_texts("", "", fallback=True)
    assert (style, lyrics) == (webui.runtime.EXAMPLE_STYLE, webui.runtime.EXAMPLE_LYRICS)


def test_empty_style_is_refused_on_generate_paths() -> None:
    with pytest.raises(gr.Error, match="STYLE empty"):
        next(webui.cover_tab.cover_generate(*cover_generate_args(style="   ")))
    with pytest.raises(gr.Error, match="STYLE empty"):
        next(webui.edit_tab.edit_generate(*edit_generate_args(style="")))


def test_cover_generate_passes_melody_voices_through(monkeypatch, tmp_path) -> None:
    captured = {}

    def fake_run_generation(pipe, request, outdir, **kwargs):
        captured["abc"] = request.abc
        Path(outdir).mkdir(parents=True, exist_ok=True)
        (Path(outdir) / "audio.flac").write_bytes(b"fLaC")
        return FakeSong(), {"audio_seconds": 1.0, "truncated": False}, 0.5

    monkeypatch.setattr(webui.runtime, "get_pipe", lambda *a, **k: (object(), "note"))
    monkeypatch.setattr(webui.runtime, "run_generation", fake_run_generation)
    list(webui.cover_tab.cover_generate(*cover_generate_args(keep_voice="Vocal")))
    score = abc_tools.parse_abc(captured["abc"])
    assert score.voices["Ins"].notes == []  # instrumental melody silenced
    assert score.voices["Vocal"].notes  # vocal melody kept


def test_cover_generate_instrumental_moves_the_cover_melody(monkeypatch, isolated_runs) -> None:
    """INSTRUMENTAL COVER runs the real score transfer on the cover score (nothing planned),
    then renders the converted score; only the render is faked."""
    instrumental = pytest.importorskip("yue2_groove.instrumental")
    planned = []
    rendered = {}

    def no_plan(*args, **kwargs):  # a cover never plans a new melody
        planned.append(args)
        raise AssertionError("instrumental cover must not plan")

    def fake_run_generation(pipe, request, outdir, **kwargs):
        rendered["request"] = request
        rendered["outdir"] = Path(outdir)
        Path(outdir).mkdir(parents=True, exist_ok=True)
        (Path(outdir) / "audio.flac").write_bytes(b"fLaC")
        return FakeSong(), {"audio_seconds": 2.0, "truncated": False}, 0.5

    monkeypatch.setattr(webui.runtime, "get_pipe", lambda *a, **k: (object(), "note"))
    monkeypatch.setattr(webui.runtime, "run_generation", fake_run_generation)
    monkeypatch.setattr(instrumental.adapter, "plan", no_plan)
    yields = list(
        webui.cover_tab.cover_generate(
            *cover_generate_args(
                as_instrumental=True, style="Jazz trio, female vocals", lyrics="[Verse]"
            )
        )
    )
    assert all(len(chunk) == 12 for chunk in yields)
    status, audio, _abc, _files, *rest = yields[-1]
    request = rendered["request"]
    score = abc_tools.parse_abc(request.abc)
    assert not planned
    sung = abc_tools.parse_abc(BASE_ABC).voices["Vocal"].notes
    assert score.voices["Vocal"].notes == [] and score.voices["Ins"].notes == sung
    assert request.cot == "melody" and '"C"' not in request.abc  # melody task: chord-free
    assert request.lyrics == "[Verse]\n" and "female" not in request.style
    assert request.style.startswith("Instrumental, Jazz trio") and "no vocals" in request.style
    assert status.startswith(
        f"Instrumental: {len(sung)} melody notes moved from Vocal to Ins in your score"
    )
    assert (rendered["outdir"] / "instrumental.json").is_file()
    assert "cover-" in rendered["outdir"].name and audio.endswith("audio.flac")
    assert all(b["interactive"] is True for b in rest[:-1])

    # a full-score task keeps its chords on the (now silent) Vocal line and renders cot=full
    list(
        webui.cover_tab.cover_generate(
            *cover_generate_args(as_instrumental=True, task="full", lyrics="")
        )
    )
    full = abc_tools.parse_abc(rendered["request"].abc)
    assert rendered["request"].cot == "full" and full.voices["Vocal"].chords
    assert full.voices["Vocal"].notes == []


def test_cover_generate_instrumental_refuses_sung_lyrics_and_empty_style(monkeypatch) -> None:
    monkeypatch.setattr(webui.runtime, "get_pipe", lambda *a, **k: pytest.fail("no model"))
    with pytest.raises(gr.Error, match="section tags"):
        next(webui.cover_tab.cover_generate(*cover_generate_args(as_instrumental=True)))
    with pytest.raises(gr.Error, match="STYLE empty"):
        next(
            webui.cover_tab.cover_generate(
                *cover_generate_args(as_instrumental=True, style=" ", lyrics="")
            )
        )


def test_cover_generate_instrumental_reports_a_score_that_cannot_move(monkeypatch) -> None:
    """A cover score with no melody at all cannot become an instrumental: STATUS says why
    and the buttons come back (no silent fallback to a freshly planned song)."""
    monkeypatch.setattr(webui.runtime, "get_pipe", lambda *a, **k: (object(), "note"))
    monkeypatch.setattr(
        webui.runtime, "run_generation", lambda *a, **k: pytest.fail("must not render")
    )
    silent = BASE_ABC.replace('"C"E2G2A2G2E2D2C4|"Am"D2E2G2E2D2C2D4|', "Z2|")
    *_, last = webui.cover_tab.cover_generate(
        *cover_generate_args(as_instrumental=True, lyrics="", abc_text=silent)
    )
    status, *outputs, _run = last
    assert "no sounding notes" in status
    assert all(b["interactive"] is True for b in outputs[3:])


def test_cover_generate_receives_the_instrumental_box_in_signature_order(isolated_runs) -> None:
    import inspect

    demo = webui.build_ui(
        {"device": "cpu", "dtype": "float32", "model": "m", "vae": "standard", "tab": 1}
        | {"status": ""}
    )
    fns = demo.fns.values() if isinstance(demo.fns, dict) else demo.fns
    (wired,) = [f for f in fns if getattr(f, "fn", None) is webui.cover_tab.cover_generate]
    sig = inspect.signature(webui.cover_tab.cover_generate).parameters
    params = [p for p in sig if p != "progress"]
    assert len(wired.inputs) == len(params)
    box = wired.inputs[params.index("as_instrumental")]
    assert box.label == "INSTRUMENTAL COVER" and box.value is False
    assert "NOT guaranteed" in webui.frontend.TIPS["INSTRUMENTAL COVER"]


def make_transcription(root, name: str = "transcriptions/20260901-130000-reference"):
    d = root / name
    d.mkdir(parents=True)
    (d / "result.json").write_text(
        json.dumps({"task": "melody-full", "abc": "X:1"}), encoding="utf-8"
    )
    (d / "score.abc").write_text(BASE_ABC, encoding="utf-8")
    return d


def test_library_flow_back_and_open_last_in_library(isolated_runs: Path) -> None:
    make_work(isolated_runs)
    make_transcription(isolated_runs)

    outs = webui.library_tab.library_open_in_edit("20260901-120000-source")
    assert len(outs) == 12
    assert outs[2]["value"].startswith("X:1")  # EDITED ABC filled
    assert outs[4] == "20260901-120000-source"  # baseline state
    assert outs[9]["value"] == "20260901-120000-source"  # visible dropdown synced
    assert outs[11]["selected"] == "edit"

    outs = webui.library_tab.library_use_in_cover("transcriptions/20260901-130000-reference")
    assert len(outs) == 7 and outs[0]["value"].startswith("X:1")
    assert outs[4]["value"] == "transcriptions/20260901-130000-reference"
    assert outs[6]["selected"] == "cover"

    run = isolated_runs / "20260901-140000-fresh"
    run.mkdir()
    (run / "result.json").write_text(
        json.dumps({"status": "complete", "audio_seconds": 1.0}), encoding="utf-8"
    )
    (run / "audio.flac").write_bytes(b"fLaC")
    outs = webui.library_tab.open_last_in_library(str(run))  # absolute path accepted
    assert len(outs) == 11 and outs[0]["value"] == ["20260901-140000-fresh"]
    assert "bb-player" in outs[1] and outs[8]["selected"] == "library"

    for call in (
        webui.library_tab.library_open_in_edit,
        webui.library_tab.library_use_in_cover,
        webui.library_tab.open_last_in_library,
    ):
        with pytest.raises(gr.Error, match="Pick or generate"):
            call("")
    with pytest.raises(gr.Error, match="outside the runs directory"):
        webui.library_tab.open_last_in_library(str(isolated_runs.parent / "somewhere-else"))


def generate_args(**overrides):
    args = dict(  # noqa: C408 — test fixture builder
        style="English jazz",
        lyrics="[Verse]\nla",
        cot="full",
        seed=1,
        cfg_scale=0,
        abc_text=BASE_ABC,
        out_id="flow-back",
        as_instrumental=False,
        preset="Quick test (~20 s)",
        abc_temp=0.7,
        abc_p=0.9,
        abc_k=30,
        abc_rep=1.005,
        abc_win=100,
        abc_min=32,
        abc_max=256,
        sem_temp=1.0,
        sem_p=0.95,
        sem_k=100,
        sem_rep=1.2,
        sem_win=50,
        sem_min=200,
        sem_max=512,
        device="cpu",
        dtype="float32",
        backend="torch",
        quantization="none",
        offload_ar=False,
        budget=24,
        ode_steps=16,
        vae_core_frames="auto",
        model="m-a-p/YuE2-3B",
        vae_choice="standard",
        vae_custom="",
        revision="",
        vae_revision="",
        offline=False,
    )
    args.update(overrides)
    return [
        args[name]
        for name in (
            "style",
            "lyrics",
            "cot",
            "seed",
            "cfg_scale",
            "abc_text",
            "out_id",
            "as_instrumental",
            "preset",
            "abc_temp",
            "abc_p",
            "abc_k",
            "abc_rep",
            "abc_win",
            "abc_min",
            "abc_max",
            "sem_temp",
            "sem_p",
            "sem_k",
            "sem_rep",
            "sem_win",
            "sem_min",
            "sem_max",
            "device",
            "dtype",
            "backend",
            "quantization",
            "offload_ar",
            "budget",
            "ode_steps",
            "vae_core_frames",
            "model",
            "vae_choice",
            "vae_custom",
            "revision",
            "vae_revision",
            "offline",
        )
    ]


def test_generate_hands_the_run_to_the_flow_back_buttons(monkeypatch, isolated_runs) -> None:
    def fake_run_generation(pipe, request, outdir, **kwargs):
        Path(outdir).mkdir(parents=True, exist_ok=True)
        (Path(outdir) / "audio.flac").write_bytes(b"fLaC")
        return FakeSong(), {"audio_seconds": 1.0, "truncated": False}, 0.5

    monkeypatch.setattr(webui.runtime, "get_pipe", lambda *a, **k: (object(), "note"))
    monkeypatch.setattr(webui.runtime, "run_generation", fake_run_generation)
    yields = list(webui.generate_tab.generate(*generate_args()))
    assert all(len(chunk) == 7 for chunk in yields)  # 7 wired outputs
    audio, abc, _status, _files, run_btn, plan_btn, last_run = yields[-1]
    assert audio.endswith("audio.flac") and abc.startswith("X:1")
    assert Path(last_run, "audio.flac").is_file()
    assert run_btn["interactive"] is True and plan_btn["interactive"] is True


def test_generate_instrumental_runs_the_score_transfer_path(monkeypatch, isolated_runs) -> None:
    seen = {}

    def fake_run_instrumental(pipe, request, outdir, **kwargs):
        seen["request"] = request
        Path(outdir).mkdir(parents=True, exist_ok=True)
        (Path(outdir) / "audio.flac").write_bytes(b"fLaC")
        prepared = SimpleNamespace(
            request=request,
            method="score-transfer",
            record={
                "score_origin": "YuE2",
                "attempts": [{}],
                "transfer": {"vocal_notes_before": 3},
            },
        )
        return FakeSong(), {"audio_seconds": 1.0, "truncated": False}, 0.5, prepared

    monkeypatch.setattr(webui.runtime, "get_pipe", lambda *a, **k: (object(), "note"))
    monkeypatch.setattr(webui.runtime, "run_instrumental", fake_run_instrumental)
    monkeypatch.setattr(webui.runtime, "generation_status", lambda *a, **k: "Done", raising=True)
    args = generate_args(as_instrumental=True, lyrics="[Verse]\n\n[Chorus]", abc_text="")
    _audio, _abc, status, *_ = list(webui.generate_tab.generate(*args))[-1]
    assert status.startswith("Instrumental: 3 melody notes moved")
    assert seen["request"].lyrics == "[Verse]\n\n[Chorus]\n"
    assert seen["request"].abc is None


def test_busy_banner_reflects_the_global_lock() -> None:
    assert webui.frontend.busy_banner() == ""
    webui.runtime.RUNNING.acquire()
    try:
        assert "JOB RUNNING" in webui.frontend.busy_banner()
    finally:
        webui.runtime.RUNNING.release()
    assert webui.frontend.busy_banner() == ""


def test_cover_detect_python_uses_a_documented_location(monkeypatch, tmp_path) -> None:
    fake = tmp_path / "python"
    fake.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.delenv("YUE2_GROOVE_SHEETSAGE_PYTHON", raising=False)
    monkeypatch.setattr(
        webui.cover_tab, "_sheetsage_python_candidates", lambda: [tmp_path / "nope", fake]
    )
    message = webui.cover_tab.cover_detect_python()
    assert str(fake) in message and os.environ["YUE2_GROOVE_SHEETSAGE_PYTHON"] == str(fake)
    monkeypatch.setattr(
        webui.cover_tab, "_sheetsage_python_candidates", lambda: [tmp_path / "nope"]
    )
    assert "No SheetSage2 venv found" in webui.cover_tab.cover_detect_python()


def test_sheetsage_python_candidates_cover_the_windows_layout() -> None:
    """A Windows venv keeps its interpreter at Scripts/python.exe, not bin/python."""
    candidates = webui.cover_tab._sheetsage_python_candidates()
    windows = [p for p in candidates if p.parent.name == "Scripts" and p.name == "python.exe"]
    posix = [p for p in candidates if p.parent.name == "bin" and p.name == "python"]
    assert len(windows) == 2 and len(posix) == 2
    assert any(p.parent.parent.name == ".venv-sheetsage2" for p in windows)


def test_detect_python_finds_the_venv_in_a_real_windows_layout(monkeypatch, tmp_path) -> None:
    """Regression: candidates must anchor at the repo root (Pinokio: app/), not the
    yue2_groove package directory two levels down."""
    app = tmp_path / "app"
    fake_module = app / "yue2_groove" / "webui" / "cover_tab.py"
    fake_module.parent.mkdir(parents=True)
    fake_module.write_text("", encoding="utf-8")
    venv_python = app / ".venv-sheetsage2" / "Scripts" / "python.exe"
    venv_python.parent.mkdir(parents=True)
    venv_python.write_text("", encoding="utf-8")
    monkeypatch.setattr(webui.cover_tab, "__file__", str(fake_module))
    monkeypatch.delenv("YUE2_GROOVE_SHEETSAGE_PYTHON", raising=False)
    message = webui.cover_tab.cover_detect_python()
    expected = str(venv_python.resolve())
    assert expected in message
    assert os.environ["YUE2_GROOVE_SHEETSAGE_PYTHON"] == expected


def test_cover_generate_event_wiring_matches_its_outputs(isolated_runs) -> None:
    demo = webui.build_ui(
        {
            "device": "cpu",
            "dtype": "float32",
            "model": "m-a-p/YuE2-3B",
            "vae": "standard",
            "tab": 1,
            "status": "",
        }
    )
    events = {getattr(f.fn, "__name__", ""): f for f in demo.fns.values()}
    assert len(events["cover_generate"].outputs) == 12  # matches the handler yields
    assert len(events["generate"].outputs) == 7
    assert len(events["edit_generate"].outputs) == 11


def test_buttons_are_wired_to_their_own_handlers(isolated_runs) -> None:
    """Regression: EDIT THIS RUN and GENERATE EDITED must not share a variable/handler.

    A duplicate Python variable silently pointed both wirings at GENERATE EDITED,
    leaving EDIT THIS RUN dead and double-firing the edit handler.
    """
    demo = webui.build_ui(
        {
            "device": "cpu",
            "dtype": "float32",
            "model": "m-a-p/YuE2-3B",
            "vae": "standard",
            "tab": 0,
            "status": "",
        }
    )
    targets: dict[int, list[str]] = {}
    for f in demo.fns.values():
        for target in getattr(f, "targets", None) or []:
            first = target[0] if isinstance(target, (tuple, list)) else target
            component_id = first if isinstance(first, int) else first._id
            targets.setdefault(component_id, []).append(f.api_name or f.fn.__name__)

    def button(label: str):
        return next(c for c in demo.blocks.values() if getattr(c, "value", None) == label)

    assert targets[button("EDIT THIS RUN")._id] == ["library_open_in_edit"]
    assert targets[button("GENERATE EDITED")._id] == ["edit_generate"]


def test_publish_current_returns_band_then_bridge(isolated_runs: Path) -> None:
    """Outputs are [current_band, current_bridge]: a valid path lights the band."""
    make_work(isolated_runs)
    path = str((isolated_runs / "20260901-120000-source").resolve())
    band, bridge = webui.song_view.publish_current(path)
    assert "CURRENT" in band and "<b>source</b>" in band  # the band is the first return value
    assert "value" not in bridge  # bridge untouched on a valid path
    band, bridge = webui.song_view.publish_current(str(isolated_runs / "missing"))
    assert band == "" and bridge["value"] == ""  # stale path clears both


def test_handoffs_set_the_current_work(isolated_runs: Path) -> None:
    """Handoff actions feed the hidden bridge with the absolute run path."""
    make_work(isolated_runs)
    source = str((isolated_runs / "20260901-120000-source").resolve())

    edit_outs = webui.library_tab.library_open_in_edit("20260901-120000-source")
    assert edit_outs[-2] == source and edit_outs[-1]["selected"] == "edit"

    cover_outs = webui.library_tab.library_use_in_cover("20260901-120000-source")
    assert cover_outs[-2] == source and cover_outs[-1]["selected"] == "cover"

    library_outs = webui.library_tab.open_last_in_library("20260901-120000-source")
    assert library_outs[-1] == source and library_outs[-3]["selected"] == "library"

    abc = (isolated_runs / "20260901-120000-source" / "score.abc").read_text(encoding="utf-8")
    send_outs = webui.cover_tab.cover_send_to_edit(abc, "20260901-120000-source", "", "")
    assert send_outs[-2] == source and send_outs[-1]["selected"] == "edit"

    # and the bridge value really lights the band
    band, bridge = webui.song_view.publish_current(send_outs[-2])
    assert "CURRENT" in band and "value" not in bridge
