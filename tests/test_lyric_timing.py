"""Lyric timing: the alignment (model-free) and the teacher-forced attention pass (a tiny
random YuE2 model, skipped when ``yue2`` is not installed)."""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from yue2_groove import lyric_timing
from yue2_groove.lyric_timing import FPS, HEADS, TOP_K, Trace

HEADER = "instructions\n[Tags]\npop\n[Lyrics]\n"


def make_trace(lyrics: str, schedule: list[tuple[float, float, str | None]], seconds: float):
    """A trace whose heads look at the first token of the line named in ``schedule``
    (``(start, end, line text)``, ``None`` for nobody) between ``start`` and ``end``.
    Tokens are words (and single CJK characters), like the real tokenizer roughly."""
    text = HEADER + lyrics + "\n"
    lyrics_from = len(HEADER)
    starts = []
    for i, ch in enumerate(text):
        if i < lyrics_from or ch in " \n":
            continue
        if i == lyrics_from or text[i - 1] in " \n" or "㐀" <= ch <= "鿿":
            starts.append(i)
    starts = np.asarray(starts, np.int64)
    frames = int(seconds * FPS)
    index = np.zeros((len(HEADS), frames, TOP_K), np.int16)
    weight = np.zeros((len(HEADS), frames, TOP_K), np.float16)
    # Background: weak, spread attention on the first lyric token.
    weight[:, :, 0] = 0.02
    for start, end, line in schedule:
        a, b = int(start * FPS), int(end * FPS)
        if line is None:
            continue
        at = text.index(line, lyrics_from)
        tokens = np.nonzero((starts >= at) & (starts < at + len(line)))[0]
        for t in range(a, b):
            # Walk through the line's tokens while it is sung.
            token = tokens[min(len(tokens) - 1, (t - a) * len(tokens) // max(1, b - a))]
            index[:, t, 0] = token
            weight[:, t, 0] = 0.8
    return Trace(text, lyrics_from, starts, index, weight)


def by_text(lines):
    return {line["text"]: line for line in lines}


def test_lines_start_when_their_singing_starts_after_an_instrumental_gap():
    lyrics = "[Verse]\nfirst line here\nsecond line there\n\n[Chorus]\nthird one comes late"
    trace = make_trace(
        lyrics,
        [
            (2.0, 5.0, "first line here"),
            (5.5, 8.0, "second line there"),
            (8.0, 20.0, None),  # a long solo
            (20.0, 24.0, "third one comes late"),
        ],
        30,
    )
    lines = lyric_timing.align(trace)
    assert [line["text"] for line in lines] == [
        "first line here",
        "second line there",
        "third one comes late",
    ]
    assert all(line["show"] for line in lines)
    for line, expected in zip(lines, (2.0, 5.5, 20.0), strict=True):
        assert abs(line["start"] - expected) <= 0.5, line
    assert lines[1]["end"] <= 9.0  # the solo does not belong to the second line


def test_identical_repeated_lines_share_their_block():
    lyrics = "[Chorus]\nhey hey\nhey hey\nhey hey\ngoodbye now"
    trace = make_trace(lyrics, [(1.0, 7.0, "hey hey"), (8.0, 11.0, "goodbye now")], 14)
    lines = lyric_timing.align(trace)
    assert [line["show"] for line in lines] == [True] * 4
    starts = [line["start"] for line in lines]
    assert starts == sorted(starts)
    assert abs(starts[0] - 1.0) <= 0.5 and abs(starts[3] - 8.0) <= 0.5
    assert 2.0 <= starts[1] <= 4.0 and 4.0 <= starts[2] <= 6.0


def test_unsung_stage_directions_disappear_but_sung_brackets_stay():
    lyrics = "[Verse]\n(Guitar solo)\nhold me (hold me) tight\nlast line (whispered)"
    trace = make_trace(
        lyrics,
        [(1.0, 4.0, "hold me (hold me) tight"), (5.0, 8.0, "last line")],
        10,
    )
    lines = lyric_timing.align(trace)
    shown = [line for line in lines if line["show"]]
    assert [line["text"] for line in shown] == ["hold me (hold me) tight", "last line"]
    assert by_text(lines)["(Guitar solo)"]["show"] is False


def test_chinese_lines_and_section_tags():
    lyrics = "[Verse]\n你我之间\n[Chorus]\n风吹过"
    trace = make_trace(lyrics, [(1.0, 4.0, "你我之间"), (6.0, 9.0, "风吹过")], 11)
    lines = lyric_timing.align(trace)
    assert [(line["text"], line["show"]) for line in lines] == [
        ("你我之间", True),
        ("风吹过", True),
    ]
    assert abs(lines[1]["start"] - 6.0) <= 0.5


def test_no_lyrics_gives_no_lines():
    trace = make_trace("[Intro]\n[Outro]", [], 5)
    assert lyric_timing.align(trace) == []


def test_save_and_load_round_trip(tmp_path):
    lines = [{"text": "a", "start": 1.0, "end": 2.0, "show": True}]
    path = lyric_timing.save(lines, tmp_path, engine="torch")
    assert path.name == "lyrics-timing.json"
    assert json.loads(path.read_text())["engine"] == "torch"
    assert lyric_timing.load(tmp_path) == lines
    path.write_text(json.dumps({"format": 99, "lines": []}))
    assert lyric_timing.load(tmp_path) is None
    assert lyric_timing.load(tmp_path / "missing") is None


# ── the attention pass ───────────────────────────────────────────────────────


@pytest.fixture
def tiny_model():
    pytest.importorskip("yue2")
    import torch
    from yue2.modeling_yue2 import YuE2Config, YuE2ForCausalLM

    torch.manual_seed(3)
    config = YuE2Config(
        hidden_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        max_latent_frames=64,
    )
    return YuE2ForCausalLM(config).eval()


def reference_attention(model, ids, heads):
    """Full attention probabilities of ``heads`` through the model's own layers."""
    import torch

    backbone = model.model
    probs = {}
    with torch.inference_mode():
        x = backbone.embed_tokens(torch.tensor([ids]))
        cos, sin = backbone.rotary_emb(torch.arange(len(ids))[None])
        for number, layer in enumerate(backbone.layers):
            q, k, _ = layer.self_attn.project_qkv(layer.input_layernorm(x), cos, sin)
            k = k.repeat_interleave(layer.self_attn.num_kv_groups, dim=2)
            for layer_head in heads:
                if layer_head[0] == number:
                    head = layer_head[1]
                    scores = q[0, :, head].float() @ k[0, :, head].float().T
                    scores /= model.config.head_dim**0.5
                    mask = torch.ones(len(ids), len(ids), dtype=torch.bool).triu(1)
                    probs[layer_head] = torch.softmax(scores.masked_fill(mask, -1e30), -1)
            x = layer(x, cos, sin, None, layer_idx=number)  # the model's own AR forward
    return probs


def test_attention_pass_matches_the_model_in_any_chunk_size(tiny_model, monkeypatch):
    from yue2_groove import adapter

    ids = [151643] + list(range(100, 140)) + [151853 + c for c in range(60)]
    span, audio_from, heads = (5, 30), 41, ((2, 3), (0, 1))
    reference = reference_attention(tiny_model, ids, heads)
    results = []
    for rows in (7, 512):
        monkeypatch.setattr(adapter, "LYRIC_QUERY_ROWS", rows)
        results.append(adapter.lyric_attention(tiny_model, ids, span, audio_from, heads, 4))
    np.testing.assert_array_equal(results[0][0], results[1][0])
    np.testing.assert_allclose(results[0][1], results[1][1], atol=1e-3)
    index, weight = results[1]
    assert index.shape == (2, 60, 4)
    for n, layer_head in enumerate(heads):
        expected = reference[layer_head][audio_from:, span[0] : span[1]]
        top = expected.topk(4, dim=-1)
        np.testing.assert_allclose(weight[n], top.values.numpy(), atol=2e-3)
        # Same tokens, except where two weights tie within rounding.
        picked = np.take_along_axis(expected.numpy(), index[n].astype(np.int64), -1)
        np.testing.assert_allclose(picked, top.values.numpy(), atol=2e-3)


def test_attention_pass_stops_when_cancelled(tiny_model):
    from yue2_groove import adapter

    ids = [151643] + list(range(100, 120)) + [151853 + c for c in range(10)]
    with pytest.raises(InterruptedError):
        adapter.lyric_attention(tiny_model, ids, (2, 10), 21, ((1, 0),), 4, lambda: True)


class CharTokenizer:
    """One token per character, with tiktoken's byte lookup, like upstream's ``_enc``."""

    def __init__(self):
        self.ids: dict[str, int] = {}
        self._enc = self

    def encode(self, text):
        return [self.ids.setdefault(ch, 1000 + len(self.ids)) for ch in text]

    def decode_single_token_bytes(self, token):
        return next(ch for ch, i in self.ids.items() if i == token).encode("utf-8")


def test_lyric_trace_reads_a_run_folder_and_compute_saves_lines(tiny_model, tmp_path):
    from yue2.protocol import ABC_END, ABC_START, EOD, MUSIC_START, SongRequest

    from yue2_groove import adapter

    request = SongRequest(style="pop", lyrics="[Verse]\nla la 你好\nsecond line", cot="full")
    tokenizer = CharTokenizer()
    prefix = [EOD, *tokenizer.encode(request.text()), ABC_START, 500, 501, ABC_END, MUSIC_START]
    (tmp_path / "request.json").write_text(json.dumps(request.to_dict()))
    np.save(tmp_path / "prefix.npy", np.asarray(prefix, np.int32))
    np.save(tmp_path / "semantic.npy", np.arange(40, dtype=np.int32))

    class Pipe:
        def __init__(self):
            self.tokenizer = tokenizer

        def _load_model(self):
            return tiny_model

    heads = ((2, 3), (1, 0), (0, 1), (0, 0))
    original = lyric_timing.HEADS
    lyric_timing.HEADS = heads
    try:
        trace = adapter.lyric_trace(Pipe(), tmp_path)
        lines = lyric_timing.compute(Pipe(), tmp_path)
    finally:
        lyric_timing.HEADS = original
    lyrics_text = request.text()[trace.lyrics_from :]
    assert lyrics_text.startswith("[Verse]\nla la")
    assert len(trace.token_starts) == len(lyrics_text)  # one token per character
    assert trace.top_index.shape == (4, 40, TOP_K)
    assert int(trace.top_index.max()) < len(trace.token_starts)
    assert [line["text"] for line in lines] == ["la la 你好", "second line"]
    assert lyric_timing.load(tmp_path) == lines


def write_gguf(model, path):
    """``model`` as a backbone GGUF yue2.cpp loads: the checkpoint's tensor names and its
    config JSON, as the converter writes them (float32 here; no tokenizer, ``yue-attend``
    reads ids)."""
    gguf = pytest.importorskip("gguf")

    writer = gguf.GGUFWriter(str(path), "yue2")
    writer.add_string("yue2.config_json", json.dumps(model.config.to_dict()))
    for name, tensor in model.state_dict().items():
        if not name.endswith("latent_pos_embed.pe"):  # rebuilt at load, never stored
            writer.add_tensor(name, tensor.detach().float().numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def yue_attend_pipe(backbone, tmp_path):
    """A ``GgufPipeline`` around ``backbone``, or a skip when no ``yue-attend`` is installed
    (``YUE2_GROOVE_YUE2CPP``; the yue2.cpp workflow runs these tests on its fresh build)."""
    from yue2_groove import gguf_engine

    directory = gguf_engine.binary_dir()
    if directory is None or gguf_engine._binary(directory, "yue-attend") is None:
        pytest.skip("no yue-attend (yue2.cpp with GROOVE's patches) installed")
    pipe = object.__new__(gguf_engine.GgufPipeline)
    pipe.backbone, pipe.model_dir, pipe.device = backbone, tmp_path, "gguf"
    return pipe


def test_yue_attend_matches_the_attention_pass(tiny_model, tmp_path):
    from yue2_groove import adapter

    write_gguf(tiny_model, tmp_path / "backbone.gguf")
    pipe = yue_attend_pipe(tmp_path / "backbone.gguf", tmp_path)
    ids = [151643] + list(range(100, 140)) + [151853 + c for c in range(60)]
    span, audio_from, heads = (5, 30), 41, ((2, 3), (0, 1), (1, 0))
    want = adapter.lyric_attention(tiny_model, ids, span, audio_from, heads, 4)
    index, weight = pipe.lyric_attention(ids, span, audio_from, heads, 4)
    assert index.dtype == np.int16 and weight.dtype == np.float16
    assert index.shape == weight.shape == (3, 60, 4)
    # identical on the CPU; a GPU's half-precision cache may swap two near-equal weights
    assert (index == want[0]).mean() >= 0.98
    np.testing.assert_allclose(weight, want[1], atol=2e-3)
    assert pipe.device != "gguf"  # the backend read off the child's log, like a generation's


def test_yue_attend_with_lyrics_longer_than_one_chunk(tiny_model, tmp_path):
    # yue-attend reads 512 query rows at a time: here the lyrics end past the first chunk
    # (and past its 256-padded window), like any song with long lyrics
    from yue2_groove import adapter

    write_gguf(tiny_model, tmp_path / "backbone.gguf")
    pipe = yue_attend_pipe(tmp_path / "backbone.gguf", tmp_path)
    ids = [151643] + [100 + i % 900 for i in range(700)] + [151853 + c for c in range(40)]
    span, audio_from, heads = (5, 690), 701, ((2, 3), (0, 1))
    want = adapter.lyric_attention(tiny_model, ids, span, audio_from, heads, 4)
    index, weight = pipe.lyric_attention(ids, span, audio_from, heads, 4)
    assert index.shape == (2, 40, 4)
    assert (index == want[0]).mean() >= 0.98
    np.testing.assert_allclose(weight, want[1], atol=2e-3)


def test_yue_attend_reports_a_span_narrower_than_top_k(tiny_model, tmp_path):
    write_gguf(tiny_model, tmp_path / "backbone.gguf")
    pipe = yue_attend_pipe(tmp_path / "backbone.gguf", tmp_path)
    ids = [151643] + list(range(100, 110)) + [151853 + c for c in range(5)]
    index, weight = pipe.lyric_attention(ids, (3, 5), 11, ((1, 0),), 4)
    assert index.shape == (1, 5, 4)
    assert set(np.unique(index[..., :2])) <= {0, 1}
    assert not index[..., 2:].any() and not weight[..., 2:].any()
    np.testing.assert_allclose(weight[..., 0] >= weight[..., 1], True)


def test_yue_attend_stops_when_cancelled(tiny_model, tmp_path):
    write_gguf(tiny_model, tmp_path / "backbone.gguf")
    pipe = yue_attend_pipe(tmp_path / "backbone.gguf", tmp_path)
    ids = [151643] + list(range(100, 120)) + [151853 + c for c in range(10)]
    with pytest.raises(InterruptedError):
        pipe.lyric_attention(ids, (2, 10), 21, ((1, 0),), 4, lambda: True)
    assert not list((tmp_path / ".work").iterdir())  # its scratch folder is gone


def test_lyric_trace_with_the_gguf_engine_needs_no_torch(tmp_path, monkeypatch):
    pytest.importorskip("yue2")
    from yue2.protocol import ABC_END, ABC_START, CODEC_OFFSET, EOD, MUSIC_START, SongRequest

    from yue2_groove import adapter, gguf_engine, lyric_timing

    request = SongRequest(style="pop", lyrics="[Verse]\nla la\nsecond line", cot="full")
    tokenizer = CharTokenizer()
    prefix = [EOD, *tokenizer.encode(request.text()), ABC_START, 500, 501, ABC_END, MUSIC_START]
    (tmp_path / "request.json").write_text(json.dumps(request.to_dict()))
    np.save(tmp_path / "prefix.npy", np.asarray(prefix, np.int32))
    np.save(tmp_path / "semantic.npy", np.arange(40, dtype=np.int32))
    monkeypatch.setattr(adapter, "text_tokenizer", lambda model_dir: tokenizer)
    heads = ((2, 3), (1, 0), (0, 1), (0, 0))
    monkeypatch.setattr(lyric_timing, "HEADS", heads)
    calls = []

    class Pipe(gguf_engine.GgufPipeline):
        def __init__(self):  # what lyric_trace needs, nothing loaded
            self.model_dir = tmp_path

        def lyric_attention(self, ids, span, audio_from, heads, top_k, cancelled=None):
            calls.append((ids, span, audio_from, heads, top_k))
            frames = len(ids) - audio_from
            index = np.zeros((len(heads), frames, top_k), np.int16)
            index[:, 20:, 0] = len("[Verse]\nla la\n")  # "second line" from frame 20 on
            weight = np.zeros_like(index, np.float16)
            weight[..., 0] = 0.8
            return index, weight

    monkeypatch.setitem(sys.modules, "torch", None)  # what a missing torch looks like
    lines = lyric_timing.compute(Pipe(), tmp_path)

    lyrics_from = request.text().index("[Lyrics]\n") + len("[Lyrics]\n")
    ((ids, span, audio_from, got_heads, top_k),) = calls
    assert ids == prefix + [CODEC_OFFSET + t for t in range(40)]
    assert span == (1 + lyrics_from, 1 + len(request.text()))  # a token per character, after EOD
    assert (audio_from, got_heads, top_k) == (len(prefix), heads, lyric_timing.TOP_K)
    assert [line["text"] for line in lines] == ["la la", "second line"]
    assert adapter.lyric_trace_engine(Pipe()) == "gguf"
    assert json.loads((tmp_path / lyric_timing.FILE).read_text())["engine"] == "gguf"
