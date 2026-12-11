"""Instrumental music with YuE2: upstream's score-transfer recipe, made one call.

YuE2 has no "no vocals" switch: the model writes a Vocal line in every score and sings
it.  Upstream's answer is the instrumental workflow of the yue2-music skill (v1.2.0,
multimodal-art-projection/YuE PR #202):

1. YuE2 writes a score (cot=full or melody) from the style and section-only lyrics;
2. every Vocal note moves to the Ins voice (pitch, onset and duration kept exactly),
   Vocal keeps only rests and chords;
3. YuE2 renders that fixed score, with the section tags as the only lyrics and a style
   that says "Instrumental ... no vocals, no singing, no choir, no spoken words".

Step 2 is upstream's own code, vendored byte-identical in ``vendor/instrumental`` (MIT,
see NOTICE).  This module adds what an app needs around it: voice words are taken out
of the style, a score that cannot be converted is planned once more with the next seed,
and if that fails too the song is still made with the plain community recipe (empty
sections, no-vocal hints) instead of failing — the record says which path ran.

Nothing here guarantees a vocal-free result: upstream says so, and issue #208 reports
3 of 10 skill renders still sung.  It makes vocals much rarer; listen before use.

Standard library only, apart from the ``adapter`` calls that plan and render.
"""

from __future__ import annotations

import contextlib
import importlib.util
import re
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

from . import adapter

UPSTREAM = "yue2-music skill v1.2.0 (multimodal-art-projection/YuE@1116bea, PR #202)"
# The skill's planning lyrics: section tags only, never words.
PLAN_LYRICS = "[Intro]\n\n[Verse]\n\n[Chorus]\n\n[Outro]\n"
# What the skill appends to every instrumental style, in this order.
NO_VOICE = ("no vocals", "no singing", "no choir", "no spoken words")
# Style parts that ask for a voice.  Dropped whole (the rest of the style stays as
# written): the community tips and upstream both say a voice named in the style invites one.
VOICE_WORDS = re.compile(
    r"\b(vocals?|vocalists?|voices?|singers?|singing|sung|sings?|choirs?|choral|rap|rapping"
    r"|rappers?|humming|hum|scat|falsetto|a ?cappella|acapella|spoken|lyrics?|duet)\b",
    re.IGNORECASE,
)
# A part that is only a language names the sung language.
LANGUAGES = {
    "english", "chinese", "mandarin", "cantonese", "japanese", "korean", "spanish", "french",
    "german", "italian", "portuguese", "russian",
}  # fmt: skip
SECTION_TAG = re.compile(r"^\[[^\]\n]+\]$")
# The score stage's protocol budget.  A cut-off score cannot be converted, so the plan is
# never run with less (a preview preset lowers it to finish fast); song length stays with
# the semantic budget.
PLAN_MIN_TOKENS = 4096

_VENDOR = Path(__file__).resolve().parent / "vendor" / "instrumental"
_VENDOR_MODULES = ("common", "abc_tools", "compile_score", "instrumentalize")
_LOAD_LOCK = threading.RLock()
_LOADED: dict = {}


@contextlib.contextmanager
def _bare_names():
    """Bind the helpers' bare module names (they import each other as ``abc_tools`` /
    ``common``, also inside a function) for the duration of a load or a call, then put
    ``sys.modules`` back, so nothing else in the process sees a top-level ``common``."""
    with _LOAD_LOCK:
        saved = {name: sys.modules.get(name) for name in _VENDOR_MODULES}
        try:
            for name, module in _LOADED.items():
                sys.modules[name] = module
            yield
        finally:
            for name, previous in saved.items():
                if previous is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous


def _vendored():
    """The skill's helpers, loaded from their files exactly as upstream wrote them; they
    stay registered under ``yue2_groove.vendor.instrumental.*``."""
    with _bare_names():
        if not _LOADED:
            for name in _VENDOR_MODULES:
                qualified = f"yue2_groove.vendor.instrumental.{name}"
                spec = importlib.util.spec_from_file_location(qualified, _VENDOR / f"{name}.py")
                if spec is None or spec.loader is None:
                    raise ImportError(f"vendored instrumental helper missing: {name}.py")
                module = importlib.util.module_from_spec(spec)
                sys.modules[qualified] = module  # dataclasses look their module up by name
                sys.modules[name] = module
                spec.loader.exec_module(module)
                _LOADED[name] = module
        return _LOADED


# ── texts ────────────────────────────────────────────────────────────────────


def _is_voice_part(part: str) -> bool:
    return bool(VOICE_WORDS.search(part)) or part.strip().lower() in LANGUAGES


def instrumental_style(style: str) -> str:
    """The style both stages use: voice parts dropped, then the skill's own rule
    (``Instrumental, `` in front, the four no-voice conditions after, one full stop)."""
    parts = [part.strip() for part in re.split(r"[,\n]", style or "")]
    # a bare "Instrumental" part anywhere is the word the rule puts in front: drop it so
    # the style never says it twice ("Epic, Instrumental" -> "Instrumental, Epic")
    kept = [
        part
        for part in parts
        if part and not _is_voice_part(part) and part.rstrip(".").lower() != "instrumental"
    ]
    text = ", ".join(kept).strip().rstrip(".,")
    if not text:
        text = "Expressive instrumental music"
    if not re.match(r"^instrumental\b", text, re.IGNORECASE):
        text = "Instrumental, " + text
    for condition in NO_VOICE:
        if condition not in text.lower():
            text += ", " + condition
    return text + "."


def planning_lyrics(lyrics: str) -> str:
    """Section tags from *lyrics* (words are never sent), else the skill's default."""
    tags = [line.strip() for line in (lyrics or "").splitlines() if SECTION_TAG.match(line.strip())]
    return "\n\n".join(tags) + "\n" if tags else PLAN_LYRICS


def has_words(lyrics: str) -> bool:
    """True when *lyrics* holds anything besides section tags."""
    return any(
        line.strip() and not SECTION_TAG.match(line.strip()) for line in (lyrics or "").splitlines()
    )


def section_lyrics(abc: str) -> str:
    """The skill's render lyrics: the score's own section labels as tags (``lyric_tags``)."""
    labels = [line[2:] for line in abc.splitlines() if line.startswith("% ")]
    return "\n\n".join("[" + label.title() + "]" for label in labels) + ("\n" if labels else "")


# ── the score ────────────────────────────────────────────────────────────────


def check_score(text: str):
    """The skill's ``validate_score``: what an instrumental render accepts.

    Raises ``ValueError`` naming the problem; returns the parsed score.
    """
    tools = _vendored()
    parse_abc, token = tools["abc_tools"].parse_abc, tools["abc_tools"].TOKEN
    sections = tools["compile_score"].SECTIONS
    if not isinstance(text, str) or not text.strip():
        raise ValueError("the score is empty")
    score = parse_abc(text)
    if score.voices["Vocal"].notes:
        raise ValueError("Vocal still has sounding notes")
    if not score.voices["Ins"].notes:
        raise ValueError("Ins has no sounding notes")
    for _, _, (_, denominator) in score.voices["Ins"].bars:
        if score.unit.denominator % (4 * denominator):
            raise ValueError("L is too coarse for the four-subbeat grid")
    previous = None
    lines = text.splitlines()
    for line in lines:
        if line.startswith("% "):
            label = line[2:]
            if label not in sections or label == previous:
                raise ValueError(f"section label {label!r} is not a native, non-repeated label")
            previous = label
    for index in score.music_lines:
        line = lines[index]
        if re.search(r"Z[234]?\|Z[234]?(?:\||$)", line):
            raise ValueError("adjacent full-bar rests are not compressed")
        for bar in line[:-1].split("|"):
            if re.fullmatch(r"(?:z\d*)+", bar):
                raise ValueError("a full-bar rest is not written as Z")
            for match in token.finditer(bar):
                if match.group("duration") == "1":
                    raise ValueError("an explicit duration 1 is not native notation")
    return score


def convert(abc: str) -> tuple[str, dict]:
    """Move every Vocal note to Ins (upstream ``convert_score``, Vocal priority on
    overlaps, chords kept) and check the result; ``(score, transfer record)``."""
    convert_score = _vendored()["instrumentalize"].convert_score
    with _bare_names():
        converted, transfer = convert_score(abc, overlap="vocal", keep_chords=True)
    check_score(converted)
    return converted, transfer


# ── one instrumental ─────────────────────────────────────────────────────────


@dataclass
class Prepared:
    """What to render, and how it was arrived at."""

    request: object  # the SongRequest to render
    record: dict = field(default_factory=dict)
    plan_abc: str | None = None  # the score YuE2 wrote (or the one given), before transfer
    score: str | None = None  # the score after transfer, None on the fallback path

    @property
    def method(self) -> str:
        return self.record.get("method", "")


def _request(base, **changes):
    fields = {
        "style": base.style,
        "lyrics": base.lyrics,
        "cot": base.cot,
        "seed": base.seed,
        "abc": base.abc,
        "cfg_scale": base.cfg_scale,
        "id": base.id,
    }
    fields.update(changes)
    return adapter.song_request(**fields)


def _render_request(base, style, score, parsed):
    return _request(
        base,
        style=style,
        lyrics=section_lyrics(score),
        abc=score,
        cot="full" if parsed.voices["Vocal"].chords else "melody",
    )


def planning_sampling(abc_sampling):
    """*abc_sampling* with ``max_tokens`` raised to :data:`PLAN_MIN_TOKENS` when lower."""
    if abc_sampling is None or abc_sampling.max_tokens >= PLAN_MIN_TOKENS:
        return abc_sampling
    fields = {name: getattr(abc_sampling, name) for name in adapter.sampling_fields(abc_sampling)}
    fields["max_tokens"] = PLAN_MIN_TOKENS
    return adapter.sampling(**fields)


def prepare(pipe, request, *, abc_sampling, cancelled=None, on_token=None, retries=1):
    """Plan (unless *request* carries a score), transfer the melody and return what to
    render.  ``request.style`` / ``request.lyrics`` are what the user typed; lyrics count
    only for their section tags.  A model score that cannot be converted is planned again
    with the next seed, *retries* times; then the plain recipe is used.  A score the user
    gave is never replaced: if it cannot be converted, ``ValueError`` says why."""
    if request.cot == "off":
        raise ValueError("instrumental needs cot=full or cot=melody (the score carries the melody)")
    style = instrumental_style(request.style)
    record = {
        "upstream": UPSTREAM,
        "style": style,
        "guarantee": "none: vocals are rarer, not impossible; listen before use",
        "attempts": [],
    }
    if request.abc is not None:
        converted, transfer = convert(request.abc)
        parsed = check_score(converted)
        record.update(method="score-transfer", score_origin="provided", transfer=transfer)
        return Prepared(
            _render_request(request, style, converted, parsed), record, request.abc, converted
        )

    plan_lyrics = planning_lyrics(request.lyrics)
    plan_sampling = planning_sampling(abc_sampling)
    if plan_sampling is not abc_sampling:
        record["score_budget"] = f"raised to {PLAN_MIN_TOKENS} tokens: a cut-off score cannot move"
    for attempt in range(1 + max(0, int(retries))):
        seed = (request.seed + attempt) % 2**63
        plan_request = _request(request, style=style, lyrics=plan_lyrics, seed=seed, abc=None)
        plan = adapter.plan(
            pipe, plan_request, abc_sampling=plan_sampling, cancelled=cancelled, on_token=on_token
        )
        score = plan.abc
        timing = getattr(plan, "timing", None) or {}
        spent = {k: timing[k] for k in ("output_tokens", "seconds") if k in timing}
        if plan.truncated or not isinstance(score, str) or not score.strip():
            record["attempts"].append(
                {"seed": seed, "outcome": "unusable", "reason": "the score was cut off or empty"}
                | spent
            )
            continue
        try:
            converted, transfer = convert(score)
            parsed = check_score(converted)
        except (ValueError, KeyError, TypeError) as exc:
            record["attempts"].append(
                {"seed": seed, "outcome": "unusable", "reason": f"{type(exc).__name__}: {exc}"}
                | spent
            )
            continue
        record["attempts"].append({"seed": seed, "outcome": "converted"} | spent)
        record.update(
            method="score-transfer", score_origin="YuE2", plan_seed=seed, transfer=transfer
        )
        render = _render_request(request, style, converted, parsed)
        return Prepared(render, record, score, converted)

    # No usable score: the plain community recipe still gives the user a song.
    record.update(method="fallback", score_origin=None)
    fallback = _request(request, style=style, lyrics=plan_lyrics, cot="full", abc=None)
    return Prepared(fallback, record, None, None)


def save(prepared: Prepared, outdir) -> None:
    """``instrumental.json`` and, on the score path, ``instrumental/plan.abc`` (the score
    before transfer) next to the run's own artifacts."""
    import json

    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    if prepared.plan_abc is not None:
        folder = outdir / "instrumental"
        folder.mkdir(exist_ok=True)
        (folder / "plan.abc").write_bytes(prepared.plan_abc.encode("utf-8"))
    (outdir / "instrumental.json").write_text(
        json.dumps(prepared.record, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


def generate(
    pipe,
    request,
    *,
    abc_sampling,
    semantic_sampling,
    cancelled=None,
    on_token=None,
    on_progress=None,
    retries=1,
):
    """Prepare and render in one call; ``(song, prepared)``."""
    prepared = prepare(
        pipe,
        request,
        abc_sampling=abc_sampling,
        cancelled=cancelled,
        on_token=on_token,
        retries=retries,
    )
    song = adapter.generate(
        pipe,
        prepared.request,
        abc_sampling=abc_sampling,
        semantic_sampling=semantic_sampling,
        cancelled=cancelled,
        on_token=on_token,
        on_progress=on_progress,
    )
    return song, prepared
