"""When each lyric line is sung in a finished song, from YuE2's own attention.

YuE2 reads its lyrics while it sings: a few attention heads of the AR model look at the
word being sung.  Re-running the model once over a finished song's own saved tokens
(teacher forcing; nothing is generated) and following those heads gives the time of
every lyric line, with no extra model or download.  It works for any song a run folder
holds, old ones included.

``adapter.lyric_trace`` makes the trace (in PyTorch, for either engine); this module turns a trace
into line times and owns the ``lyrics-timing.json`` file.  Numpy only.

The alignment, in short:

* emission: for every audio frame (25 per second) and every lyric line, the attention
  the heads give to that line's tokens (the same word in another line counts half, so a
  long held note on a word the chorus repeats still points at the right line);
* a monotonic Viterbi path through "singing line j" and "between lines" states, so a
  line starts when its singing starts, not when the previous line ends, and lines the
  model skipped stay unsung;
* runs of identical consecutive lines are aligned as one block and split evenly;
* a line's start moves back to the first clear look at it (the model reads the first
  word, then may hold a long note with little new reading);
* bracketed parts the model never dwells on (stage directions such as "(guitar solo)")
  are dropped from the text, and lines it never sings are not shown.

Measured on 9 songs (en/zh/ja) against Whisper word times: median line-start error
0.34 s, 91% of lines within 1 s, 98% within 2 s.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# (layer, head) pairs of YuE2-3B that follow the sung word (found by probing every head
# of every layer on en/zh/ja songs).
HEADS = ((24, 14), (14, 10), (7, 1), (7, 0))
TOP_K = 4  # lyric tokens kept per head and frame
FPS = 25  # YuE2 semantic tokens per second
FILE = "lyrics-timing.json"
FORMAT = 1

GAP = 0.3  # emission of the "between lines" states
LEAD = 0.1  # shown this much later than the first look (the model reads slightly ahead)
SKIP = 3  # at most this many lines in a row can stay unsung
SHARED_WORD = 0.5  # credit for the same word in another line
REFINE_SECONDS = 4  # how far back a start may move to the first clear look
REFINE_THRESHOLD = 0.6
SUNG_SECONDS = 0.3  # a line or bracketed part needs this much dwell to count as sung

SECTION_TAG = re.compile(r"^\s*\[[^\]]*\]\s*$")
WORD = re.compile(r"[぀-ヿ㐀-鿿가-힯]|[A-Za-z0-9']+")
BRACKET = re.compile(r"[\(（][^\)）]*[\)）]")


@dataclass(frozen=True)
class Trace:
    """What the lyric heads looked at in one song.

    ``text`` is the request text the model read (NFC), ``lyrics_from`` the character
    where its lyrics start, ``token_starts[i]`` the character where lyric token ``i``
    starts, and ``top_index`` / ``top_weight`` (``[len(HEADS), frames, TOP_K]``) the
    lyric tokens each head attended most to at each audio frame, with their weights.
    """

    text: str
    lyrics_from: int
    token_starts: np.ndarray
    top_index: np.ndarray
    top_weight: np.ndarray

    @property
    def frames(self) -> int:
        return int(self.top_index.shape[1])


def _norm(text: str) -> str:
    return " ".join(word.lower() for word in WORD.findall(text))


def lyric_lines(text: str, lyrics_from: int) -> list[dict]:
    """The lyric lines of ``text`` (section tags and blank lines left out), each with its
    character span and the spans of its bracketed parts."""
    lines, at = [], lyrics_from
    for raw in text[lyrics_from:].split("\n"):
        start = at
        at += len(raw) + 1
        if not raw.strip() or SECTION_TAG.match(raw):
            continue
        brackets = [(start + m.start(), start + m.end()) for m in BRACKET.finditer(raw)]
        lines.append({"text": raw.strip(), "a": start, "b": start + len(raw), "brackets": brackets})
    return lines


def _emission(trace: Trace, owner: np.ndarray, count: int) -> np.ndarray:
    """``E[t, j]``: the lyric heads' attention on line ``j`` at frame ``t``."""
    starts = trace.token_starts
    words = []
    for i, a in enumerate(starts):
        b = starts[i + 1] if i + 1 < len(starts) else len(trace.text)
        words.append(_norm(trace.text[a:b]))
    credit = np.zeros((len(starts), count), np.float32)
    owned = np.nonzero(owner >= 0)[0]
    credit[owned, owner[owned]] = 1.0
    by_word: dict[str, list[int]] = {}
    for i, word in enumerate(words):
        # Only words long enough to mean something (or a CJK character).
        if owner[i] >= 0 and (len(word) >= 4 or any("㐀" <= c <= "鿿" for c in word)):
            by_word.setdefault(word, []).append(i)
    for same in by_word.values():
        for i in same:
            for k in same:
                if owner[k] != owner[i]:
                    credit[i, owner[k]] = max(credit[i, owner[k]], SHARED_WORD)
    emission = np.zeros((trace.frames, count), np.float32)
    index = np.clip(trace.top_index.astype(np.int64), 0, len(starts) - 1)
    weight = trace.top_weight.astype(np.float32)
    for head in range(index.shape[0]):
        for k in range(index.shape[2]):
            emission += credit[index[head, :, k]] * weight[head, :, k : k + 1]
    return emission


def _smooth(x: np.ndarray, width: int = 5) -> np.ndarray:
    kernel = np.ones(width, np.float32) / width
    return np.stack([np.convolve(x[:, j], kernel, mode="same") for j in range(x.shape[1])], 1)


def _viterbi(emission: np.ndarray) -> np.ndarray:
    """Best monotonic path. States ``0..M-1`` sing group ``j``; ``M+j`` (``j = 0..M``) is
    the gap before group ``j`` (``M+M``: after the last one)."""
    frames, groups = emission.shape
    sing = np.log(_smooth(emission) + 1e-3)
    gap, move, never = float(np.log(GAP)), 1.0, -1e18
    states = 2 * groups + 1
    score = np.full(states, never)
    reach = min(SKIP + 1, groups)  # a song may begin on any of its first lines
    score[:reach] = sing[0, :reach]
    score[groups : groups + min(SKIP + 1, groups + 1)] = gap
    back = np.zeros((frames, states), np.int32)
    for t in range(1, frames):
        new = np.full(states, never)
        for j in range(groups + 1):
            earlier = [(score[p] - move, p) for p in range(max(0, j - SKIP - 1), j)]
            if j < groups:
                value, came = max([(score[j], j), (score[groups + j], groups + j), *earlier])
                new[j] = value + sing[t, j]
                back[t, j] = came
            value, came = max([(score[groups + j], groups + j), *earlier])
            new[groups + j] = value + gap
            back[t, groups + j] = came
        score = new
    state = int(np.argmax(score))
    path = np.zeros(frames, np.int32)
    for t in range(frames - 1, -1, -1):
        path[t] = state
        state = back[t, state]
    return path


def align(trace: Trace) -> list[dict]:
    """Every lyric line with ``start`` / ``end`` in seconds (None when unsung), the
    ``display`` text (unsung bracketed parts removed) and whether to ``show`` it."""
    lines = lyric_lines(trace.text, trace.lyrics_from)
    if not lines or trace.frames == 0 or len(trace.token_starts) == 0:
        return [_public(line, None, None, False) for line in lines]
    starts = np.asarray(trace.token_starts)
    owner = np.full(len(starts), -1)
    for j, line in enumerate(lines):
        owner[(starts >= line["a"]) & (starts < line["b"])] = j
    emission = _emission(trace, owner, len(lines))
    groups: list[list[int]] = []
    keys: list[str] = []
    for j, line in enumerate(lines):
        key = _norm(line["text"])
        if groups and key and keys[-1] == key:
            groups[-1].append(j)
        else:
            groups.append([j])
            keys.append(key)
    grouped = np.stack([emission[:, members].sum(1) for members in groups], 1)
    path = _viterbi(grouped)
    smooth = _smooth(grouped, 3)
    timing: list[tuple[float | None, float | None, float]] = [(None, None, 0.0)] * len(lines)
    previous_end = 0
    for g, members in enumerate(groups):
        frames = np.nonzero(path == g)[0]
        if not len(frames):
            continue
        first = int(frames[0])
        for t in range(max(previous_end, first - REFINE_SECONDS * FPS), first):
            if smooth[t, g] > REFINE_THRESHOLD and int(np.argmax(smooth[t])) == g:
                first = t
                break
        strong = frames[grouped[frames, g] > 0.5]
        previous_end = int((strong if len(strong) else frames)[-1]) + 1
        a, b, n = first / FPS, (int(frames[-1]) + 1) / FPS, len(members)
        sung = float((grouped[frames, g] > 0.5).sum() / FPS / n)
        for k, j in enumerate(members):
            timing[j] = (a + (b - a) * k / n + LEAD, a + (b - a) * (k + 1) / n + LEAD, sung)
    # Bracketed parts: how long the strongest look of each head stays inside them.
    top = np.clip(trace.top_index[:, :, 0].astype(np.int64), 0, len(starts) - 1)
    looked_at = starts[top][trace.top_weight[:, :, 0].astype(np.float32) > 0.3]
    result = []
    for line, (start, end, sung) in zip(lines, timing, strict=True):
        display = line["text"]
        for a, b in line["brackets"]:
            dwell = float(((looked_at >= a) & (looked_at < b)).sum()) / FPS / len(HEADS)
            if dwell < SUNG_SECONDS:
                display = display.replace(trace.text[a:b], "")
        display = re.sub(r"\s+", " ", display).strip(" ,:;—-")
        shown = bool(display) and start is not None and sung >= SUNG_SECONDS
        result.append(_public(dict(line, text=display or line["text"]), start, end, shown))
    return result


def _public(line: dict, start, end, show: bool) -> dict:
    return {
        "text": line["text"],
        "start": None if start is None else round(float(start), 2),
        "end": None if end is None else round(float(end), 2),
        "show": show,
    }


def save(lines: list[dict], run_dir, *, engine: str) -> Path:
    """Write ``lyrics-timing.json`` into ``run_dir``; returns its path."""
    path = Path(run_dir) / FILE
    data = {"format": FORMAT, "engine": engine, "lines": lines}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
    return path


def load(run_dir) -> list[dict] | None:
    """The saved line times of ``run_dir``, or None when there are none (or an older or
    unreadable format)."""
    try:
        data = json.loads((Path(run_dir) / FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        return None
    lines = data.get("lines")
    return lines if isinstance(lines, list) else None


def compute(pipe, run_dir, *, cancelled=None) -> list[dict]:
    """Time the lyrics of the song in ``run_dir`` with the loaded ``pipe`` and save them.
    A song without lyric lines (an instrumental) gets an empty list."""
    from . import adapter

    trace = adapter.lyric_trace(pipe, run_dir, cancelled=cancelled)
    lines = align(trace)
    save(lines, run_dir, engine=adapter.lyric_trace_engine(pipe))
    return lines
