"""The only module that imports ``yue2``.

Everything the UI needs from the upstream package goes through here, so an upstream
change shows up in exactly one file (and in ``tests/test_contract.py``, which asserts
the signatures this module relies on).

Fine-grained NAR/VAE progress: upstream YuE2 exposes ``on_token`` for the AR stages but,
as of ``yue2-v0.1.6``, no callback for the ODE steps / VAE chunks.  A pull request
adding an optional ``on_progress`` keyword is open; ``generate()``/``decode()`` use that
keyword when the installed pipeline has it and otherwise wrap the two upstream functions
that report progress internally (``yue2.nar.synthesize`` and
``YuE2VAE.decode_tiled``).  If neither works, generation still runs — the UI just
shows stage-level progress for those phases.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import sys
import threading
from collections.abc import Callable
from pathlib import Path

from . import gguf_engine

INSTALL_HINT = (
    "The `yue2` package is not installed in this environment. Install YuE2 first, e.g.\n"
    "    uv pip install /path/to/YuE   (a clone of https://github.com/multimodal-art-projection/YuE)\n"
    "then install yue2-groove into the same virtual environment (see README)."
)

_PATCH_LOCK = threading.Lock()

StageProgress = Callable[[str, int, int], None]  # (stage, completed, total)


def _require():
    try:
        import yue2  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(INSTALL_HINT) from exc


def yue2_version() -> str:
    try:
        from importlib.metadata import version

        return version("yue2-infer")
    except Exception:  # noqa: BLE001
        return "unknown"


def cuda_flash_attention_usable(device=None) -> bool:
    """True when upstream's CUDA-graph decoder can run its FlashAttention kernel here.

    ``yue2.cuda_graph.GraphAR`` (yue2-v0.1.6) selects FlashAttention whenever the ATen op
    is registered — which is every CUDA build, including builds compiled without it (the
    Windows wheels, ROCm), where the first decode step raises ``USE_FLASH_ATTENTION was not
    enabled for build``, and Turing GPUs (sm_75), where the kernel itself refuses to run.
    This asks torch about both conditions so the UI can route such hosts to upstream's
    eager decoder instead.  A torch too old to answer is assumed capable (prior behaviour).
    Temporary until upstream asks torch itself (PR #166); ``tests/test_contract.py`` says when.
    """
    import torch

    if not torch.cuda.is_available():
        return False
    built = getattr(torch.backends.cuda, "is_flash_attention_available", None)
    if built is not None and not built():
        return False
    try:
        major, _minor = torch.cuda.get_device_capability(device)
    except Exception:  # noqa: BLE001 — unknown device: leave the decision to upstream
        return True
    return major >= 8


# ── protocol objects ─────────────────────────────────────────────────────────


def sampling(**fields):
    _require()
    from yue2.protocol import Sampling

    return Sampling(**fields)


def sampling_fields(value) -> tuple[str, ...]:
    return tuple(value.__dataclass_fields__)


def generation_config(*, ode_steps: int):
    _require()
    from yue2.protocol import GenerationConfig

    return GenerationConfig(ode_steps=int(ode_steps))


def song_request(**fields):
    _require()
    from yue2.protocol import SongRequest

    return SongRequest(**fields)


def resolve_model(model, *, revision=None, local_files_only=False):
    _require()
    from yue2.storage import resolve_model as _resolve

    return _resolve(model, revision=revision, local_files_only=local_files_only)


def identity(value) -> str:
    _require()
    from yue2.storage import identity as _identity

    return _identity(value)


def collect_hashes(directory):
    _require()
    from yue2.storage import collect_hashes as _collect

    return _collect(directory)


# ── the text protocol, for engines that do not run upstream's pipeline ───────
# The GGUF engine (yue2_groove.gguf_engine) samples in a child process but records its
# runs in upstream's layout; these give it upstream's own tokenizer, prefix rule and plan
# object so a GGUF run's prefix.npy / abc_tokens.npy / plan.json are what upstream writes.


def text_tokenizer(model_dir):
    """Upstream's frozen BPE (``qwen.tiktoken`` in the checkpoint directory)."""
    _require()
    from yue2.tokenization_yue2 import YuE2TextTokenizer

    return YuE2TextTokenizer(Path(model_dir) / "qwen.tiktoken")


def token_prefixes(request, tokenizer, abc_ids=None):
    _require()
    from yue2.protocol import token_prefixes as _prefixes

    return _prefixes(request, tokenizer, abc_ids)


def protocol_ids() -> dict[str, int]:
    """The special ids a prefix / semantic sequence is made of, by upstream's names."""
    _require()
    from yue2.protocol import ABC_END, ABC_START, CODEC_OFFSET, MUSIC_END, MUSIC_START

    return {
        "ABC_START": int(ABC_START),
        "ABC_END": int(ABC_END),
        "MUSIC_START": int(MUSIC_START),
        "MUSIC_END": int(MUSIC_END),
        "CODEC_OFFSET": int(CODEC_OFFSET),
    }


def symbolic_plan(request, abc, abc_ids, prefix, timing, truncated):
    """Upstream's ``SymbolicPlan``; without PyTorch, a :class:`TextPlan` that saves the same files.

    ``yue2.pipeline`` imports torch at module level, and the GGUF engine needs nothing else
    from it, so an install that runs only the GGUF engine (an app shipping yue2.cpp alone)
    can leave PyTorch out.  ``tests/test_contract.py`` checks the two write identical bytes.
    """
    _require()
    fields = (request, abc, list(abc_ids), list(prefix), dict(timing), bool(truncated))
    try:
        from yue2.pipeline import SymbolicPlan
    except ImportError as exc:
        if exc.name != "torch" and not str(exc).startswith("import of torch"):
            raise
        return TextPlan(*fields)
    return SymbolicPlan(*fields)


class TextPlan:
    """What a GGUF run records of its plan, for installs without PyTorch.

    The fields and ``save`` are those of upstream's ``yue2.pipeline.SymbolicPlan``
    (yue2-v0.1.6): the same five files with the same bytes, so ``SymbolicPlan.load`` reads
    them back wherever PyTorch is installed.  Upstream writes them through ``yue2.storage``,
    which needs no torch, so the JSON and hashes come from the same code.
    """

    __slots__ = ("abc", "abc_ids", "prefix", "request", "timing", "truncated")

    def __init__(self, request, abc, abc_ids, prefix, timing=None, truncated=False):
        self.request, self.abc = request, abc
        self.abc_ids, self.prefix = list(abc_ids), list(prefix)
        self.timing, self.truncated = dict(timing or {}), bool(truncated)

    def save(self, directory) -> None:
        import numpy as np
        from yue2.storage import sha256_file, write_json

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if self.abc is not None:
            (directory / "score.abc").write_bytes(self.abc.encode("utf-8"))
        np.save(directory / "abc_tokens.npy", np.asarray(self.abc_ids, dtype=np.int32))
        np.save(directory / "prefix.npy", np.asarray(self.prefix, dtype=np.int32))
        write_json(
            directory / "plan.json",
            {
                "request": self.request.to_dict(),
                "timing": self.timing,
                "truncated": self.truncated,
                "prefix": self.prefix,
                "abc_ids": self.abc_ids,
                "abc": self.abc,
            },
        )
        names = ["plan.json", "abc_tokens.npy", "prefix.npy"] + (
            ["score.abc"] if self.abc is not None else []
        )
        write_json(
            directory / "plan_manifest.json",
            {name: sha256_file(directory / name) for name in names},
        )


# ── pipeline lifecycle ───────────────────────────────────────────────────────


def load_pipeline(
    model,
    *,
    vae,
    device,
    dtype,
    backend,
    quantization,
    offload_ar,
    memory_budget_gib,
    ode_steps,
    vae_core_frames,
    revision,
    vae_revision,
    local_files_only,
):
    """Load the pipeline and its weights; returns ``(pipe, dtype_actually_loaded)``.

    ``dtype`` is ``"bfloat16"`` (upstream's checkpoint dtype) or ``"float32"``.  Upstream
    always loads bf16; an explicit float32 is applied by casting the loaded model, which
    is the one place this package touches a private pipeline attribute.
    """
    _require()
    import torch
    from yue2 import YuE2Pipeline

    pipe = YuE2Pipeline.from_pretrained(
        model,
        vae=vae,
        revision=revision or None,
        vae_revision=vae_revision or None,
        device=device,
        memory_budget_gib=float(memory_budget_gib),
        backend=backend,
        quantization=quantization,
        offload_ar=bool(offload_ar),
        vae_core_frames=vae_core_frames,
        generation_config=generation_config(ode_steps=ode_steps),
        local_files_only=bool(local_files_only),
        progress=False,
    )
    pipe._load_model()
    if dtype == "float32" and next(pipe._model.parameters()).dtype != torch.float32:
        pipe._model.float()
    return pipe, model_dtype(pipe)


def model_dtype(pipe) -> str:
    if isinstance(pipe, gguf_engine.GgufPipeline):
        return pipe.dtype_label
    model = getattr(pipe, "_model", None)
    if model is None:
        return "unloaded"
    return str(next(model.parameters()).dtype).replace("torch.", "")


def close_pipeline(pipe) -> None:
    pipe.close()


# ── generation ───────────────────────────────────────────────────────────────


def supports_on_progress(pipe) -> bool:
    """True when the installed pipeline accepts ``on_progress`` on ``__call__``."""
    try:
        return "on_progress" in inspect.signature(type(pipe).__call__).parameters
    except (TypeError, ValueError):
        return False


@contextlib.contextmanager
def _acoustic_progress(on_progress: StageProgress | None):
    """Report NAR/VAE progress through the upstream internals when the pipeline
    predates the ``on_progress`` keyword.  Process-wide and therefore serialized."""
    if on_progress is None:
        yield
        return
    report = on_progress  # the inner wrappers shadow the name `on_progress`
    try:
        import yue2.nar as nar
        from yue2.modeling_vae import YuE2VAE

        original_synthesize, original_tiled = nar.synthesize, YuE2VAE.decode_tiled
    except (ImportError, AttributeError):
        yield  # upstream moved things: degrade to stage-level progress
        return

    def synthesize(*args, on_progress=None, **kwargs):
        def chained(done, total):
            if on_progress is not None:
                on_progress(done, total)
            report("nar", done, total)

        return original_synthesize(*args, on_progress=chained, **kwargs)

    def decode_tiled(self, *args, on_progress=None, **kwargs):
        def chained(done, total):
            if on_progress is not None:
                on_progress(done, total)
            report("vae", done, total)

        return original_tiled(self, *args, on_progress=chained, **kwargs)

    with _PATCH_LOCK:
        nar.synthesize, YuE2VAE.decode_tiled = synthesize, decode_tiled
        try:
            yield
        finally:
            nar.synthesize, YuE2VAE.decode_tiled = original_synthesize, original_tiled


def generate(
    pipe,
    request,
    *,
    abc_sampling,
    semantic_sampling,
    cancelled=None,
    on_token=None,
    on_progress: StageProgress | None = None,
):
    """Full song generation; ``on_progress(stage, done, total)`` with stage nar/vae."""
    if isinstance(pipe, gguf_engine.GgufPipeline):
        return pipe.generate(
            request,
            abc_sampling=abc_sampling,
            semantic_sampling=semantic_sampling,
            cancelled=cancelled,
            on_token=on_token,
            on_progress=on_progress,
        )
    kwargs = {
        "style": request.style,
        "lyrics": request.lyrics,
        "cot": request.cot,
        "seed": request.seed,
        "abc": request.abc,
        "cfg_scale": request.cfg_scale,
        "id": request.id,
        "abc_sampling": abc_sampling,
        "semantic_sampling": semantic_sampling,
        "cancelled": cancelled,
        "on_token": on_token,
    }
    if on_progress is not None and supports_on_progress(pipe):
        return pipe(on_progress=on_progress, **kwargs)
    with _acoustic_progress(on_progress):
        return pipe(**kwargs)


def plan(pipe, request, *, abc_sampling, cancelled=None, on_token=None):
    """The score stage only; ``on_token(phase, token, count=)`` as in :func:`generate`."""
    if isinstance(pipe, gguf_engine.GgufPipeline):
        return pipe.plan(request, abc_sampling=abc_sampling, cancelled=cancelled, on_token=on_token)
    return pipe.plan(
        request=request, abc_sampling=abc_sampling, cancelled=cancelled, on_token=on_token
    )


def decode(pipe, latents, *, full=False, vae=None, on_progress=None):
    """Decode ``[T,64]`` latents; ``on_progress(done, total)`` counts VAE chunks."""
    if isinstance(pipe, gguf_engine.GgufPipeline):
        return pipe.decode(latents, full=full, vae=vae, on_progress=on_progress)
    try:
        native = "on_progress" in inspect.signature(type(pipe).decode).parameters
    except (TypeError, ValueError):
        native = False
    if on_progress is not None and native:
        return pipe.decode(latents, full=full, vae=vae, on_progress=on_progress)
    staged = (lambda stage, done, total: on_progress(done, total)) if on_progress else None
    with _acoustic_progress(staged):
        audio = pipe.decode(latents, full=full, vae=vae)
    if on_progress is not None and full:
        on_progress(1, 1)
    return audio


def doctor_command(
    model, vae, *, revision="", vae_revision="", offline=False, verify=False
) -> list[str]:
    """argv for upstream's environment check (``yue2 doctor``)."""
    cmd = [sys.executable, "-m", "yue2.cli", "doctor", "--model", str(model), "--vae", str(vae)]
    if revision:
        cmd += ["--revision", revision]
    if vae_revision:
        cmd += ["--vae-revision", vae_revision]
    if offline:
        cmd += ["--offline"]
    if verify:
        cmd += ["--verify-hashes"]
    return cmd


# ── lyric timing (see lyric_timing.py) ───────────────────────────────────────

LYRIC_QUERY_ROWS = 512  # audio frames per attention chunk: bounds the extra memory


def lyric_trace_engine(pipe) -> str:
    """The engine name ``lyric_trace`` records for ``pipe``."""
    return "gguf" if isinstance(pipe, gguf_engine.GgufPipeline) else "torch"


def lyric_trace(pipe, run_dir, *, cancelled=None):
    """What YuE2's lyric heads looked at while it sang the song saved in ``run_dir``
    (``request.json``, ``prefix.npy``, ``semantic.npy``): one teacher-forced pass of the
    AR model over the song's own tokens.  Returns a ``lyric_timing.Trace``.

    With the GGUF engine the pass runs in PyTorch on the AR layers read back from the
    engine's own backbone file (:func:`gguf_lyric_model`): yue2.cpp cannot report attention,
    and the PyTorch checkpoint need not be on disk."""
    import json
    import unicodedata

    import numpy as np

    from . import lyric_timing

    gguf = isinstance(pipe, gguf_engine.GgufPipeline)
    _require()
    from yue2.protocol import ABC_START, CODEC_OFFSET

    run = Path(run_dir)
    tokenizer = text_tokenizer(pipe.model_dir) if gguf else pipe.tokenizer
    request = song_request(**json.loads((run / "request.json").read_text(encoding="utf-8")))
    prefix = [int(t) for t in np.load(run / "prefix.npy")]
    semantic = [int(t) for t in np.load(run / "semantic.npy")]
    text = unicodedata.normalize("NFC", request.text())
    lyrics_from = text.index("[Lyrics]\n") + len("[Lyrics]\n")
    text_ids = prefix[1 : prefix.index(ABC_START)]
    starts = _token_char_starts(tokenizer, text_ids, text)
    lyric = [i for i, start in enumerate(starts) if start >= lyrics_from]
    empty = np.zeros((len(lyric_timing.HEADS), len(semantic), lyric_timing.TOP_K))
    if not lyric or not semantic:
        token_starts = np.asarray([starts[i] for i in lyric], np.int64)
        return lyric_timing.Trace(
            text, lyrics_from, token_starts, empty.astype(np.int16), empty.astype(np.float16)
        )
    span = (1 + lyric[0], 1 + lyric[-1] + 1)  # positions in the sequence (after EOD)
    ids = prefix + [CODEC_OFFSET + t for t in semantic]
    last_layer = max(layer for layer, _ in lyric_timing.HEADS)
    model = (
        gguf_lyric_model(pipe.backbone, pipe.model_dir, last_layer) if gguf else pipe._load_model()
    )
    try:
        index, weight = lyric_attention(
            model, ids, span, len(prefix), lyric_timing.HEADS, lyric_timing.TOP_K, cancelled
        )
    finally:
        if gguf:  # nothing stays resident with the GGUF engine: give the memory back
            device = next(model.parameters()).device
            del model
            _empty_cache(device)
    return lyric_timing.Trace(
        text, lyrics_from, np.asarray([starts[i] for i in lyric], np.int64), index, weight
    )


def gguf_lyric_model(backbone_file, model_dir, last_layer: int, device=None):
    """The AR layers ``0..last_layer`` of a GGUF backbone as a PyTorch module for
    :func:`lyric_attention` (``.model`` holds them, ``.config`` the checkpoint's config).

    The GGUF backbone carries the checkpoint's own tensor names, so each AR tensor is
    dequantized (Q8_0 → bfloat16) into upstream's ``Backbone``; the NAR tower, the head
    and the layers past ``last_layer`` are never read.  Line times from a Q8_0 backbone
    match the BF16 checkpoint's (M1 Max, two songs, 69 lines: 68 identical, one 0.28 s
    apart)."""
    import gguf  # pyright: ignore[reportMissingImports] — the optional [gguf] extra
    import numpy as np
    import torch
    from gguf.quants import dequantize  # pyright: ignore[reportMissingImports]
    from yue2.modeling_yue2 import Backbone, YuE2Config

    config = YuE2Config.from_pretrained(str(model_dir), local_files_only=True)
    if device is None:
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    with torch.device("meta"):
        backbone = Backbone(config)
    del backbone.layers[last_layer + 1 :], backbone.norm
    for layer in backbone.layers:
        for name in [n for n, _ in layer.named_children() if n.startswith("nar_")]:
            delattr(layer, name)
    wanted = {f"model.{name}" for name in backbone.state_dict()}
    weights = {}
    for tensor in gguf.GGUFReader(str(backbone_file)).tensors:
        if tensor.name not in wanted:
            continue
        values = dequantize(tensor.data, tensor.tensor_type)
        shape = tuple(reversed([int(n) for n in tensor.shape]))  # GGUF lists dims fastest first
        weights[tensor.name[len("model.") :]] = torch.from_numpy(
            np.array(values, dtype=np.float32).reshape(shape)
        ).to(device=device, dtype=torch.bfloat16)
    missing = sorted(f"model.{name}" for name in backbone.state_dict() if name not in weights)
    if missing:
        raise RuntimeError(f"The GGUF backbone lacks {missing[0]} (and {len(missing) - 1} more).")
    backbone.load_state_dict(weights, assign=True)

    return _lyric_model_class()(backbone, config).eval()


@functools.cache
def _lyric_model_class():
    import torch

    class LyricModel(torch.nn.Module):
        """``.model`` and ``.config`` as :func:`lyric_attention` expects.  Given its parts as
        arguments, not closing over them, so dropping the last reference frees the weights at
        once instead of when the cycle collector runs."""

        def __init__(self, backbone, config):
            super().__init__()
            self.model = backbone
            self.config = config

    return LyricModel


def _empty_cache(device) -> None:
    import torch

    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def _token_char_starts(tokenizer, ids, text) -> list[int]:
    """The character of ``text`` where each token of ``ids`` (its encoding) starts."""
    data = text.encode("utf-8")
    char_at, at = [0] * (len(data) + 1), 0
    for i, ch in enumerate(text):
        size = len(ch.encode("utf-8"))
        char_at[at : at + size] = [i] * size
        at += size
    char_at[at] = len(text)
    starts, byte = [], 0
    for token in ids:
        starts.append(char_at[min(byte, len(data))])
        # Upstream's tokenizer is a tiktoken Encoding (yue2-v0.1.6: ``_enc``).
        byte += len(tokenizer._enc.decode_single_token_bytes(int(token)))
    if byte != len(data):
        raise ValueError("The saved prefix does not encode this song's request text.")
    return starts


def lyric_attention(model, ids, span, audio_from, heads, top_k, cancelled=None):
    """Teacher-forced AR pass over ``ids``; for each ``(layer, head)`` in ``heads`` and
    each position from ``audio_from`` on, the ``top_k`` positions in ``span`` it attends to
    most (relative to ``span[0]``) and their attention weights.

    Same arithmetic as the model's AR-only forward, computed in chunks of query rows so
    memory stays bounded, and stopping after the last layer ``heads`` needs."""
    import math

    import numpy as np
    import torch

    backbone, config = model.model, model.config
    device = next(model.parameters()).device
    length, frames = len(ids), len(ids) - audio_from
    width = span[1] - span[0]
    k_eff = min(top_k, width)
    index = np.zeros((len(heads), frames, top_k), np.int16)
    weight = np.zeros((len(heads), frames, top_k), np.float16)
    wanted: dict[int, list[tuple[int, int]]] = {}
    for n, (layer, head) in enumerate(heads):
        wanted.setdefault(layer, []).append((n, head))
    scale = 1 / math.sqrt(config.head_dim)
    with torch.inference_mode():
        x = backbone.embed_tokens(torch.tensor([ids], device=device))
        cos, sin = backbone.rotary_emb(torch.arange(length, device=device)[None])
        for number, layer in enumerate(backbone.layers[: max(wanted) + 1]):
            if cancelled is not None and cancelled():
                raise InterruptedError("Cancelled")
            attn = layer.self_attn
            q, k, v = attn.project_qkv(layer.input_layernorm(x), cos, sin)
            q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            k = k.repeat_interleave(attn.num_kv_groups, dim=1)
            v = v.repeat_interleave(attn.num_kv_groups, dim=1)
            out = torch.empty_like(q)
            for r0 in range(0, length, LYRIC_QUERY_ROWS):
                r1 = min(length, r0 + LYRIC_QUERY_ROWS)
                rows = torch.arange(r0, r1, device=device)[:, None]
                allowed = torch.arange(r1, device=device)[None, :] <= rows
                out[:, :, r0:r1] = torch.nn.functional.scaled_dot_product_attention(
                    q[:, :, r0:r1], k[:, :, :r1], v[:, :, :r1], attn_mask=allowed
                )
                if number not in wanted or r1 <= audio_from:
                    continue
                a0 = max(r0, audio_from)
                for n, head in wanted[number]:
                    scores = (q[0, head, a0:r1].float() @ k[0, head, :r1].float().T) * scale
                    scores.masked_fill_(~allowed[a0 - r0 :], float("-inf"))
                    probs = torch.softmax(scores, dim=-1)[:, span[0] : span[1]]
                    val, idx = probs.topk(k_eff, dim=-1)
                    index[n, a0 - audio_from : r1 - audio_from, :k_eff] = idx.cpu().numpy()
                    weight[n, a0 - audio_from : r1 - audio_from, :k_eff] = val.cpu().numpy()
            x = x + attn.o_proj(out.transpose(1, 2).reshape(1, length, -1))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
    return index, weight
