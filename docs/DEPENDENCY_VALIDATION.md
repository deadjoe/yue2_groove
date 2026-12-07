# Dependency update validation — Transformers 5 (2026-12)

YuE2 `yue2-v0.1.6` (and upstream `main` as of `1116bea`) pins Transformers 4.57.6 and
Accelerate 1.13.0. 4.57.6 is the last 4.x release: every published fix for its
advisories (for example GHSA-29pf-2h5f-8g72, fixed in 5.3.0, and the `save_pretrained`
path traversal fixed in 5.10.0) exists only in 5.x. Upstream issue
[#289](https://github.com/multimodal-art-projection/YuE/issues/289) asks for new pins and
has no reply yet. Like the macOS Torch pin, the replacement therefore lives in the
override files and the project-mode uv overrides:

| Package | YuE2 pin | Override | Why this version |
|---|---|---|---|
| transformers | 4.57.6 | 5.24.1 (Python ≥ 3.11), 5.20.2 (Python 3.10) | No published advisories. 5.25+ needs huggingface-hub ≥ 2.4, which Gradio 6.17.3 (< 2) does not accept. 5.21+ needs Python ≥ 3.11; Pinokio's environment is Python 3.10, so it gets 5.20.2 (same Hub range ≥ 1.31, < 3). |
| huggingface-hub | 0.36.2 (ours) | 1.33.0 | The newest 1.x: inside both transformers 5.24.1 (≥ 1.31, < 3) and Gradio 6.17.3 (< 2). |
| tokenizers | 0.22.2 (via transformers) | 0.23.3 (via transformers) | YuE2's text tokenizer is tiktoken; tokenizers is not on the generation path. |
| accelerate | 1.13.0 | not installed | YuE2 declares it but never imports it, and transformers does not use it for this loading path. |

YuE2 uses Transformers only for its model/config base classes and `from_pretrained`
weight loading. Attention, sampling, the acoustic solver and the VAE are YuE2's own code
on Torch kernels, so the Transformers version should not change any computed value.

## Evidence (CPU, Linux, Python 3.12, Torch 2.10.0)

- **Bit-identical outputs.** A random-weight YuE2 (2 layers, real vocabulary and
  architecture) and a reduced VAE were saved under 4.57.6, then loaded the way the
  pipeline loads (`from_pretrained`, local files, bf16, `low_cpu_mem_usage`). Weights,
  logits, 40 semantic tokens sampled with CFG 1.5, NAR latents (4 steps) and tiled VAE
  audio were compared: transformers 5.27.0 and 5.24.1, with and without accelerate, and
  4.57.6 without accelerate, are all **identical to the 4.57.6 baseline, maximum
  difference 0**.
- **YuE2 v0.1.6's own tests** under 5.24.1: 168 passed, 4 failed (172 pass on 4.57.6).
  All four exercise Hugging Face interoperability that this app does not use: HF
  `StaticCache` and HF `generate()` with padding. The app runs YuE2's own
  `StaticKVCache` and `generate_tokens`.
- **This repository's tests** with the new overrides: 306 passed, 9 skipped; ruff,
  pyright and the UI build pass. `test_model_loading_and_generation_need_no_accelerate`
  saves, loads and samples a tiny model in a fresh interpreter and checks that
  accelerate is never imported.
- **Upstream `main`** (`1116bea`) is *less* ready than the tag: under 5.24.1 it adds 12
  failures and 5 errors, mostly because its new `_tied_weights_keys` is a list where
  Transformers 5 expects a dict. The weekly `main` CI job is advisory and may go red.
- **vLLM:** the optional `yue2-infer[fast]` backend (vLLM 0.19, not installed by this
  app) requires Transformers < 5 and is not supported with these overrides.

## Python 3.10 (Pinokio) — 5.20.2 (2026-12-07, release 1.0.14)

1.0.13 overrode Transformers to 5.24.1 for every Python, but 5.21+ requires Python ≥ 3.11
and Pinokio's environment is Python 3.10 (conda base), so its **Update** failed to resolve
(no change was installed; the app kept running on the old packages). 1.0.14 gives
Python 3.10 Transformers 5.20.2, the newest release that still supports it, through
`python_version` markers in both override files and the project uv overrides.

- Resolution checked with `uv pip compile` for macOS arm64 (3.10 → 5.20.2, 3.12 → 5.24.1,
  Torch 2.14.1), Linux and Windows (3.10 → 5.20.2, 3.12 → 5.24.1, Torch 2.10.0); Hub 1.33.0,
  tokenizers 0.23.3, Gradio 6.17.3 and no Accelerate everywhere.
- An existing Python 3.10 environment with Transformers 4.57.6 + Hub 0.36.2 + Accelerate
  1.13.0 updates in place with the Pinokio command (`uv pip install -e ".[yue2,gguf]"
  --overrides overrides/linux.txt`); a leftover Accelerate is harmless (never imported).
- Python 3.10.20, Linux CPU, Torch 2.10.0: the tiny-model run above is **bit-identical** to
  Transformers 4.57.6 in all 60 recorded arrays; the app suite passes (303 passed,
  12 skipped).
- `runtime-compat.yml` now runs every platform on Python 3.12 and 3.10.

## Real weights on Apple Silicon (2026-12-07)

MacBook Pro, Apple silicon, 64 GB; Torch 2.14.1; official `m-a-p/YuE2-3B` and
`m-a-p/YuE2-Vae` safetensors. `python -m yue2.cli generate` with `examples/song.json`
(seed 831001, full plan), `--device mps --offline`, MPS watermarks 0.8/0.5, run once in
an environment with Transformers 4.57.6 + Hub 0.36.2 + Accelerate 1.13.0 and once in a
copy with Transformers 5.24.1 + Hub 1.33.0 + tokenizers 0.23.3 and no Accelerate:

- `abc_tokens.npy`, `prefix.npy`, `score.abc`, `semantic.npy`, `latent.npy`,
  `audio.flac`, `config.json` and `request.json` are **byte-identical**.
- `plan.json` and `result.json` differ only in `timing.*` and in the recorded hashes of
  those two files; `plan_manifest.json` only in the hash of `plan.json`.
- Stage times match within noise: plan 16.4 / 16.2 s, semantic 51.0 / 51.1 s,
  NAR 85.8 / 85.7 s, VAE 3.18 / 3.19 s (end to end 159.1 / 164.4 s, first run vs second).
- Transformers 5 prints deprecation notices for `use_return_dict` and
  `past_key_values`; they do not affect the output and are upstream's to update.

# Dependency update validation — 2026-10-17

Release 1.0.10 updates SoundFile 0.13.1 → 0.14.0, safetensors 0.7.0 → 0.8.0,
Ruff 0.16.7 → 0.17.1, and the vendored abcjs 6.5.2 → 6.7.1.
Gradio is held at the previously validated 6.17.3 to prevent an unrelated UI / Hub
migration during installation. An environment already using a later Gradio will
therefore be returned to 6.17.3. NumPy 2.2.6, Transformers 4.57.6, Hub 0.36.2,
Accelerate 1.13.0, tiktoken 0.12.0 and the upstream YuE2 tag stay unchanged.

## Installation and automated checks

- An independent copy of the existing macOS/Python 3.12 environment was upgraded
  with the platform override file and the actual `yue2-v0.1.6` Git tag
  (`9c6c4b349be978b06a9d0d958471a07a6cdeff4d`). All 309 tests passed.
- A separate empty environment was populated by `uv sync` with the yue2, gguf and
  test extras. All 309 tests passed there too. Ruff lint/format, Pyright and
  compileall passed. Repeating `uv sync` and `uv run` retained the selected versions.
- The universal uv resolution retained Torch 2.14.1 on macOS and 2.10.0 elsewhere.
  This is resolver evidence, not a substitute for native platform execution.
- New regression checks exercise stereo WAV/FLOAT and FLAC/PCM_24 round trips,
  32 concurrent audio reads, and BF16 checkpoint round trips on CPU and MPS.
- `uv pip check` reports exactly the three intentional YuE2 metadata conflicts on
  macOS: Torch, SoundFile and safetensors. The two new replacements are declared
  in both platform override files and in project-mode uv overrides.

## Model regression

The final candidate combination, with the release-tag upstream code, completed
BF16/MPS planning, 1,280 semantic tokens, 32 NAR steps and VAE decoding in 165.5
seconds. It produced 51.2 seconds of stereo audio. Audio and latents were finite.
ABC token, semantic token, latent and audio files were byte-identical to the
Torch 2.14.1 baseline from commit `473bff6` with the same input and seed.

This was a bounded run: the semantic sequence reached its configured token cap.
It is not a full-song quality evaluation or a performance benchmark. Local
artifacts are in `runs/safe-upgrade-tag-validation/`, with the reference in
`runs/torch-2.14.1-validation/` (neither directory is distributed).

## Browser and launcher checks

Chromium loaded the application with no page errors and switched through all
seven Studio tabs. The actual score renderer displayed the bundled melody at
1,440-pixel and 390-pixel viewport widths. Screenshots were pixel-identical to
those rendered with the old abcjs bundle at both widths. This fixture check does
not cover all possible generated notation or every browser.

The companion Pinokio launcher change makes its Gradio asset-repair step install
from the app requirement and platform overrides, instead of independently
installing the latest Gradio. The command was dry-run against the candidate:
only Gradio 6.17.3 and the editable app would be reinstalled. Four launcher policy
tests cover macOS/Linux/Windows selection and the macOS CUDA exclusion.

## Integration and release

The companion launcher fix was merged before the app update so new installs
cannot overwrite the Gradio pin. Existing users use Update, then Start; Reset is
not required. The complete and native runtime CI passed on the merged app commit `6049f01`.
Native CI verifies CPU audio/checkpoint handling and UI construction on Linux,
Windows and macOS; it does not establish CUDA generation or Cover-model accuracy.
The independent SheetSage2 environment is not changed by this update.
