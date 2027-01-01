# The GGUF engine — YuE2 through yue2.cpp, for cards under 16 GB

**Status:** rendering measured on an M1 Max (Metal) against the CUDA reference run; full generations
run through the app on the M1 Max, on an RTX A4000 16 GB (Linux, CUDA) and on an RTX 2070 8 GB
(Windows 11, Pinokio install), the CUDA runs with VRAM sampled every second (2026-09-20/21); no
physical 12 GB card yet. **Not the reference configuration** — see §4 before relying on it.

YUE2 // GROOVE's reference configuration is upstream's: the unmodified BF16 model in PyTorch, validated
at 24 GB and measured down to a 12 GB budget ([LINUX_CUDA.md](LINUX_CUDA.md)). Below that, and on
Windows hosts whose PyTorch build has no FlashAttention, the reference path is slow or does not fit.
This engine runs the same model through [yue2.cpp](https://github.com/ServeurpersoCom/yue2.cpp) (a
GGML port, MIT) with an 8-bit backbone: 3.8 GB of weights instead of 7.3, its own FlashAttention on
every platform, and — measured below — a rendering the ear could not tell from the reference.

## 1. What it changes, in numbers

The rendering test removes the sampling stage (which forks on any perturbation) and renders the
**reference run's own score, semantic tokens and seeded noise** (the CUDA run of
[LINUX_CUDA.md](LINUX_CUDA.md)) through each stack. Both inputs were verified bit-identical before
the runs. Metrics as in `scripts/rerender.py`.

| Same tokens + noise rendered by | latent Δ / std | latent corr | audio SNR |
|---|---|---|---|
| PyTorch BF16 · MPS (M4 Pro) — CROSS_PLATFORM §9.3 | 2.23 % | 0.99975 | 28.6 dB |
| yue2.cpp **BF16** GGUF · Metal | 3.15 % | 0.99951 | 25.9 dB |
| yue2.cpp **Q8_0** GGUF · Metal | 3.68 % | 0.99933 | 24.0 dB |
| PyTorch · ODE 16 steps (LINUX_CUDA §5) | 5.46 % | 0.99851 | 21.3 dB |
| yue2.cpp Q6_K GGUF · Metal | 7.89 % | 0.99691 | 17.7 dB |
| PyTorch · ODE 8 steps | 9.4 % | — | 16.6 dB |
| yue2.cpp Q5_K_M GGUF · Metal | 11.17 % | 0.99374 | 14.6 dB |

Quantization alone (Q8_0 against the BF16 GGUF on the same engine): 2.30 % / 27.3 dB — the same size as
the CUDA → MPS platform change the project already accepts. **Blind listening:** two passes over the
eight takes found no reliable difference; an ABX of the reference against Q8_0 (instant switching, the
song's quietest 15 s, 12 trials) scored **6/12 — chance**. Q6_K and below degrade measurably; the port's
own note, "an audio code LM breaks below Q5", agrees. Q8_0 is therefore the only quant the app offers by
default (`YUE2_GROOVE_GGUF_QUANT` can pick the others for experiments).

Speed: the AR stage is bandwidth-bound and is where the 8-bit weights pay; the NAR stage is
compute-bound and does not. The reference request (the full-length song of LINUX_CUDA.md, CFG 1.5,
cot full), generated end to end through the app:

| Host | Semantic | NAR | End to end | Reference (PyTorch, same request) |
|---|---|---|---|---|
| RTX A4000 16 GB, CUDA | 99.8 tok/s | 132 s | **229 s** for 272 s of audio | L4 24 GB: 39 tok/s, 69 s, 325 s |
| RTX 2070 8 GB, Windows, CUDA | 96.7 tok/s | 194 s | **351 s** for 291 s of audio (context capped, §3) | — (does not fit) |
| M1 Max 64 GB, Metal | 69.8 tok/s | 613 s | **785 s** for 265 s of audio | M4 Pro: 11 tok/s, 793 s, 1 231 s |

The table above was measured with the midpoint solver, before the next section.

### The abm3 solver

The acoustic stage solves a differential equation by evaluating the network at a series of times.
The protocol's midpoint solver evaluates it twice per step, 64 times at 32 steps. This engine uses
**abm3** instead, GROOVE's patch to yue2.cpp ([engine/yue2cpp](../engine/yue2cpp/README.md)): a
third-order Adams-Bashforth predictor with an Adams-Moulton corrector that reuses earlier
evaluations, on a grid denser at both ends. It needs 24.

Distance of the latents from a near-exact solution (latent Δ / std, same score, tokens and noise;
the reference is midpoint at 128 steps for the first row and a multistep solution of 64 or 128
evaluations, itself 0.08 % from midpoint-128 on that first song, for the others):

| Song | midpoint, 64 evaluations | abm3, 24 evaluations |
|---|---|---|
| Latin pop, 2:17 | 0.58 % | 0.48 % |
| Chinese R&B, 2:47 | 2.16 % | 0.62 % |
| Chiptune, 2:44 | 1.55 % | 0.35 % |
| Violin, 4:14 | 1.36 % | 0.80 % |
| Song of 4:42 | 1.56 % | 1.34 % |
| Jazz, 2:21 | 4.20 % | 4.34 % |

For scale, Q8_0 quantization alone moves the latents by 2.30 %. The grid was tuned on the Latin pop
and the jazz song only. The error sits in a few fractions of a second per song, and at single frames
abm3 can be further off than midpoint (violin and the 4:42 song). Listening to the jazz and the 4:42
song in both versions found nothing wrong with either.

The same 4:42 request and seed, start to finish on the M1 Max:

| yue2.cpp | Score | Semantic | NAR | VAE | End to end | Peak memory |
|---|---|---|---|---|---|---|
| e8b39f7, midpoint | 30 s | 103 s | 612 s | 28 s | **776 s** | 8.1 GB |
| dda3571-g1, abm3 | 27 s | 92 s | 220 s | 7 s | **348 s** | 8.1 GB |

- ODE STEPS keeps its meaning, the accuracy of that many midpoint steps: abm3 runs three evaluations
  for every four steps, and never fewer than 12. On the Latin pop song 12, 18, 24, 36 and 48
  evaluations are 2.18, 0.70, 0.48, 0.17 and 0.08 % off.
- `midpoint` is the fallback: for an installed engine without abm3, and, inside the engine, for a
  render that ends in unusable values. `YUE2_GROOVE_GGUF_SOLVER=midpoint` forces it. `config.json`
  records `ode_method`, `ode_evaluations` (per chunk) and `ode_chunks`: a small context solves a long
  song in several chunks, each with its own fallback. After one, `ode_fallback_from`,
  `ode_fallback_chunks` and `ode_evaluations_total` (abandoned passes included) are there too, and
  `ode_method` says `midpoint` only if every chunk fell back.
- The PyTorch engine keeps upstream's midpoint. abm3 on Vulkan has not been run.

On the RTX 2070 8 GB (Windows, CUDA, the 12 288 context cap), dda3571-g1 with abm3 made a song of
267 s in **180 s**: score 27 s, semantic 75 s, NAR 68 s, VAE 3 s. The earlier engine took 351 s for
291 s of audio, 194 s of it in the NAR. Per second of audio the NAR is about 2.6 times faster and the
whole song 1.8 times. The peak was 6 114 MiB for the whole card, as before (6 156 MiB). Cancelling
during the render works. The first song with each engine build spent about a minute more in its
first stage.

Memory: on the A4000, `nvidia-smi` sampled every second put the full-length CFG 1.5 song at a
**peak of 8 239 MiB** at the full 24 576 context — 2.3 GiB under the PyTorch reference's
10.5–10.8 GiB (LINUX_CUDA §3), so a 12 GB card keeps ~3.8 GB for the desktop. On the RTX 2070 the
same song with the automatic cap (§3) peaked at **6 125 MiB including the Windows desktop's
~0.8 GB** — about 5.4 GB for the engine, 2 GB of headroom on an 8 GB card.

## 2. Install

Three pieces, all optional — without them the app behaves as before (a CUDA card under 16 GB gets
one line in the log and STATUS saying the engine would fit better; nothing else changes):

1. **Binaries** — built by `.github/workflows/yue2cpp.yml` at the pinned yue2.cpp commit
   (`gguf_engine.YUE2CPP_PIN`) for macOS arm64 (Metal), Linux x64 (CUDA 12.8 + Vulkan + CPU) and
   Windows x64 (CUDA 12.8 + Vulkan + CPU), attached to each app release. Fetch this platform's:

   ```bash
   .venv/bin/python -m yue2_groove.gguf_engine install        # → <repo>/bin/yue2cpp
   ```

   A release whose files are not attached yet (they take about two hours, and a platform's build
   can miss its runner) is served from the newest release that lists them, or, when GitHub's API
   is out of reach, from `gguf_engine.YUE2CPP_RELEASE`, the release that first carried this pin.

   or unpack the asset yourself and point `YUE2_GROOVE_YUE2CPP` at the directory. The archives carry
   the CUDA runtime (and on Windows, from 1.0.23, the Visual C++ runtime), so an
   NVIDIA driver is enough; macOS needs nothing else. (A build from source is
   `cmake -S . -B build && cmake --build build` in a yue2.cpp checkout at the pinned commit, after
   `engine/yue2cpp/apply.sh <checkout>`.)
2. **`gguf` package** — `uv pip install --python .venv/bin/python -e ".[gguf]"` — the writer the
   converter uses. Skip it if you place ready-made GGUF files in `YUE2_GROOVE_GGUF`.
3. **GGUF files** — prepared automatically on the first GGUF generation (under a minute, no
   download): the checkpoints already on disk are converted with yue2.cpp's own converter (a
   byte-identical vendored copy, `yue2_groove/vendor/yue2cpp_convert.py`) and quantized with the
   release's `quantize`. Ahead of time: `python -m yue2_groove.gguf_engine prepare`. The result is
   **tensor-for-tensor identical to the published `Serveurperso/YuE2-GGUF` Q8_0** (627/627 tensors),
   so provenance stays with the weights you verified. The VAE is never quantized (F32). The files are
   named after everything the conversion reads — the weights (hashed once, remembered in
   `.hashes.json`, and checked against `weights_manifest.json`: a mismatch is an integrity error),
   `config.json`, `qwen.tiktoken` and the converter itself (line endings folded, so a Windows
   checkout names the same file) — so a different MODEL, MODEL REVISION, VAE, config or converter
   is converted afresh, never served an older file; the older file stays (nothing deletes what
   another process may be reading) and the log names it as deletable. The 7.2 GB BF16
   intermediate lives in a private `.partial-*` directory for the duration of one preparation and
   is never shared, so two preparations cannot disturb each other. Plain-named files
   (`YuE2-3B-Q8_0.gguf`, `YuE2-Vae-F32.gguf`) downloaded from the published repository are used as
   they are only from an explicitly set `YUE2_GROOVE_GGUF`; runs then record their source as
   *external, not verified* rather than pretending the local checkpoint produced them.

`python -m yue2_groove.gguf_engine check` prints what would be used and what BACKEND=auto decides.

## 3. Selection

- `--backend auto` (the default; also `YUE2_GROOVE_BACKEND`, and `scripts/serve.sh start --backend …`):
  **Apple silicon** and a **CUDA card under 16 GB** (by marketed size: a "16 GB" card reports
  15.99 GiB and counts as 16) with the binaries installed get the GGUF engine; everything else keeps
  the PyTorch engine. The
  threshold is `YUE2_GROOVE_GGUF_VRAM_GIB`; 16 is where
  LINUX_CUDA.md measured that the reference configuration runs everything the app can produce. A
  small card without binaries stays on PyTorch and says so in the log and STATUS. The card is read
  with `nvidia-smi` (no CUDA context in the app's process), so an NVIDIA card next to a **CPU-only
  torch** (PyPI's Windows wheel) also gets the GGUF engine instead of hours on the CPU — and without
  the binaries, the log and STATUS say that installing them would use the card.
- Apple silicon gets the GGUF engine automatically. On an M1 Max (64 GB) it wrote 24 full songs
  (6 requests × 2 fresh seeds, each with both engines) in 113 minutes for 44 minutes of audio,
  against 246 minutes for PyTorch on MPS: 2.2× faster per second of music. A blind listen of the
  pairs preferred the GGUF take as often as the PyTorch one and heard the same kinds of problems
  from both (style drift, a stray voice in an instrumental). BACKEND →
  **torch** in the settings rail keeps the reference path; the rail is saved on every change and
  restored at the next launch, so the choice sticks.
- The rail's DTYPE / QUANTIZATION / OFFLOAD AR / MEMORY BUDGET do not apply to this engine; ODE STEPS
  and VAE CORE FRAMES do.
- **8 GB cards** get a context cap by default: `max_seq 12288` (two KV sets ≈ 2.7 GB instead of
  5.4 → about 5.5 GB peak instead of 8.2). yue2.cpp refuses a prompt plus semantic budget its cache
  cannot hold, so the engine trims the semantic `max_tokens` up front — from the exact prefix for an
  external score, from the worst case (the ABC budget) for a model-written one: a full-length
  request with default lyrics keeps ~4.9 minutes. STATUS shows the cap, `config.json` records it
  (`max_seq`, `semantic_budget_cap`). `YUE2_GROOVE_GGUF_MAX_SEQ` sets the cap on any card. Measured
  on an RTX 2070 8 GB: the reference request ended by itself at 4:51, one second under the cap,
  at 6.1 GB peak with the desktop.
- **The acoustic stage under the cap.** yue2.cpp renders the acoustic stage in chunks of
  `(context - prefix - 3) / 2` frames, joined as they are. At the full context a song is one chunk;
  under the 12 288 cap the join fell about three minutes into a long song and could be heard there
  (issue #36, fixed in 1.0.26). The semantic stage needs two KV sets under guidance, the acoustic
  stage one, so with yue2.cpp `dda3571-g3` the engine passes `--acoustic-max-seq` (twice the cap,
  24 576 at most): after the semantic stage the cache is allocated again as one set of just the rows
  the song needs, in no more memory than the two capped sets took, and the song renders in one
  chunk as on a large card (engine/yue2cpp, patch 0004). `config.json` records it
  (`acoustic_max_seq`). An older engine build keeps the chunks.

- DEVICE does not apply either: yue2.cpp picks the best backend it finds (Metal / CUDA / Vulkan /
  CPU). An explicit `--device cpu` or `mps` does keep BACKEND=auto on the PyTorch engine — the
  "torch cannot see the card" rule only fires when the device was chosen automatically. The
  same holds for a DEVICE saved in the settings rail.
- A LEGACY or CUSTOM VAE (saved in the rail or given with `--vae`) keeps BACKEND=auto on the
  PyTorch engine: this engine renders the standard YuE2-Vae only.

Runs from this engine record `"backend": "gguf"`, the quant, the GGUF names and hashes, the source
checkpoints' weight hashes, and the yue2.cpp version — both the pin the app was written against and
what the installed binary itself reports on its banner, with the binary's SHA-256 — in `config.json`
/ `result.json` / `local_env.json`; the Library shows them. `prefix.npy`, `abc_tokens.npy` and
`plan.json` are rebuilt with upstream's own tokenizer and prefix rule (`adapter.text_tokenizer` /
`token_prefixes` / `symbolic_plan`), so 03 EDIT, 06 DECODE and the comparison page accept a GGUF
run like any other. 06 DECODE decodes with yue2.cpp's VAE (`neural-codec`); VAE overrides need the
torch backend.

**The score ids.** yue2.cpp feeds the semantic stage the ids it sampled; the app re-tokenizes the
score *text* it returns (`config.json: "plan_ids_provenance": "retokenized"`). In every
model-written score from the validation runs (28 of 28, CUDA and MPS) the two are identical — the
model writes canonical tokenizations — and an external score is re-tokenized by upstream itself. For an exact record set
`YUE2_GROOVE_GGUF_EXACT_IDS=1`: the engine's own ids are read from its debug dump (a few hundred MB
of scratch per song, deleted afterwards), parsed at the protocol's markers (the dump holds the first
acoustic chunk, which is the whole song unless `max_seq` splits it on an engine build without
`--acoustic-max-seq`) and checked against the returned
semantic stream; the run then records `"engine"` and whether they matched the re-tokenization. If
the exact ids were asked for and cannot be obtained, the run fails rather than recording a guess.

**Without PyTorch.** Generating, planning and decoding with this engine import nothing from
torch: the run is sampled and decoded by yue2.cpp, and its record is written with upstream's
tokenizer, prefix rule and storage helpers, none of which need torch. The one upstream object it
used to borrow, `yue2.pipeline.SymbolicPlan`, lives in a module that imports torch at the top; when
torch is missing, `adapter.symbolic_plan` returns `adapter.TextPlan`, which saves the same five
files with the same bytes (`tests/test_contract.py` compares them with upstream's), so the run
still loads with `SymbolicPlan.load` wherever torch is installed. An app that runs only this
engine — Aulo — can therefore leave PyTorch and transformers out. Lyric timing runs in yue2.cpp
too (`yue-attend`, [LYRIC_TIMING.md](LYRIC_TIMING.md)). Converting checkpoints to GGUF, the web
UI and the PyTorch engine still need torch.

## 4. What it is not

- **Not the same song.** Even the BF16 GGUF differs from PyTorch at the ε level, and any ε forks the
  sampled token stream within a few dozen draws ([CROSS_PLATFORM.md](CROSS_PLATFORM.md)). The same
  seed reproduces on one machine with one engine — two GGUF runs here were byte-identical — but not
  across engines, nor always across yue2.cpp versions: from e8b39f7 to dda3571 a 2:17 song came out
  token for token the same on the M1 Max, and a 4:42 one took another path from 3:22 on, because
  the guided decode rounds differently by about 0.001 in the logits. Seeded A/B comparisons stay within one engine.
- **Not validated end to end on a 12 GB card.** 16 GB and 8 GB are measured (§1); 12 GB sits between
  them with the A4000's 8.2 GB peak at the full context. Reports from real 12 GB cards are welcome.
- **Not upstream.** yue2.cpp is a young, single-maintainer project on a patched GGML fork. It is pinned
  by commit, carries two small patches of ours ([engine/yue2cpp](../engine/yue2cpp/README.md)), run behind the same process boundary as SheetSage2 (JSON in, files out, nothing imported),
  and can be removed without touching the reference path.
- **The AR stage's quality distribution is unmeasured.** The rendering test above is exact; whether
  the quantized sampler writes songs of the same quality is a distributional question only a blind
  test over many generations answers.

## 5. Platforms

| Platform | Backend | Status |
|---|---|---|
| macOS, Apple Silicon | Metal | run through the app on an M1 Max with the release package: install, prepare, GENERATE |
| Linux, NVIDIA | CUDA (Vulkan and CPU in the same package) | run through the app on an RTX A4000 16 GB with the release package: fresh host, prepare, GENERATE, COVER, Library; the [Docker image](../deploy/docker/README.md) carries this package, so a container on a small card gets the engine by itself |
| Windows, NVIDIA / AMD | CUDA / Vulkan | run through the app on an RTX 2070 8 GB (Windows 11) by way of the Pinokio launcher's Update: install, prepare, GENERATE with the automatic context cap; Vulkan (AMD) built and smoke-tested only |

Each yue-synth process on macOS compiles the Metal shader library (~20 s) before it starts; CUDA
loads in a second or two from the page cache.

**Windows paths.** yue2.cpp opens files through the ANSI code page. The engine keeps its working
files next to the GGUF files and hands non-ASCII paths over as 8.3 short names, but the safe setup
is an app folder (and `YUE2_GROOVE_GGUF`) whose path is plain ASCII — which Pinokio's is.
