# Lyric timing

`yue2_groove.lyric_timing` finds when each lyric line of a finished song is sung, for
karaoke-style captions (for example lyrics in a shared video).  It needs no extra model
and no download: YuE2 itself reads its lyrics while it sings, and a few attention heads
of its AR model follow the sung word.

## How

1. `adapter.lyric_trace(pipe, run_dir)` re-runs the AR model once over the run's own
   saved tokens (`prefix.npy` + `semantic.npy`; teacher forcing, nothing is sampled) and
   keeps, for heads L24H14, L14H10, L7H1 and L7H0, the 4 lyric tokens each audio frame
   (25 per second) attends to most.  The pass stops after layer 24 and computes the
   attention in chunks of 512 query rows, so it needs little memory beyond the loaded
   model.
2. `lyric_timing.align(trace)` turns that into line times: per-line emission (the same
   word in another line counts half), a monotonic Viterbi path with "between lines"
   states (a line starts when its singing starts, not when the last one ended),
   identical consecutive lines aligned as one block, line starts moved back to the
   first clear look, and bracketed parts the model never dwells on (stage directions)
   removed.  Lines the model does not sing get `show: false`.
3. `lyric_timing.compute(pipe, run_dir)` does both and writes `lyrics-timing.json`:

```json
{"format": 1, "engine": "torch",
 "lines": [{"text": "Fly me to the moon", "start": 12.34, "end": 15.9, "show": true}]}
```

`scripts/lyric_timing.py --model MODEL_DIR RUN_DIR...` does this for saved runs.

## Accuracy and cost

Measured on 9 songs (English, Chinese, Japanese; 91 lines with a Whisper word-time
reference): median line-start error 0.34 s, 74% of lines within 0.5 s, 91% within 1 s,
98% within 2 s.  Stage directions such as `(Guitar solo)` disappear on their own.  Text
the model really sang stays, even when it was pasted by mistake.

On an M-series Mac (MPS) the pass takes about 9-28 s per song.

## Limits

* The pass always runs in PyTorch.  yue2.cpp computes attention with
  `ggml_flash_attn_ext`, which never forms the probabilities, so for a GGUF engine run
  `adapter.gguf_lyric_model` reads the AR layers back from the engine's own backbone file
  (Q8_0 dequantized to bfloat16; the PyTorch checkpoint need not be on disk) and the
  record says `"engine": "gguf"`.  On an M1 Max, two songs (69 lines) came out the same
  as from the BF16 checkpoint except one line 0.28 s apart; with the layers rebuilt each
  time it takes 12-14 s per song. Under a 16 GB Mac's MPS limit (8.53 GiB, simulated) a
  six-minute song (9 000 tokens, 59 lines) took 25 s with 3.7 GiB on the GPU.
* The heads were found on YuE2-3B (`yue2-v0.1.6`); another checkpoint may need others.
