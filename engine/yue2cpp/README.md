# GROOVE's build of yue2.cpp

The GGUF engine runs [yue2.cpp](https://github.com/ServeurpersoCom/yue2.cpp) at a pinned upstream
commit, plus the few patches in this folder. There is no fork to maintain: upstream stays
upstream, and what is ours is visible here.

| File | What it is |
|---|---|
| `PIN` | the upstream commit and the name of the patch set (`g1`, `g2`, …) |
| `patches/` | the patches, applied in order |
| `apply.sh` | puts the patches on a checkout; changes nothing unless all of them apply |

`.github/workflows/yue2cpp.yml` builds exactly this. The binaries report `<commit>-<patch set>`
(`dda3571-g1`), the release assets carry the same name, and `gguf_engine.YUE2CPP_PIN` must match it
(a test checks). On a pin bump, also set `gguf_engine.YUE2CPP_RELEASE` and the Dockerfile's
`YUE2CPP_RELEASE` to the first release that carries the new files (a test keeps those two equal).

## The patches

**0001, version names the patch set.** The version banner shows the patch set, so a patched build is
never mistaken for a plain one.

**0002, the abm3 solver.** A second solver for the flow-matching stage, chosen per request
(`"solver": "abm3"`, or `--solver abm3`). It reuses the velocities it has already computed (a third
order Adams-Bashforth predictor and Adams-Moulton corrector on a non uniform grid), so a step costs
one network evaluation instead of the midpoint solver's two, and 24 evaluations come as close to the
exact solution as midpoint's 64. Measurements: `docs/GGUF_ENGINE.md` §1.

How it stays out of upstream's way:

- The method is in two new files, `src/ode.h` (the mathematics, no GGML) and `src/nar-abm3.h` (the
  glue). Upstream's own solver is not edited.
- Existing files only gain the request field, the flag and one branch at the call.
- A request that names no solver gets `midpoint`, so without the new field the engine behaves as
  upstream's, byte for byte.
- `tests/test-ode.cpp` checks the method on equations with known answers. It needs no model and runs
  in every build on every platform.

GROOVE always asks for `abm3`. `midpoint` is the fallback, in two cases:

- The installed binary does not list `--solver` in its usage text: an older or an unpatched build.
- `abm3` ends in values latents cannot have (not finite, or far too large). The engine then solves the
  same noise again with `midpoint`, without composing the song again, and the run's `config.json`
  records it (`ode_fallback_from`, `ode_fallback_chunks`). `scripts/solver_check.py` counts it as a
  failure.

`YUE2_GROOVE_GGUF_SOLVER=midpoint` forces the old solver.

The patches are offered under yue2.cpp's own license (MIT).

## Taking a newer yue2.cpp

1. Try the patches on it. A conflict stops here and names the file:

   ```bash
   git clone --recurse-submodules https://github.com/ServeurpersoCom/yue2.cpp /tmp/yue2cpp
   ANY_REF=1 engine/yue2cpp/apply.sh /tmp/yue2cpp
   ```

   To repair a patch, apply it with `git apply --3way`, resolve, and write the result back with
   `git diff`. Raise `YUE2CPP_PATCHES` whenever a patch changes.
2. Build it (`cmake -S /tmp/yue2cpp -B /tmp/yue2cpp/build && cmake --build /tmp/yue2cpp/build`) and
   run `/tmp/yue2cpp/build/test-ode`.
3. Check the solver against real songs, with `YUE2_GROOVE_YUE2CPP` pointing at the build and
   `YUE2_GROOVE_GGUF` at the GGUF files:

   ```bash
   .venv/bin/python scripts/solver_check.py RUN_DIR RUN_DIR RUN_DIR
   ```

4. Check the composing half: the same request and seed on the old and the new build. Identical
   `--tokens` files mean nothing changed. If they differ, that is allowed (any rounding change forks
   the sampling), but listen to a few songs before shipping.
5. Read upstream's log for changes to the request fields, the log lines `gguf_engine.parse_line`
   reads, and the third-party code in the binaries (`vendor/yue2cpp_licenses`).
6. Set `PIN` and `gguf_engine.YUE2CPP_PIN`, push, and let the workflow build the three platforms.

If upstream adopts a solver like this one, drop the patch and map `gguf_engine.solver()` to theirs.
