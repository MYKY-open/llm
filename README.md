# llm 🦙

A terminal management script and orchestrator for `llama.cpp` and local AI interfaces.

## Features
- **Multi-Backend Engine**: Switch seamlessly between `mainline` and `ikllamacpp` (CPU/ik fork).
- **Frontend Hub**: Launch and manage multiple interfaces:
  - **CLI**: Interactive terminal (`llama-cli`)
  - **Server**: Local or public (`0.0.0.0`) `llama-server` with API keys (default port **9931**, same as upstream; override with `LLM_PORT=1234 llm`)
  - **MykyAgent**: Lightweight coding agent with subagent web distillation & guardrails
  - **Freehand**: Microsoft Research harness (MIT) — one `bash` tool, model-managed context, no auto-compaction
  - **Pi**: Coding agent with local models
  - **Hermes**: Autonomous reasoning agent
  - **OpenCode** / **Codehamr**: Terminal and GUI code assistants
  - **SillyTavern** / **Odysseus** / **DeepSeek Harness** / **Little-coder**
- **Dynamic Model Injection**: Automatically probes active `llama-server` models, context windows, and reasoning configs for connected agents.
- **Unified Updates**: Upgrades `llama.cpp`, submodules, recompiles kernels, and updates all installed frontends via `llm -u`.
  API/cloud users with no local engine can still run `llm -u` — it skips the missing engine and just updates the orchestrator and installed frontends.

## Backend tuning

Each backend emits only flags its build actually parses (checked against `llama-server --help` in `$BASE_DIR/llama.cpp-<backend>`):

| backend | extra flags | notes |
|---|---|---|
| `mainline` | `--load-mode mmap --lazy-mode on --poll 0 --prio -1 --cpu-strict`, `-nr`, `--sleep-idle-seconds` | full CPU pinning/polling control |
| `ikllamacpp` | `-rtr -mqkv -amb 512` | no `--load-mode`/`--poll`/`--prio`/`--cpu-strict`, no `-nr`, no idle unload |

- `ik`: `-rtr` run-time repack + `-mqkv` merge QKV + `-amb 512` attention max batch measured best of 64/128/512 on MiniCPM-35B-A3B and LFM3-1.7B. Override with `IK_TUNING="-rtr -amb 256"` in `llm_settings.conf`.
- `--cache-ram` and `--ctx-checkpoints` work on both; the idle-unload knob applies to `mainline` only.
- Speculative decoding names are translated for `ik` (`draft-mtp` → `mtp`, `draft-dspark` → `dspark`, `draft-simple` → `draft`, `--spec-draft-n-max N` → `--spec-type X:n_max=N`), so `llm_models.txt` stays in mainline spelling.

### GPU / limited VRAM

No auto-offload logic in the script: placement is upstream's job. Pass the flags yourself
in `llm_models.txt` field 3 (per model), `IK_TUNING`, or on the CLI:

- **mainline**: `-fitt <MiB>` (`--fit-target`, e.g. `-fitt 1024`) or `--fit off`, `-ngl N`.
- **ikllamacpp**: `--fit --fit-margin <MiB>` (per-tensor placement), `-ncmoe N` (first N layers' MoE experts stay on CPU), `-dexp` (defer expert mmap), `-nkvo` (KV in RAM), `-ot name=buf`, `-gfm layer,margin`.
- **Cache**: `--swa-compress` is in the ik default tuning (sliding-window layers get KV at window size, not `n_ctx`).

**Multimodal projector**: the `--mmproj` GGUF is a separate model with its own placement, so
`-ot` never matches it — the switch is `--no-mmproj-offload` / `-mmdev`. The script appends
`--no-mmproj-offload` to every launch that has a projector (server and CLI), keeping those
weights in host RAM: on this box the vision tower is ~700 MiB of VRAM that the MoE cache or
KV can use, at the price of one PCIe read per image (~0.26 s at 2.7 GiB/s). Toggle with
`llm -s` → `4) Memory / RAM` → `5) Projector in RAM`, or `RAM_MMPROJ_CPU="0"` in
`llm_settings.conf`; an explicit `--mmproj-offload`/`-mmdev` in field 3 always wins.
`llm --tune` uses the same placement, since a projector left on the GPU eats the cache's room.

### MoE cache tuning (`llm --tune`)

`--moe-cache-mib` / `--moe-cache-cpu-share` are machine + model specific, so the script
wraps upstream's `scripts/moe-cache-tune.py` instead of shipping numbers:

```bash
llm --tune                 # fzf model list, then benchmark
llm --tune Sage            # unique alias/substring, skips fzf
llm --tune Sage --dry-run  # print the llama-server + tuner command, run nothing
llm --tune Sage --max-mib 4096   # cap the cache size the tuner explores
```

It builds the same `llama-server` command `run_model` would use (defaults + RAM knobs +
the model's field 3, minus any existing `--moe-cache-*` value), adds `-cmoe` when the
entry has no `-ncmoe`/`-ot`, and runs the tuner: 2 cache sizes × 3 cpu shares, a time
model fitted from `predicted_ms`, then a predicted table for the cache sizes that fit on
the device. Runs are cached in `cache/moe-tune/<alias>/` and reused when the command is
unchanged, so a re-run only redoes what is missing.

Afterwards it prints the measured `--moe-cache-mib N --moe-cache-cpu-share S` and offers
to write it into that model's line in `llm_models.txt` (stale `--moe-cache-*` values are
replaced, `-cmoe` is added if it was missing, every other field/line is untouched).
Mainline only: `ikllamacpp` has no MoE cache. Tuner path override: `MOE_TUNE_SCRIPT`.

**Replay phase.** The tuner does not only benchmark: it re-simulates the C++ MoE cache in
pure Python (`replay()`) once per candidate, 4 cache sizes × 6 cpu shares = 24 full passes
over the recorded routing trace, which is 2–3 min of **one** core for a 2k-token
calibration (it shows up as python at 100 % right after the last server run, or
immediately on a re-run with cached runs). Those passes are independent, so `--tune` runs
the tuner unmodified but wraps `replay()`: all shares of one cache size are simulated in
a `fork` pool and memoised (`≈30 s` instead of `2m43` on this 6-core box, same table, same
recommendation, ~1 GB peak across workers). No patch, no copy of the tuner: the wrap is
keyed on `inspect.signature(replay)` and passes every call straight through if upstream
changes the argument names, and `LLM_TUNE_JOBS=1` (or a non-fork platform) disables it.

### Metadata overrides (`kv-override.sh`)

`--override-kv` replaces GGUF metadata keys at load time, no retrain and no re-convert.
`kv-override.sh` lists the scalar keys of a model (a path or an `llm_models.txt` alias)
and builds the final string:

```bash
./kv-override.sh Inkling-2-Mini-Unbound                       # fzf multi-pick, asks values
./kv-override.sh <model.gguf> --list                          # key type value
./kv-override.sh <model.gguf> inkling2_loop.loop.count=2 \
  inkling2_loop.expert_used_count=4                            # direct, no UI
# -> --override-kv inkling2_loop.loop.count=int:2,inkling2_loop.expert_used_count=int:4
```

Paste the line into the model line (field 3 of `llm_models.txt`) or pass it to
`llama-server`/`llama-cli`. Examples that work on this box: Qwen4-35B-A3B routes 8 of
256 experts per token (`expert_used_count`, k=16: measured -10% output tokens and -16%
tok/s on CPU/disk-bound experts, the post's -47% was SWE-bench agents; the accuracy
rescale "Eq. 4 alpha" is not in llama.cpp), Inkling reuses its layers
`inkling2_loop.loop.count=3` times (`loop.start`/`loop.end` mark the reused block),
`attention.qk_clip`, `log_scale_alpha`, `expert_weights_scale` etc. are plain floats.

Limits: scalar types only (`int`, `float`, `bool`, `str`; array keys are skipped since
`--override-kv` cannot set them; a scalar broadcast to a per-layer array works when the
loader uses `get_key_or_arr`, e.g. `expert_used_count`), no commas in string values, and
llama.cpp keeps the **first** value it sees for a key - so if the model line already has
a `--override-kv` for the same key, remove one of them.

### Deferred preload (`llm -s` → Memory / RAM → `11`)

`RAM_DEFER_PRELOAD=1` loads the model pages on demand through an `LD_PRELOAD` shim
(`shims/lazyload.cpp` in this repo), so the server listens right after the weights are
mapped and the first prompt pays for the reads instead of the startup:

| Qwen4-35B-A3B-Unbound, `--device none`, cold page cache | start to `/health` ok | disk read at start |
|---|---|---|
| stock | 88-96 s | 16.4 GiB |
| `RAM_DEFER_PRELOAD=1` | 9-11 s | 590 MiB |

The wrapper already runs `--load-mode mmap --lazy-mode on`; without the shim the mmap
loader still prefetches: `MAP_POPULATE` plus `madvise(WILLNEED)` over the whole file
(~175 MiB/s on the USB drive, 90 s for 15.5 GiB). On top of that the server decodes 2
tokens at startup (`common_context_can_seq_rm()`, to test partial sequence removal),
which faults in the MoE experts of those tokens (7.8 GiB here, +46 s). Qwen4-Unbound's
38 GiB PLE shard is not read either way, `--lazy-mode on` already keeps it on disk.

The shim does both, no llama.cpp source change (survives `llm -u`):

- `mmap()` drops `MAP_POPULATE`, `madvise()`/`posix_madvise()` ignore `WILLNEED`
- `common_context_can_seq_rm()` returns `FULL` without the decode when
  `llama_n_rs_seq() == 0` and the model is recurrent or hybrid (`llama_model_is_recurrent()`
  / `llama_model_is_hybrid()`). Only possible answer for those models; dense attention
  models still run the real probe. The interposer rides on the mangled name
  `_Z25common_context_can_seq_rmP13llama_context`, if upstream changes the signature it is
  simply not called and the old wait comes back.

Source and build: `$BASE_DIR/shims/lazyload.cpp` is fetched once from `SHIM_URL`
(raw.githubusercontent.com/MYKY-open/llm/main/shims/lazyload.cpp, override with
`LLM_SHIM_URL`), built with `$LLM_CXX` into `$BASE_DIR/shims/lazyload.so` (rebuilds when
`SHIM_VERSION` in the script changes or the source is newer), and put into `LD_PRELOAD`
for the llama binaries only: `run_pinned` (server + CLI) and the `--tune`/`--mtp`
tuners. The shim touches the model file only; a download or build failure logs a warning
and the launch runs without it. `ikllamacpp` builds have no
`common_context_can_seq_rm` symbol, so there only the prefetch part applies.

Not a win when the load mode is not mmap: `--load-mode none`/`mlock`/`dio` copy the file
into RAM regardless, and a model that fits in the page cache is read at full speed
anyway (the prefetch is not the bottleneck then, only the 2-token probe is skipped).

Page-fault reads follow the block device readahead: on the USB drive here
`/sys/block/sdc/queue/read_ahead_kb` was 2048, so every faulted page pulled 2 MiB and one
token (8 experts x 40 layers = 0.3 GiB + 1.9 GiB dense) read 5.9 GiB. 256 KiB is the
sweet spot on this box (32 KiB drops throughput to ~55 MiB/s, 2048 reads 2x the bytes):

| read_ahead_kb | 1-token prompt | 28-token chat prompt |
|---|---|---|
| 2048 | 38.0 s / 5.9 GiB | 94.5 s / 13.6 GiB |
| 256 | 23.6 s / 3.1 GiB | 75.5 s / 9.6 GiB |
| 32 | 44.9 s / 2.4 GiB | 99.6 s / 6.1 GiB |

`echo 256 | sudo tee /sys/block/sdc/queue/read_ahead_kb` (and the `dm-1` luks node; not
persistent, needs a udev rule). The first prompt still reads every expert its tokens
route to, and a few hundred tokens route to all 256 per layer: the shim moves the read
from startup to the first prompt, it does not remove it.

### Settings (`llm -s`)

The settings menu is split into five submenus instead of one flat list:

- **1) Sampling** — presets, temperature, top-p/k, min-p, typical, XTC, mirostat, dynamic
temperature, presence/frequency/repeat penalties.
- **2) MTP / DSpark / Speculative** — speculative type, draft model path (`-md`), draft
`n-max`/`n-min`/`p-min`/`p-split`, `--spec-draft-sampling greedy|probabilistic`,
`--[no-]spec-draft-backend-sampling`, `--spec-draft-n-ubatch`, `--spec-draft-threads`,
and draft MoE on CPU (`-cmoed`). Covers the MTP/DSpark knobs the autotuner does not
touch, including the DSpark confidence cutoff (`p-min`).
- **3) Context & KV Cache** — context size, flash attention, main KV quantization
(`-ctk`/`-ctv`, default `q8_0`) and draft/MTP/DSpark context quantization
(`-ctkd`/`-ctvd`, default `q8_0`).
- **4) Memory / RAM** — existing repack, prompt cache, context checkpoints, idle unload,
projector-in-RAM, deferred preload (`RAM_DEFER_PRELOAD`, see above), plus the GPU MoE knobs below.
- **5) Perf / Batching** — `ubatch size` (`S_UB` → `-ub`, physical batch; 0 = backend
default: ik 512, mainline 1024), `batch size` (`S_BATCH` → `-b`, logical batch; 0 =
llama.cpp default), `threads` (`S_THREADS` → `-t`/`-tb`, 0 = auto one per physical core;
also re-pins taskset and re-exports OMP/BLIS thread vars), and `parallel slots`
(`S_PARALLEL` → `--parallel`, 0 = 1). Explicit `S_UB`/`S_BATCH` also win over the
embed-model auto-bump to 4096.

**GPU MoE optimisation (6–10 in Memory / RAM), mainline `-cmoe` mode.**

- `6) GPU MoE optimisation` (`GPU_MOE_OPT=1`) emits `-cmoe --moe-cache-cpu-share 0`:
  experts stay in host RAM, the hot ones are kept in a VRAM cache. The share is pinned to
  0 on purpose — once the cache is sized so most experts hit, computing missed experts on
  the CPU costs more than uploading them (Qwen4-35B-A3B, cache 4368 MiB: share 0 →
  24.8 t/s, share 0.95 → 18.6 t/s; on a small cache the CPU share can still win).
- `7) MoE target` (`GPU_MOE_TARGET`, `cache` | `ctx`) says which of the two numbers is the
  lever; the other side is derived:
  - `cache` (default): `8) MoE cache MiB` (`GPU_MOE_CACHE_MIB`, 2048) → `--moe-cache-mib
    N`. Leave `-c` out of the model line and llama.cpp picks the context that still fits
    next to the cache (Qwen4-35B-A3B, 4000 MiB + `-fitt 200` → n_ctx 98560).
  - `ctx`: `9) MoE ctx tokens` (`GPU_MOE_CTX`, 0 = off) → `-c N` plus `--moe-cache-fit`,
    which lets llama.cpp pick the cache that fills what is left (mainline 2026-12-17+;
    on an older binary it falls back to `--moe-cache-mib`). Use this when you need a
    given context, e.g. 16000 tokens: the cache still gets the rest of the VRAM.

Both `GPU_MOE_OPT` levers are keyed on `model_kind()` (the GGUF header is scanned for
`ffn_*_exps`): a dense model gets no `-cmoe`, no `--moe-cache-*` and no MoE `-c`, so
the ctx target cannot force its KV budget onto a dense model. For dense models the
`3) Context Size` setting still applies, and `-fitt` stays as before.
- `10) Fit target MiB` (`GPU_FIT_MIB`, default 200) → `-fitt N`, a global default that
  leaves N MiB of device memory free (0 = off; a per-model `-fitt` in field 3 still wins).

Do not write `-c 0` in a model line: it means `n_ctx_train` (1M on Qwen4) and disables the
fit's context reduction — measured 4.5 t/s with `-c 0 -fitt 100 -cmoe`. `ikllamacpp` gets only `-cmoe
--moe-cache-mib N` (no cpu-share, no `-fitt`).

Global draft settings are emitted even when the global `S_SPEC_TYPE` is `none`, so
they still apply to per-model MTP/DSpark lines written by `llm --mtp`; settings that
match the script defaults emit no extra flags (draft KV `q8_0` is the default and is
emitted). `R) Save & Run Model` rebuilds the full launch defaults with the new values
before opening the model picker. Old `llm_settings.conf` files are migrated in place:
missing keys get safe defaults on load and are written on save.

### MTP tuning (`llm --mtp`)

Attach an external MTP draft GGUF to a model, tune its speculative draft budget, and
save the winning flags into that model's line in `llm_models.txt`:

```bash
llm --mtp                     # prompt for MTP file -> keep/move -> fzf model picker -> tune
llm --mtp Swift --file mtp.gguf   # skip prompts: model query + MTP path
llm --mtp Swift --file mtp.gguf --dry-run
llm --mtp Swift --file mtp.gguf --no-pmin    # skip the p-min refinement phase
```

It prompts for the MTP file path, offers the same `[M]ove to storage / [K]eep in place`
choice as the model scanner (default move to `$modelstorage`), then picks the model
and runs a thorough benchmark sequence:

- **baseline** — same model args with MTP off, for the speedup reference
- **sampling mode compare** — `greedy` vs `probabilistic` draft sampling at `n=1`,
  then the other mode is re-checked at the winning `n-max`; probabilistic usually
  helps at non-greedy temperatures. At effective request temp <= 0 the server
  disables rejection, both modes are identical, so the compare is skipped and
  greedy stays selected.
- **full n-max sweep** — every value `1..8` (`--max-nmax N` to extend) at `p-min=0`;
  no hill-climb early stop, so one noisy point cannot hide the optimum; if the winner
  lands on the boundary, the sweep auto-extends upward until it stops improving
- **adaptive p-min refinement** — at the winning `n-max > 1` with greedy sampling,
  tests `--spec-draft-p-min` `0.25/0.5/0.75`, then refines around the best with
  ±0.125, keeping `p-min` only if it beats `0` (skipped for probabilistic sampling,
  where p-min truncates sampled drafts)
- **n-max neighbour check** — at the winning `p-min > 0`, re-checks neighbouring
  `n-max` values to catch p-min/n-max interaction
- **backend sampling compare** — draft sampler on backend vs CPU at the winner
  (`--spec-draft-backend-sampling` / `--no-spec-draft-backend-sampling`)

Every candidate is a short-lived `llama-server` on a free localhost port, measured
through `/completion` across 3 fixed prompts (explanation+code, prose/dialogue,
arithmetic/summary), 2 repeats each, 192 generated tokens each by default
(`--tokens`/`--reps` override), with a 64-token warmup, fixed seeds, `ignore_eos`,
prompt cache off and `predicted_per_second` / `draft_n_accepted` timings (median of
the measured runs per candidate). Context is capped at `--ctx 8192` for tuning and
the multimodal projector is skipped because it only adds load time and does not
affect text MTP acceptance (`--ple` model shards are kept). KV quantization is not
varied by the tuner: it uses the configured values (main and draft both `q8_0` by
default). Logs land in
`cache/mtp-tune/<alias>/`. Each line prints tok/s, draft acceptance and its speedup
over the MTP-off baseline; the final summary prints baseline tok/s, winner tok/s and
`Speedup: Nx (+P%)`. The winner (`-md <mtp> --spec-type draft-mtp
--spec-draft-n-max N --spec-draft-sampling greedy|probabilistic`, plus
`--spec-draft-p-min P` when useful and the chosen backend-sampling flag) is shown
against the current line and offered for writing after confirmation; stale
`-md`/`--spec-type`/`--spec-draft-n-max`/`n-min`/`p-min`/`sampling`/backend-sampling
flags are replaced, all other flags stay.
Mainline only (`ikllamacpp` translates MTP flags for launch but has no tuning path).

Build options (CUDA/Vulkan/SYCL, static vs shared, etc.) are not hardcoded: `llm -C` opens ccmake on the build dir, then rebuild with `llm -c` (or wipe first with `llm -Re`).

Compiler: **clang when installed**, gcc as fallback (`LLM_CC`/`LLM_CXX` override both).
Measured on this box (gcc 16 vs clang 23, same tree/flags, paired A/B): MiniCPM-35B-A3B
pp +12 %, tg +8 %; ling-3.0-tiny pp +29 %, tg +16 %; end-to-end +11 %. Same ISA
(`-march=native` → znver3 + AVX2/FMA for both) and identical output — clang just emits
~2× the FMA/AVX2 dot-product instructions in `libggml-cpu.so`. Switching compiler wipes
`build/` (full rebuild).

## Usage

Launch the interactive TUI:
```bash
llm
```
Select a model with `fzf`, auto-calculate VRAM offload, and select your target frontend mode.

### Standalone / Direct Launch
```bash
llm -ma             # Launch MykyAgent (connects to local or remote server)
llm -ma 192.168.1.50 # Connect MykyAgent to remote llama-server
llm -fh             # Launch Freehand (uv tool install, openai-chat -> local llama-server)
llm -fh 192.168.1.50 # Connect Freehand to remote llama-server
llm -pi             # Launch Pi coding agent
llm -he             # Launch Hermes agent
llm -u              # Upgrade llama.cpp, engines, and installed frontends
llm -s              # Settings hub: Sampling / MTP-DSpark / Context-KV / Memory-RAM / Perf
#                      Sampling: temp, top-p/k, min-p, typical, XTC, mirostat, dyn temp, penalties,
#                                P) presets: greedy | normal | xtc | mirostat | star | trim
#                      MTP / DSpark: spec type, draft path, n-max/min/p-min/p-split, draft sampling,
#                                    backend sampling, draft ubatch/threads, draft MoE-on-CPU
#                      Context & KV: context size, flash attention, main KV K/V + draft KV K/V quant
#                      Memory / RAM: repack, prompt cache, checkpoints, idle unload, projector, GPU MoE, fit
#                      Perf / Batching: ubatch (-ub), batch (-b), threads (-t/-tb), parallel slots
llm -b              # Switch active llama.cpp backend
```
