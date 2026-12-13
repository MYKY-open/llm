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
`llm -s` → `20) Memory / RAM` → `5) Projector in RAM`, or `RAM_MMPROJ_CPU="0"` in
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
llm -s              # Interactive sampling settings (temp, top-p, min-p, etc.)
#                      P) applies a sampler preset: greedy | normal | xtc | mirostat | star
#                      21/22) dynamic temperature: --dynatemp-range / --dynatemp-exp
#                      (base temp +/- range scaled by entropy: cool when sure, hot when lost)
llm -b              # Switch active llama.cpp backend
```
