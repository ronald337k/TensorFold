# Looped-Qwen3.8-Flash-Next adapter in TensorFold: notes

All code here was written against sources I read. **Nothing has run on a GPU.** The box has no GPU. The CUDA kernels compile to a cubin, and the Zig engine builds. Only the host and CPU math is tested.

## Sources (pinned)

| What | Where | Commit |
|---|---|---|
| TensorFold | github.com/ashhart/TensorFold, branch `main` | `f38491ee6bc12b856d409917e5fc4a8b2ca1f3a0` (the base for the patch) |
| Reference | github.com/alesha-pro/Strata, branch `feat/looped-qwen4exp` | `aebf1cfa9b408e11e967a2c99fe2da5440665908` |
| Adapter | huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next (`ckpt_final.safetensors` plus its sidecar json) | `6dd1db3e9e66ae80e29cfc816f604cc0960e0cec` |

Working copies on the box:
- `/workspace/looped/tensorfold`: a clean base clone.
- `/workspace/looped/tf-loop`: a git worktree on branch `looped-adapter` that holds all the edits.
- `/workspace/looped/strata`
- `/workspace/looped/hf`

Patch: `/workspace/looped/tensorfold-looped-adapter.patch`. It is a `git diff` against `f38491ee…` and applies with `git apply` on a clean checkout of that commit.

## Adapter structure (from the checkpoint and sidecar)

The checkpoint holds 863 F32 tensors. The sidecar nests its keys under `loop_config`:
- mode `gated_workspace`
- core layers `[16,32)`, 16 steps
- `coda_lora_layers` 8, applied to layers 32..39
- LoRA rank 16, alpha 32
- entry and mixer rank 128
- `t_max` null
- `num_passes` 4. The README calls T=2 the usual setting.

Tensor families:
- `workspace_entry.{norm_s.weight, norm_a.weight, entry_a, entry_b, g_state_base, g_mix_base, g_state_pass, g_state_rem, g_mix_pass, g_mix_rem}`: HCWorkspaceEntry.
- `core_steps.{i}.mixer.{norm.weight, mix_a, mix_b, gamma, delta_kappa, gamma_pass, gamma_rem, dkappa_pass, dkappa_rem}`: HCCrossPassMixer, one per core step.
- `core_steps.{i}.layer.<target>.{lora_a, lora_b, pass_delta, rem_delta}`: per-pass LoRAs on core layers.
- `coda.{j}.<target>.{lora_a, lora_b}`: coda LoRAs with no pass gates.
- `dflash_bridges.*`: 9 tensors that are not used for serving and are ignored.

The LoRA targets map to TensorFold matmuls as follows. The suffix is the HF module path.

| Adapter suffix | TensorFold site | Columns touched |
|---|---|---|
| `linear_attn.in_proj_qkv / _z / _b / _a` | the GDN fused projection `s.proj` (bf16), layout qkv \| z \| b \| a | `[0,conv)`, `[conv, conv+nv*dv)`, then b, then a |
| `linear_attn.out_proj` | the GDN out lane, fp32 split-K slice 0 of `s.part` | all of `dims` |
| `self_attn.q_proj / k_proj / v_proj` | the attention projection `pa` (bf16), layout q+gate (12288) \| k (512) \| v (512) \| indexer | q+gate, k, v |
| `self_attn.o_proj` | the attention out lane, `s.part` slice 0 | all of `dims` |
| `mlp.gate` | router logits `s.router_l`, fp32 `[rows, experts+1]` | the first 512 columns |
| `mlp.shared_expert.{gate,up,down}_proj` | the shared expert is recomputed on those layers and written to y slot `slots-1` | all of `dims` |

The fold counts are 210 LoRA hooks for T=2 and 350 for T=3.

## Semantics (verified against vLLM `layers.py` and `modeling_looped_qwen4_exp.py` in Strata)

- **Layer order:** prelude 0..15, then core 16..31 repeated T times, then coda 32..47 (the model has 48 layers; coda LoRAs sit on 32..39 only). PLE is added only in the prelude, at `ple_layer`=1.
- **Gate conditioning:** for pass p (0-based), `p_idx = p-1` and `rem_idx = T-1-p`, clamped. The gates are `base + pass[p_idx] + rem[rem_idx]`. They are folded on the host for each pass.
- **Entry:** applied at core step 0 of passes p≥1:
  `x = af + tanh(gs)*(ns*rms_per_stream(anchor) - af) + gm*((norm_s|norm_a)@A^T@B^T)`.
  The anchor is the hidden state entering core pass 0.
- **Mixer:** applied at core step i of passes p≥1: `x = x + dk*x + g*delta(x, m_prev)`. `m_prev` is the previous pass's final core output. It is fixed for the whole pass.
- **LoRA:** `y += (x A^T)(B*(gate*alpha/rank))^T`. On bf16 sites the delta is rounded to bf16 before it is added, matching vLLM fp32_eval.
- **Unused pieces:** LoopCD with omega=0 is the identity, and the riccati guard defaults to 0. Neither is implemented.
- **Per-pass state isolation:** each core pass has its own GDN conv/state and its own attention KV caches. They are extra entries appended to each `Seq`'s per-layer arrays. Per-pass slice views pick them.

## Gating and T=1

- With no `--loop-adapter`, every new branch is behind `self.m.loop == null` or `self.lora == null`. The stock path runs unchanged. The only diff in the stock per-layer loop is a pointer test.
- `--loop-passes 1` does not load the adapter at all, so the output is stock by construction.
  - **Correction:** earlier notes said this differs from vLLM. It does not: vLLM also skips the adapter at T=1, and coda LoRAs are applied only when T>1 (Jason Titus's MLX/CUDA ports agree).
  - Bit-identity is verified on the DGX Spark (see Hardware results).
- If `--loop-adapter` is given without `--loop-passes`, T defaults to 2. The accepted range is 1..8.

## Refused combinations (startup error rather than wrong output)

These are refused when an adapter is loaded (MTP drafts were refused up to v0.1; v0.2 serves them, see below):
- tensor parallel (tp≠1)
- slide
- KV paging (`TF_FLASHNEXT_KV_PAGES`)
- the decode graph (`TF_FLASHNEXT_DECODE_GRAPH`)
- pockets (taught folders)
- a prompt cache. `--prompt-cache-gib 0` must be explicit, because the default is a nonzero budget.
- `--learn-conversations`
- a non-Flash-Next family
- `--loop-passes` without `--loop-adapter`

These are disabled or blocked at runtime:
- The lane parts pool is switched off.
- Snapshot save returned `LoopAdapterKeepsNoPrompts` (v0.1–v0.3.2). Removed in v0.4: prompt states carry the extra slots (see "Prompt cache with the adapter (v0.4)").
- The per-pass loop refuses keep hooks, moe_add, collectives and in-pass marks.
- The batched lanes attention path turns itself off, because `useAttn` requires `seq.kc.len <= layers/4` and the extended arrays are longer. Attention then runs lane by lane through `attnRows`, which reads `self.seq` (the per-pass view).

## File-by-file changes (paths under the repo)

New:
- `zig/src/families/flashnext/loop_adapter.zig`: sidecar parser, safetensors reader, per-pass gate fold, layer schedule, per-pass slot math.
- `zig/src/families/flashnext/loop_adapter_ref.zig`: CPU reference functions (grouped RMS norm, workspace entry, cross-pass mixer, LoRA add).
- `zig/src/families/flashnext/loop_adapter_test.zig`: host tests (sidecar, layer order, slots, fold and CPU reference).
- `zig/flashnext_loop_adapter_check.zig`: an executable that folds the real checkpoint and dumps fp32 inputs and outputs for numpy comparison.
- `tools/looped/loop_adapter_reference.py`: an independent numpy reference written from the vLLM code.
- `zig/kernels/cuda/flashnext_loop.cu`: kernels `fn_loop_rms`, `fn_loop_down_bf16/f32`, `fn_loop_up_bf16/f32`, `fn_loop_entry`, `fn_loop_mixer`, `fn_loop_swiglu`.
- `zig/src/families/flashnext/cuda_loop_state.zig`: device-side Loop (LoRA/entry/mixer buffers, scratch, slot offsets).
- `zig/src/families/flashnext/cuda_loop.zig`: `attach` (validate, fold, upload, load module, load a separate shared-expert copy for LoRA layers) plus `refusal` and `streamBytes`.
- `zig/src/families/flashnext/cuda_loop_pass.zig`:
  - the looped layer loop (a duplicate of the stock per-layer body with per-pass seq views)
  - entry and mixer application
  - hooks `gdnProj`, `attnProj`, `outProj`, `router`, `shared`
- `zig/src/families/flashnext/cuda_batch_gdn_launch.zig`: the GDN front/chain moved unchanged out of `cuda_batch.zig` to keep it under the 600-line rule.
- `zig/build/flashnext_loop_host.zig`: build steps `test-flashnext-loop-adapter-host` and `flashnext-loop-adapter-check`. The second installs `zig-out/bin/flashnext-loop-adapter-check`.

Modified:
- `build.zig`: wires in `flashnext_loop_host`.
- `zig/build/cuda_kernels.zig` and `zig/src/cuda/kernels.zig`: register the `flashnext_loop` module.
- `cuda_batch.zig`: adds the `Pass.lora` field and five hook calls, each a no-op when `lora == null`. `chunk` dispatches to `loop_pass.layers` when a loop is loaded.
- `cuda_batch_state.zig`: adds `Model.loop`.
- `cuda_prompt.zig`: adds `Engine.loop` (init, deinit, model). The `Seq` array lengths gain the loop's extra linear and attention slots, which are 0 with no loop.
- `cuda_lanes.zig`, `cuda_lanes_load.zig`, `cuda_lanes_snap.zig`: options, attach, parts pool off, stream bytes, snapshot refusal.
- `server/cli.zig`, `cli_args.zig`, `cli_gpu_flags.zig`: `--loop-adapter <path>` and `--loop-passes <T>`.
- `core/engine_api.zig`, `native/cuda_options.zig`, `native/cuda_refusal.zig`: plumbing and refusals.

## Verified

- **Baseline build:** `zig build native` at the base commit, EXIT 0.
- **Patched build:** `zig build native -j2`, EXIT 0 (logs `build-patch.log`, `build-patch3.log`; the final binary, 22:50 MST, contains the loop flags and kernels). `zig build test-flashnext-loop-adapter-host flashnext-loop-adapter-check` succeeds.
- **Patch:** 28 files, +2066/-55; `git apply --check` is clean on a fresh f38491ee worktree; sha256 `4bc8fbb86fab066b027fffeda320f2d4ee99eecb13a0a3d4f2cb9fa332ae35f9` (supersedes `94e96916…`, which had the shared-expert bug below).
- **Not run:** the repo-wide `zig build test`, unit tests for the new CLI flags and refusals (none were added), and `tools/pr_check.py`.
- `zig fmt --check build.zig zig` is clean. `tools/zig/lean_check.py` reports nothing in the touched or new files.
- **Host tests:** `zig test loop_adapter_test.zig` passes 4/4: sidecar parsing, layer schedule, slot math, gate fold, and CPU reference vs closed-form values.
- **Real-checkpoint check:** the Zig fold and CPU reference were compared with an independent numpy reference written from the vLLM code on the actual `ckpt_final.safetensors`. Coverage was entry, mixers at core steps 0/5/15, LoRA and coda probes, for T=2 and T=3. Result: 33/33 within tolerance, worst relative error 1.46e-6. Outputs are in `/workspace/looped/work/check_out`.
- **CUDA build:** `flashnext_loop.cu` compiles with nvcc 13 for `-arch=sm_121`, the DGX Spark GB10 target, using the repo's kernel flags.

## Not verified

- **On GPU:** the entry and mixer kernels were not compared numerically with the CPU reference on device; T=2 output was not compared with vLLM/Strata (the FP8 reference does not fit the Spark). Concurrency (2+ streams), long/multi-chunk prompts and memory admission were not tested.
- **Split-K out projection:** the LoRA delta goes into slice 0 of `s.part`. I assumed the writeback sums slices with slice 0 at row stride `dims`, as read in the writeback code. Native-weight (`native_part`) paths were not traced end to end.
- **Shared-expert recompute:** on LoRA layers it uses bf16 intermediates and the generic lane matmul; the down projection's bf16 output is widened to fp32 before its LoRA delta and the slot copy. The result can differ by rounding from the stock fused shared-expert kernel on those layers (only when an adapter is loaded).
- **Residual precision:** the residual stays bf16 (vLLM-like). Strata keeps an fp32 residual. Small drift vs Strata is expected.
- **Memory admission:** the extras are counted only through `stream_bytes`. A tight `--context` or stream count may admit fewer streams than the logs suggest.
- **Machine profiles:** a profile that sets `TF_FLASHNEXT_KV_PAGES` or the decode graph will trip the refusal. That is intended, but users will need to unset them.

## DGX Spark test plan

1. `git apply tensorfold-looped-adapter.patch` on `f38491ee`, then `zig build native` and `zig build test-flashnext-loop-adapter-host`.
2. **Stock regression:** serve stock Flash Next twice with the same greedy prompt set (temperature 0, `--no-drafts`, `--prompt-cache-gib 0`):
   - (a) the base binary
   - (b) the patched binary without `--loop-adapter`
   - (c) the patched binary with `--loop-adapter <ckpt> --loop-passes 1`

   Token ids and logits must match exactly.
3. **T=2 smoke:** add `--loop-adapter /path/ckpt_final.safetensors --loop-passes 2 --no-drafts --prompt-cache-gib 0`. Check that startup logs the attach (hook counts 210/350), that there are no CUDA errors, and that the text is coherent.
4. **Numerics vs Strata or vLLM:** run the reference engine (Strata `feat/looped-qwen4exp`, or vLLM with its looped model) at T=2 on the same prompts. Compare the top-1 agreement and the logit KL over the first ~64 tokens. Expect close but not exact agreement (bf16 vs fp32 residual, kernel rounding).
5. **Isolation:** run 2 or more concurrent streams at T=2 and compare each with its single-stream output. This catches per-pass slot or lane-view bugs.
6. **Long context:** prompts longer than one prefill chunk (multi-chunk) and longer than the GDN chunk thresholds (n≥64 fused path).
7. **Optional per-layer probe:** dump `s.h` after core pass 0/1 for one prompt and compare it with `loop_adapter_reference.py` fed the same input.

## Open issues

1. **GPU validation is partial.** See Hardware results: T=1 identity and coherent T=2 on a DGX Spark, but no comparison against a reference engine.
2. ~~Coda LoRAs at T=1~~: not an issue; vLLM skips them at T=1 too.
3. **Missing features with an adapter:** MTP drafts, paging, tp, slide, decode graph, prompt cache, snapshots and the lanes attention fast path. Throughput will be below stock beyond the expected T× core cost.
4. **Duplicated per-layer body:** `cuda_loop_pass.layers` duplicates the stock per-layer loop body. Upstream changes to that body must be mirrored. A shared helper would be cleaner, but it needs a refactor of `cuda_batch.zig`, which is at its line budget.
5. **Separate shared-expert copy:** LoRA layers load their own copy of the shared-expert weights, which costs extra memory. A fused LoRA-aware shared-expert kernel would remove it.
6. **Unread or unsupported tensors:** `dflash_bridges.*` are ignored, and LoopCD (omega≠0) and the riccati guard are not implemented. They are not needed for this checkpoint's config.
7. **No upstream review:** the patch has not been pushed and no PR has been opened. `tools/pr_check.py` was not run against a remote base.

## Hardware debugging (DGX Spark GB10, sm_121, CUDA 13.1, 2026-12-02)

Base model: TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP snapshot 2b170fa6 (MLX 4-bit, not BF16). Adapter: alesha-pro/Looped-Qwen3.8-Flash-Next rev 6dd1db3e. Flags: `--context 8192 --temperature 0 --no-thinking --no-drafts --prompt-cache-gib 0`.

### Root cause of garbage at T=2 (patch 94e96916)

`cuda_loop_pass.shared()` recomputes the shared expert on LoRA layers (core L16..31 in passes ≥1, coda L32..39). Its down projection called `self.lane(act, xs, sh.down, s.dummy, out, n, 1)`: the fp32 result buffer was passed as `part` and `s.dummy` as `out`. With one K slice (sk==1) the lane kernel writes **bf16 to `out` only**; `part` receives fp32 slices only when SK>1. So the fp32 buffer copied into the shared-expert slot (slot `slots-1` of the mode-2 writeback) was never written (stale scratch), and the real result went into `s.dummy`.

Evidence (debug probes, `TF_FLASHNEXT_LOOP_DEBUG`):
- probe `recompute_rms` was a constant 0.2834 at every layer and pass, versus the stock slot's 0.017–0.165; the sh_down LoRA probe's `base_rms` was the same constant 0.2834.
- Bisection with masks: every mask that kept the recompute (0, 1026, 256, 264, 265, 267, 488, 2538) gave garbage ("securing securing…", "elij…", spaces). Every mask with `no_shared` (376, 440, 472) was coherent.
- Masks that check the rest of the machinery: 1042 (pass 0 + coda, no LoRAs, no recompute) reproduced stock 48/48 tokens on all 4 prompts, so the duplicated layer body is exact. 283 (anchor reset, pass 1 with no LoRA/mixer/coda/shared changes) also reproduced stock 48/48, so the per-pass caches and seq views are bit-exact.

### Fix

- `cuda_loop_pass.zig` `shared()`: the down projection writes bf16 into a new scratch `sh_out16` (`out`, with `s.dummy` as `part`, sk=1, and it errors with `LoopAdapterSharedSlices` if the lane picks more slices). A new kernel `fn_loop_widen` widens it to the fp32 buffer, then the sh_down LoRA delta and the slot copy proceed as before.
- `cuda_loop_state.zig`: `Fns.widen`; scratch `sh_out16` (bf16 [rows, dims]).
- `flashnext_loop.cu`: `fn_loop_widen` (bf16 → fp32 copy).
- `cuda_loop.zig`: resolves `fn_loop_widen`; loads the debug mask at attach.

### Debug switch (kept in the patch, off by default)

`TF_FLASHNEXT_LOOP_DEBUG=<mask>` (rule in `platform/environment.zig`, code in `cuda_loop_debug.zig`): 1 no core LoRA, 2 no coda LoRA, 4 no entry, 8 no mixer, 16 no shared recompute, 32 no router LoRA, 64 no out-proj LoRA, 128 no in-proj LoRA, 256 anchor reset (pass p≥1 starts from the anchor without entry), 512 probes (per-layer RMS on stderr; forces writeback), 1024 skip extra passes, 2048 shared recompute without LoRA, 4096 re-read the mask from `/tmp/tf_loop_debug` on every forward (for bisecting without restarts). Remove it before upstreaming if unwanted.

### Hardware results (fixed binary)

Same 4 greedy prompts as the earlier run (sky, first ten primes, fib function, Romeo and Juliet summary), 160 max tokens; speed = 3 runs × 256 tokens, single stream.

- **Stock repeatability:** the stock binary run again reproduced its earlier tokens exactly (4/4).
- **T=1 (`--loop-passes 1`) vs stock:** identical token ids and texts on all 4 prompts (90/160/160/101 tokens); decode 36.57/37.12/37.02 tok/s, same as stock. The old build matched too, so the fix did not disturb T=1.
- **T=2:** coherent and deterministic. Sky matches stock for 34 tokens then rephrases; primes are listed correctly with a correct sum (129); fib writes a documented function; Romeo gives a correct 3-sentence summary. The old build produced "The sky appears is" and "securing/elij" loops.
- **Decode tok/s (steady runs 2–3):** stock 37.65/37.33 and 37.09/37.06 (second run); T=2 24.44/24.42 (first run 20.96 includes warmup). TTFT 0.08 s vs 0.13 s. T=2 is ≈0.65× stock, consistent with 16 of 48 layers run twice plus LoRA hooks.

### Still open after the fix

- No reference comparison (vLLM/Strata) at T=2; correctness beyond "coherent, plausible" is unproven.
- Entry/mixer kernels not numerically checked on device against `loop_adapter_ref.zig`.
- The shared-expert recompute rounds the down output to bf16 before widening (matches the lane kernel; stock's fused shared path may round differently).
- Concurrency, long prompts, memory admission untested on the Spark.

## Versions

| Version | Commit (tag object) | Base | Content |
|---|---|---|---|
| v0.1 | `486a441ca69a08da5210454be9fc5474f32105c3` (tag `looped-adapter-v0.1` = `268107a3…`) | f38491ee6 | the adapter, shared-expert fix; drafts refused. Verified on the Spark (T=1 identity, coherent T=2). |
| v0.2 | `98f9ba4493abf638d5232846eff93898e09deb9b` (tag `looped-adapter-v0.2` = `fdcfe737…`) | v0.1 | MTP drafts with the adapter. Verified on the Spark 2026-12-02: all identity pairs PASS. |
| v0.3 | `3336799bfa6a36519852bdc9f78917a888fefe83` (tag `looped-adapter-v0.3` = `0e52508d…`) | v0.2 | Start/stop scripts, Spark test kit and notes in-tree. **Engine code is unchanged from v0.2**; reuse `~/tf-setup/releases/v0.2/tensorfold-native`. Listen default was 127.0.0.1. |
| v0.3.1 | `83ea2e4c2fd33ca6459e1c293b901aef42bffeda` (tag `looped-adapter-v0.3.1` = `ba0046ed…`) | v0.3 | `start_looped.sh` listens on all interfaces (`0.0.0.0`) by default; the LAN endpoint is `http://<spark-host>:18080/v1`. Engine still unchanged from v0.2; reuse the same binary. The `looped-adapter-v0.3` tag was left in place. The commit hash in an earlier notes draft (`eb7aa338…`) was wrong and is corrected here. |
| v0.3.2 | tag `looped-adapter-v0.3.2` (this commit) | v0.3.1 | Coding/agent start defaults: context 262144, `--passes` 1, thinking on, official Qwen3.8-Flash-Next sampling, `--max-tokens` 32768, `--instruct-sampling card`, `--greedy` to restore the old temperature-0 / thinking-off behavior. `libtfgrammar.so` (xgrammar v0.2.8) built on the Spark and placed where the v0.2 binary loads it. Engine still unchanged from v0.2. The `looped-adapter-v0.3` and `v0.3.1` tags were left in place. |

| v0.4-rc1 | tag `looped-adapter-v0.4-rc1` (release candidate; `v0.4` is tagged only after the Spark GPU kit passes) | v0.3.2 | Prompt cache with the adapter at every T (extra passes' slots in each state), refusal narrowed to `--learn-conversations` at T≥2, `start_looped.sh` cache on / adapter left off at T=1 / `--loop-guard` / `--tool-think-close` / API key file, host tests, `spark_cache_test.sh`. |
| v0.4 | tag `looped-adapter-v0.4` | v0.4-rc2 | Released 2026-12-03 as the live setup: v0.4-rc binary (built from 2e39a6ba7; later commits change only tools/looped), `start_looped.sh` defaults T=2 + cache on + `--loop-guard` + `--tool-think-close`. The T=2 strict cache-identity gate was **waived by the operator** (see "v0.4 Spark results and the T=2 waiver"). |
| v0.5-rc1 | tag `looped-adapter-v0.5-rc1` | v0.4 | T=2 speed: window, shared-window and rollback CUDA graphs with the adapter (`TF_FLASHNEXT_LOOP_GRAPHS`, default on) and pending DeltaNet rows at T≥2 with a log for each extra slot (`TF_FLASHNEXT_LOOP_LATE`, default on). T=1 unchanged. |
| v0.5 | tag `looped-adapter-v0.5` | v0.5-rc1 | Released 2026-12-03 as the live setup: Spark binary built from `df0980018` (sha256 `0c4d092d…`, `~/tf-setup/releases/v0.5-rc/tensorfold-native`), `start_looped.sh` defaults to that binary. Other defaults unchanged from v0.4 (T=2, cache on, `--loop-guard`, `--tool-think-close`, 262144 / 32768, thinking on, card sampling, 0.0.0.0:18080). GPU kit PASS (see below). |
| v0.6-rc1 | tag `looped-adapter-v0.6-rc1` | v0.5 | `presence_penalty` / `frequency_penalty` on the Flash Next CUDA lanes (OpenAI semantics over the reply's tokens) at every T, with MTP, concurrency, the prompt cache and grammar masks; `TF_FLASHNEXT_PENALTIES` (default on). Also the rank-lifetime host fixture fix (`engine.loop = null`). |
| v0.6 | tag `looped-adapter-v0.6` | v0.6-rc1 | Released 2026-12-03 as the live setup: Spark binary built from `e18a7933a` (sha256 `b1dd153d…`, `~/tf-setup/releases/v0.6-rc/tensorfold-native`), `start_looped.sh` defaults to that binary. Other defaults unchanged from v0.5 (T=2, cache on, `--loop-guard`, `--tool-think-close`, 262144 / 32768, thinking on, card sampling, 0.0.0.0:18080). GPU kit PASS (see below). With this binary, `--instruct-sampling card` serves `presence_penalty 1.5` on thinking-off sampled chats. |

Release files: `/workspace/looped/releases/v0.1/` through `v0.5/` and `v0.6-rc/` (patches, bundle, SHA256SUMS, scripts, notes). Nothing pushed.

## MTP drafts with the adapter (v0.2)

References: vLLM/Strata's looped model drops the `mtp.*` weights (no speculative decoding). Jason Titus's MLX port (`mlx_flash/speculative_flash.py`) does MTP on the looped model: the head reads the hidden state after all T passes, and the verify snapshots and restores every loop cache (the base slots plus the extra passes' slots). v0.2 follows the same semantics in TensorFold's own rollback scheme.

How TensorFold's draft decode works (read from the code):
- The head's input is `hooks.streams`, every row's streams after the last MoE write-back. It is written after the layer loop, so with the adapter it already is the looped model's final state (after the coda). The head's own pass builds its own `Model` without `.loop`, so it never runs the looped order.
- A verify window (`Ops.verify`, or `verifyMany` → `Engine.windows` for several streams) is one forward of 1 + drafts rows with `hooks.keep = &draft.keep`. For each DeltaNet layer the pass saves the projection rows (`keep.proj`) and conv window (`keep.hist`), and writes its end state to a spare (`keep.state_out`) so the sequence's state stays at the window start.
- Whole accept: `Draft.settle` swaps the spares with the sequence's states. Partial accept: `Ops.rollback` → `roll.replay` restores each conv window and replays the kept rows from the saved projections on the start state. Attention rolls back by moving `seq.fed`. The cache rows past it are rewritten later.

Changes:
- `cuda_batch_state.zig`: `Keep.loop: []const Keep`, one Keep per extra pass with only its core DeltaNet layers set.
- `cuda_loop_pass.zig`: the keep refusal is gone; only rollback keeps are accepted (`rollbackOnly`). Pass 0 reads the window's Keep, pass p reads `Keep.loop[p-1]` (`passKeep`), for the lone window and for each lane of a shared one.
- New `cuda_loop_draft.zig` (`Draft.loop`, an `Extra`): per extra slot its saved conv window and projection rows (one block) and its own spare state, and the per-pass Keeps. `settle` swaps the spares with `seq.state[linear_n..]`; `bytes` is added to each stream's admission bytes.
- `cuda_mtp_draft.zig`: `attachLoop` (called in `cuda_lanes.zig` when a drafting stream opens), deinit, and `settle` now swaps only `seq.state[0..linear_n]` (the old full-slice loop would have been an out-of-bounds zip with an adapter).
- `cuda_mtp_roll.zig`: the replay body is factored into `slot()`, and the extra slots replay on their base layer's weights. With an adapter the rollback graph is skipped.
- `cuda_prompt_windows.zig`: window and shared-window graphs run eagerly with an adapter. Their keys hold only the base slots, but the extra states swap at every settle.
- `cuda_lanes_load.zig`: the pending-row log (`TF_FLASHNEXT_KEEP_LATE`) is off at two passes or more (asking for it is refused). T=1 keeps the stock behavior.
- `cuda_loop.zig`: the drafts refusal is removed.
- `loop_adapter.zig` `extraLinear` + host test: the extra slot order (pass-major, core DeltaNet layers ascending), which `Extra.init` also checks against `Loop.linearOffset`.

Verified on the box: `zig build native -j2` EXIT 0 (`build-mtp2.log`); `zig fmt --check` clean; `lean_check` clean on the touched files; `loop_adapter_test.zig` 5/5. These host steps pass: `test-flashnext-rank-graphs-host`, `-window-host`, `-mtp-prefill-host`, `-completion-host` and `-loop-adapter-host`. No CUDA kernel changed in v0.2.

### Hardware results (DGX Spark, 2026-12-02, America/Denver)

Built on the Spark from `looped-adapter-v0.2` (HEAD `98f9ba449…`) with `zig build native -Dsm=121 -Dnvcc=/usr/local/cuda/bin/nvcc -j6`. Binary: `~/tf-setup/releases/v0.2/tensorfold-native`, sha256 `edfd3a014ce4f09fd08816e92d487666aafed167afded8b884fdebf42ec950ad`. Stock binary sha256 `8ce555e113dab1e9998021f2269905665e28ed6e6736136d0d6619f531bf9f87`. Logs: `~/tf-setup/releases/v0.2/results-20261202-1917/` (run 19:17–20:22 MST). Base model MLX 4-bit snapshot 2b170fa6; adapter alesha-pro rev 6dd1db3e. Flags: `--context 8192 --temperature 0 --no-thinking --prompt-cache-gib 0`. Prompts: the 4 greedy ones (160 tokens) plus 3 longer (a ~4k-token multi-chunk prompt at 256 tokens, two 512-token generations). Speed: 3 runs × 256 tokens.

Identity (token ids, all 7 prompts): **PASS** on every required pair.

| Pair | Result |
|---|---|
| v0.2 no adapter, no drafts vs stock no drafts | IDENTICAL |
| v0.2 no adapter + MTP vs stock + MTP | IDENTICAL |
| T=1 no drafts vs stock no drafts | IDENTICAL |
| T=1 + MTP vs stock + MTP | IDENTICAL |
| stock + MTP vs stock no drafts (informational) | IDENTICAL |
| T=2 + MTP vs T=2 no drafts | IDENTICAL |
| T=3 + MTP vs T=3 no drafts | IDENTICAL |

The n-row shared-expert recompute did not break greedy identity. Window/rollback graphs being off with the adapter also did not.

Decode tok/s (client, first run includes warmup) and draft acceptance (server `accepted=a/b` over the whole config, including the long prompts):

| Config | tok/s (3 runs) | Steady | Accepted |
|---|---|---|---|
| stock, no drafts | 29.18 / 37.10 / 36.88 | ≈36.9 | — |
| stock + MTP | 53.77 / 61.85 / 61.84 | ≈61.8 | 1735/2994 = 57.9% |
| v0.2 no adapter, no drafts | 36.78 / 36.87 / 36.87 | ≈36.9 | — |
| v0.2 no adapter + MTP | 61.38 / 61.60 / 61.58 | ≈61.6 | 1735/2994 = 57.9% |
| T=1, no drafts | 36.77 / 36.87 / 36.82 | ≈36.8 | — |
| T=1 + MTP | 61.53 / 61.71 / 61.53 | ≈61.6 | 1735/2994 = 57.9% |
| T=2, no drafts | 21.73 / 24.26 / 24.18 | ≈24.2 | — |
| T=2 + MTP | 35.96 / 39.82 / 39.77 | ≈39.8 | 1728/3069 = 56.3% |
| T=3, no drafts | 17.15 / 18.43 / 18.48 | ≈18.5 | — |
| T=3 + MTP | 31.89 / 33.95 / 33.85 | ≈33.9 | 1751/2891 = 60.6% |

T=2 + MTP is ≈1.64× T=2 without drafts, about 0.64× stock + MTP. Graphs being off with the adapter did not show up as a large gap vs stock MTP at T=1 / no adapter (61.6 vs 61.8).

T=2 + MTP samples match the earlier T=2 no-draft texts: sky (Rayleigh scattering, 113 tokens, stop); primes 2–29 summing to 129 (110 tokens, stop); fibonacci with docstring and doctest `fibonacci(10) = 55` (160 tokens, length); Romeo and Juliet three-sentence summary (99 tokens, stop).

Still open: concurrency (2+ streams) untested with MTP + the adapter; `TF_FLASHNEXT_WINDOW_CHECK` is not wired for the adapter; paging, tensor parallel and the decode graph are still refused; window graphs stay off with an adapter (a later speed opportunity, not a correctness issue on this run).

## Start and stop (v0.3)

There was no general start/stop pair. `~/tf-setup/runcfg.sh` is a test runner (starts, runs a client, then kills the server). `~/tf-setup/serve-looped.sh` is an older one-shot exec (port 8080, `--no-drafts`, a pre-v0.2 binary, context 32768, no tmux, no GPU/port checks). `spark/srv.sh` is a debug helper.

v0.3 adds `tools/looped/start_looped.sh` and `stop_looped.sh` (also `~/tf-setup/` on the Spark):

```
start_looped.sh                  # T=1, MTP on, context 262144, thinking on, official sampling, port 18080, all interfaces
start_looped.sh --passes 2
start_looped.sh --greedy         # old identity-run behavior: temperature 0, thinking off
start_looped.sh --passes 3 --port 18081
start_looped.sh --no-drafts
start_looped.sh --temperature 0.6 --max-tokens 65536
stop_looped.sh
stop_looped.sh --session tf-looped
```

v0.3.2 defaults (for coding/agent work): the v0.2 binary, the MLX 4-bit MTP snapshot, `--loop-adapter ~/models/looped-adapter/ckpt_final.safetensors --loop-passes 1`, MTP on, `--host 0.0.0.0` (all interfaces), `--context 262144 --max-tokens 32768 --thinking --instruct-sampling card --prompt-cache-gib 0 --no-update-check`. Thinking-on sampling is taken from the snapshot's `generation_config.json` (temperature 1.0, top_p 0.95, top_k 20). The script does **not** also pass `--temperature 1.0` on the CLI: serve flags overlay `--instruct-sampling card`, which would force 1.0 on thinking-off chats and defeat the instruct set (0.7 / 0.8 / 20). `--greedy` restores the v0.3/v0.3.1 identity-run flags (`--temperature 0 --no-thinking`). The server is reachable at `http://<spark-host>:18080/v1` (and `http://127.0.0.1:18080/v1` on the box itself). Env or flags override `PORT`, `LOOP_PASSES`, `NO_DRAFTS`, `HOST`, `CONTEXT`, `MAX_TOKENS`, `TEMPERATURE`, `TOP_P`, `TOP_K`, `MIN_P`, `GREEDY`, `THINKING`, `INSTRUCT_SAMPLING`, `SESSION`, `BIN`, `ADAPTER`, `SNAP`. Logs go to `~/tf-setup/logs/<session>.log`.

The client can still override, per request, temperature, top_p, top_k, min_p, presence_penalty, frequency_penalty, max_tokens, thinking (`chat_template_kwargs.enable_thinking` or the OpenAI-style fields), and reasoning_effort. Request fields merge over the server defaults (`server.zig`).

Start refuses if the tmux session exists, the port is in use, the GPU already has a compute process, or the port is 8887. It waits until `/v1/models` answers and prints the local URL and the LAN URL (`http://<spark-host>:18080/v1` on the Spark's default port). Stop sends SIGTERM to only that session's tensorfold process, then SIGKILL after 20s, closes the tmux session, and reports whether the GPU is free. It will not signal a process serving port 8887 or any pid whose command line is not this server.

### Recommended sampling (sources)

Thinking is on by default, which is also what the Qwen3.8-Flash-Next card recommends for agents (lower reasoning effort in multi-turn agentic tasks can increase retries/latency). The older Qwen3 thinking temperature 0.6 is outdated for this card (Strata issue #2306).

| Mode | temperature | top_p | top_k | min_p | presence_penalty | Source |
|---|---|---|---|---|---|---|
| Thinking (default) | 1.0 | 0.95 | 20 | 0.0 (omitted in file) | 0.0 (omitted in file) | Spark snapshot `generation_config.json` (rev 2b170fa6): `do_sample` true, temperature 1.0, top_k 20, top_p 0.95. Same values on the official [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) card and the TensorFold MLX 4-bit repo card. Jason/alesha and Strata BENCHMARK_PROTOCOL use 1.0/0.95/20 for thinking evals. |
| Instruct / thinking off | 0.7 | 0.80 | 20 | 0.0 | 1.5 | Official Qwen3.8-Flash-Next card instruct set; TensorFold `family_sampling.zig` (`putInstruct`) for `qwen4_exp`. Applied only to thinking-off sampled chats when the server is started with `--instruct-sampling card`. |
| `--greedy` / Direct coding benches | 0 | — | — | — | — | Previous `start_looped.sh` / v0.2 identity run; Jason/alesha greedy 0.0 for EvalPlus Direct / non-thinking coding benches. |

The running v0.2 Flash Next CUDA server logged: `presence_penalty 1.5 from the model card's instruct set is not served: this engine applies no penalties`. `/v1/models` also reports `penalties: false`. So the instruct set's 0.7/0.8/20 are served for thinking-off chats, but presence_penalty is dropped on this binary. (The Flash Next host backend source sets `penalties = true`; the live CUDA process did not advertise them.)

`tensorfold-native serve --help` on the v0.2 binary (version string `1.3.7`, built from unreleased `f38491ee6` plus the looped patches) accepts `--max-tokens`, `--temperature`, `--top-p`, `--top-k`, `--min-p`, `--thinking` / `--no-thinking`, `--reasoning-effort {low,medium,high,xhigh}`, `--thinking-budget`, `--thinking-reserve`, `--loop-guard`, `--loop-guard-stop`, `--tool-think-close`, `--no-drafts`. There is no `--presence-penalty` CLI flag; presence/frequency come from the request or `--instruct-sampling`. `--instruct-sampling` is parsed (cli.zig) but omitted from the compact usage line, as are `--loop-adapter` and `--loop-passes`. Default `--max-tokens` is 4096, which is why an 18,260-token agent task hit the output limit at 4096 and then 8192.

MTP: sampled decoding uses draft depth 6; greedy uses 8 (`depthFor` / `isSampled` in `cuda_mtp.zig`). The adapter does not refuse sampled MTP in code. Hardware check on this v0.3.2 restart was at T=1 (adapter not loaded, as designed): a temperature-0.8 completion was accepted with no refusal.

### Grammar library (`libtfgrammar.so`)

Official TensorFold release archives (`tensorfold-*-linux-aarch64.tar.gz`, including 1.3.5–1.3.8) ship `lib/libtfgrammar.so`. That library is CPU-only (xgrammar v0.2.8); it is not sm_121-specific. There is no official archive for this exact source snapshot (`git describe` of the base is `v1.3.6-1480-gf38491ee6`; the binary prints `1.3.7`). To match the v0.2 binary's ABI, the library was built on the Spark from the same tree, CPU only, no sudo:

```
git clone --branch v0.2.8 --recurse-submodules --depth 1 https://github.com/mlc-ai/xgrammar ~/tf-setup/xgrammar
# clone finished 22:11:54 MST, ~9s
cd ~/tensorfold-looped
PATH=$HOME/.local/zig:$PATH zig build grammar -Dxgrammar=$HOME/tf-setup/xgrammar -j6
# BUILD_EXIT 0 at 22:12:19 MST (~25s)
```

The loader looks at `exe_dir/../lib/libtfgrammar.so` and `exe_dir/libtfgrammar.so` (not `exe_dir/lib/`). Installed as `~/tf-setup/releases/lib/libtfgrammar.so` and `~/tf-setup/releases/v0.2/libtfgrammar.so`. sha256 `0b444e131859c2ba48d1a56fe43e10691ba6ca4e2ca82d3be67a9fed6d796a4b`. A `response_format: json_object` request after the v0.3.2 restart logged `structured output: xgrammar over 248320 tokens` and returned HTTP 200 (previously HTTP 400 when the library was missing).

### v0.3.2 restart (2026-12-02, America/Denver)

Approved stop then start with the new defaults at T=1, 22:13–22:18 MST. Loaded in 251.6s. Port 8887 was not touched. Startup line:

```
[tensorfold] serving flash-next at http://0.0.0.0:18080/v1 (sampling: temperature 1.0, top_k 20, top_p 0.95; thinking off: temperature 0.7, top_k 20, top_p 0.8; drafts: MTP + copies, draft KV 536870912 bytes, bf16, per stream at maximum context; context: 262144; loaded in 251.6s)
[tensorfold] thinking on (the chat template's default): ...
```

Also: `--loop-passes 1 serves the stock model; .../ckpt_final.safetensors is not loaded`. 3 streams at a 262144-token window. Test requests (thinking off on the request, 22:19 MST):

| Request | Tokens | tok/s | MTP accepted | Notes |
|---|---|---|---|---|
| Short chat, "hello" | prompt 22, completion 2, stop | 0.6 (TTFT 1.186s dominates) | 2/2 = 100% | content `hello` |
| Sampled, temperature 0.8 / top_p 0.95 / top_k 20, Fibonacci function | prompt 35, completion 58, stop | 54.1 | 45/58 = 77.6% (14 rounds, 4.14 tok/round) | MTP accepted sampled decoding; no refusal |
| `response_format: json_object` | prompt 27, completion 18, stop | 60.9 (first); body `{"name":"Assistant","ok":true}` on a repeat | 13/13 (first); grammar_windows 4, grammar_fills 17 on the repeat | xgrammar loaded; grammar is fixed |

The server was left running in tmux `tf-looped` on `0.0.0.0:18080`.


## Prompt cache with the adapter (v0.4)

Before v0.4, `cuda_refusal.zig` refused `--loop-adapter` with any prompt cache, **even at `--loop-passes 1`**, where the adapter is not loaded and the engine is the stock model. That is why the live server ran `--prompt-cache-gib 0` and re-prefilled every turn (TTFT 8 s at 6k tokens, 49 s at 36k).

What TensorFold's Flash Next CUDA prompt cache stores (`cuda_snap.zig`): one device buffer per kept state. It holds every DeltaNet layer's conv window and recurrent state, the first `at` rows of each attention layer's keys, values and indexer keys, plus the complete pooled indexer blocks, the n-gram (PLE) tail, and (for a drafting stream) the MTP head's attention rows. States are taken at the conversation's marks, up to 4 per history at 8192-token rungs. With `TF_FLASHNEXT_KEEP_INPASS` (default on), a prompt pass writes a state's DeltaNet pieces as it runs past a mark (`snap.layout`), then adds the attention rows. Restore copies everything back and sets `seq.fed`. `--learn-conversations` writes the same image to disk (`cuda_disk.zig`).

With the adapter, a sequence's `conv`/`state` slices hold `linear_n + slots.linear` entries, and its `kc`/`vc`/`ikc`/`pooled` hold `attn_n + slots.attn` (`cuda_prompt.zig newSeq`). At T=2 that is 12 more DeltaNet slots and 4 more attention slots: pass 1's copies of the core layers. Changes:

- `cuda_snap.zig`: `Extra` (the extra slots), `extraOf(seq)`, `bytesOf`, `orderOf`. `move` copies every slot of each piece in slice order, so the extra slots follow the model's own within each piece. With no extra slots the pieces, order and bytes are exactly the stock ones (host-tested), so T=1 and no-adapter states are unchanged. `Snap.extra` records the shape. `restore` and `finish` refuse a state of another shape before any copy (`SnapShape`). Paged caches with extra attention slots are refused (paging is refused beside the adapter anyway).
- `cuda_lanes_snap.zig`: the save refusal is gone. The cache budget's `bytes` counts the extra slots (`slotsOf(engine.loop)`). With an adapter the in-pass marks are off (their layout names only the model's slots), so the pass stops at each mark and `save` copies the whole sequence, as `TF_FLASHNEXT_KEEP_INPASS=0` does.
- `cuda_disk.zig`: a state with extra slots is not `whole`, so it never goes to disk.
- `cuda_refusal.zig`: the prompt cache is allowed with `--loop-adapter` at any passes. Only `--learn-conversations` at T≥2 is refused (no disk image for the extra slots yet).
- Stream admission already counted the extra slots (`cuda_loop.streamBytes`, `cuda_loop_draft.Extra.bytes`).
- MTP: a restore resets the head (`Draft.reset`, `len = at`). The adapter's per-slot rollback spares (`Extra`) hold no state between rounds: each verify writes them before `settle` swaps them in.

Host tests (box, 2026-12-02): `zig build test-flashnext-loop-snap-host` (45/45, including 5 new `loop snapshot:` tests). They cover stock-identical layout and bytes at no extra slots, the added bytes per slot, a real byte round trip through a host-memory driver with T=2 slots (every DeltaNet state, conv window, attention row and the tail), refusal on shape mismatch in both directions with no copy, and `finish` refusing a stock-shaped kept state. `zig build test-flashnext-loop-refusal-host` (7/7): cache allowed at T=null/1/2/3; disk states allowed at T=1, refused at T≥2.

Not provable on the host: that a T=2 prompt pass resumed at a restored state gives the same tokens as an unbroken pass. That depends on the looped pass being chunk-boundary invariant (it already runs multi-chunk prompts, and v0.2's ~4k multi-chunk identity passed). `spark_cache_test.sh` checks it on the GPU.

### GPU kit (`tools/looped/spark_cache_test.sh`, not run yet)

Needs the GPU free (the live server stopped). Builds `looped-adapter-v0.4-rc1` into `~/tf-setup/releases/v0.4-rc/`. Then it runs 8 servers at `--context 65536`, greedy, thinking off: T=1 and T=2, with and without MTP, each cold (`--prompt-cache-gib 0`) and warm (`8`). Two 4-turn coding conversations with fixed assistant turns (6k→10k+ tokens) plus a repeat of the last turn. On the T=2 + MTP warm server it also runs two conversations concurrently. PASS means warm == cold token ids on every turn, turns 2+ and the repeat hit the cache, and the concurrent replies equal the same conversations alone. On PASS it writes `LOOP_PROMPT_CACHE` next to the binary, which `start_looped.sh` uses to keep the cache on at T≥2. Expected time: about 25–35 min build plus about 8 × 6 min of servers, roughly 1.25–1.5 h.

### start_looped.sh (v0.4)

- At T=1 the script leaves `--loop-adapter` off (the adapter isn't loaded at T=1 anyway), so the stock prompt cache serves. This works with the v0.2 binary already.
- The prompt cache is on by default (the engine's budget; `--prompt-cache-gib N` or `--no-prompt-cache`). On unified memory the default budget may fit fewer streams at 262144 context: read the startup line.
- At T≥2 the cache stays off unless the binary has `LOOP_PROMPT_CACHE` next to it. The kit writes it only on a full PASS; for v0.4 it was created by hand after the operator waived the T=2 gate (`LOOP_PROMPT_CACHE.example` has the note). The script prints a note when it turns the cache off.
- v0.4 defaults (rc2 and later): `--passes 2`, `BIN=~/tf-setup/releases/v0.4-rc/tensorfold-native`, cache on (engine budget), `--loop-guard`, `--tool-think-close`, context 262144, max-tokens 32768, thinking on, card sampling, 0.0.0.0:18080.
- `--loop-guard` and `--tool-think-close` are on by default (`--no-loop-guard`, `--no-tool-think-close`). `--thinking-reserve N` passes through.
- `--api-key-file FILE`: by default `~/tf-setup/api-key` if that file exists. The agent must then send `Authorization: Bearer <key>`.
- `--dry-run` prints the server command and starts nothing.

## v0.4 Spark results and the T=2 waiver

Kit run 2026-12-02/03 (America/Denver) on rc1 (2e39a6ba7), full table in `SPARK_RESULTS_v0.4.md`:
- T1-nodraft, T1-mtp: PASS (warm == cold token ids on every turn; cache hits on turns 2+). TTFT at a 19k prompt: 8.8 s cold → 0.22 s warm.
- T2-nodraft, T2-mtp: FAIL on strict identity (conv a turns 1 and 3, conv b turn 4 flip late, at tokens 74 / 9 / 19). The flips are the same with and without MTP, and the warm repeat equals warm turn 4. TTFT at 19k: 24.8 s cold → 0.36 s warm.
- T2-mtp concurrency (two conversations at once == alone): PASS.
- Controls with the cache off at T=2: 8192- vs 4096-row prompt passes are identical, but a pass size leaving a 3-row tail flips conv b turn 1. So T=2 prefill is not bit-invariant to where the prompt is cut, and the cache cuts at its marks. That explains the flips as chunk-variance wobble, but it is **unproven** (no logits comparison yet).

**Waiver:** on 2026-12-03 the operator accepted the T≥2 prompt cache despite this FAIL. `LOOP_PROMPT_CACHE` was created next to the v0.4-rc binary with that note, and he serves T=2 with the cache on (2 streams, 10.24 GiB each at 262144, 7.6 GiB cache; warm turn TTFT 0.28 s vs 3.5 s cold at 2.6k tokens). The logits comparison is in the v0.5 kit.

## T=2 speed (v0.5-rc1): graphs and pending rows with the adapter

Before v0.5, at T≥2 every MTP verify window, shared window (several streams at once) and partial-keep rollback replay ran eagerly. Pending DeltaNet rows (`TF_FLASHNEXT_KEEP_LATE`) were refused, so a partial keep replayed the kept rows over every DeltaNet slot.

**Why the graphs were off.** A graph's key (`cuda_window_graph.zig`) already hashed every slot of the sequence (`pieces(seq)` walks `conv`/`state`/`kc`/... past `linear_n`/`attn_n`), but `Hash.keep` hashed the window's `Keep` as raw bytes. Its `loop` field (the extra passes' Keeps) went in as a slice pointer, not as contents. The extra slots' spare end states (`state_out`, swapped by `Extra.settle`) and their saved rows could therefore change without the key changing, and a replay would write a stale spare. The adapter's own scratch (`Loop.scratch`) was not in the key either, and `Scratch.ensure` could allocate inside a capture.

**What v0.5 changes** (all under `e.loop != null`, `d.loop != null` or `--loop-passes ≥ 2`; T=1 runs the stock code):
- `cuda_loop_graphs.zig` (new): the switches `TF_FLASHNEXT_LOOP_GRAPHS` and `TF_FLASHNEXT_LOOP_LATE` (both default 1). Graphs stay off while `TF_FLASHNEXT_LOOP_DEBUG` is set, because its probes read the device mid-pass. Also: `Digest.keep` (every field of each extra pass's Keep: saved rows, spare end states, logs), `Digest.scratch` (the adapter scratch's pointers and rows), `extend(key, digest)` (a slot of its own beside the stock keys, the digest in `moving`), and `lateFits`.
- `cuda_prompt_windows.zig`: `forwardGraph` (a lone verify window) and `windows` (shared windows) run as graphs with the adapter. Before the key is read, `cuda_loop_pass.ready` grows the adapter scratch to the pass scratch's rows, so no allocation runs in a capture. Then the key is extended with the scratch and every lane's extra Keeps.
- `cuda_mtp_roll.zig`: the rollback replay runs as a graph with the adapter, its key extended with the extra Keeps. `lateRoll` moves the extra slots' conv windows on too, as a second `fn_late_roll` launch from their own saved rows.
- `cuda_loop_draft.zig`: `Extra.init(..., ctl)` gives each extra DeltaNet slot its own pending-row log (`late_rows * late_row_bytes`, 256-aligned) under the draft's control word. The kernels only read the control word, and every slot keeps the same rows. `Extra.bytes(..., late)` counts the logs for stream admission.
- `cuda_mtp_draft.zig`: `attachLoop` no longer refuses a draft with a log.
- `cuda_mtp_ops.zig`: `flushLate` applies each extra slot's log to its state.
- `cuda_lanes_load.zig`: pending rows are allowed at T≥2 unless `TF_FLASHNEXT_LOOP_LATE=0` (`lateFits`). `TF_FLASHNEXT_KEEP_LATE=1` with `TF_FLASHNEXT_LOOP_LATE=0` at T≥2 is refused as before.
- `platform/environment.zig`, `docs/environment*.md`: the two switches, plus the missing `TF_FLASHNEXT_LOOP_DEBUG` row.

Unchanged: the decode graph (`TF_FLASHNEXT_DECODE_GRAPH`) is still refused with the adapter (roadmap item 10). The prompt pass is not a graph (stock).

**Host tests** (box): `zig build test-flashnext-loop-graphs-host` (56/56; includes the stock window/rank graph tests and 6 new ones), `test-flashnext-loop-snap-host` (46/46), plus the other host steps and `zig build native`. They cover: key extension, digest sensitivity to every extra-Keep field and scratch growth, the `lateFits` rule, per-slot logs and their bytes, and no leaks with and without logs (host-memory fake driver). Not provable on the host: graph replays and pending rows computing the same tokens. `spark_v05_test.sh` checks that.

**Turning things off** without a rebuild: `TF_FLASHNEXT_LOOP_GRAPHS=0` (v0.4's eager windows and rollbacks at T≥2), `TF_FLASHNEXT_LOOP_LATE=0` (v0.4's replay). Set them when calling `start_looped.sh` (it writes them into the server wrapper, e.g. `TF_FLASHNEXT_LOOP_GRAPHS=0 ~/tf-setup/start_looped.sh`).

### GPU kit (`spark_v05_test.sh`) and live defaults

Needs the GPU free (the live server stopped). It builds `looped-adapter-v0.5-rc1` into `~/tf-setup/releases/v0.5-rc/`, then runs 9 servers at `--context 65536`, greedy, thinking off, prompt cache off:
- T1-v04-mtp, T1-mtp, T1-nodraft.
- T2-v04-mtp, T2-base (both switches 0), T2-graphs, T2-late, T2-both (defaults; also two prompts at once), T2-nodraft.

Each server answers 3 coding prompts at 256 tokens (identity) and 2 at 512 tokens (speed: tok/s, MTP acceptance). PASS means:
- T=1 v0.5 == v0.4 and MTP == no-draft.
- T=2 base == v0.4, and graphs / late / both == base.
- Pair == alone.
- No graph cache fell back to eager in the graphs runs.

T=2 MTP == no-draft is reported but does not gate. Time: build about 10–30 min plus 9 × about 5 min, roughly an hour. `--restart-after` starts the default server again at the end. A logits-level check of the T=2 chunk variance is not in the kit: the server has no logprobs (`logprobs: false`, roadmap item 11).

**GPU kit result** (2026-12-03, America/Denver), results in `~/tf-setup/releases/v0.5-rc/results-20261203-0630/summary.txt`: **PASS**. All required identity checks passed (T=1 v0.5==v0.4 and MTP==no-draft; T=2 base==v0.4; graphs, late, and both == base; pair == alone; no capture failures). T=2 MTP==no-draft also passed (informational). Speed on 512-token prompts: T2-v04-mtp 68.4 tok/s, T2-base 71.3, T2-graphs 75.0, T2-late 72.3, T2-both 75.5 (1.10× v0.4) at the same 847/1183 (72%) acceptance. At the kit's 65536 context, T=2 still admitted 8 streams (2.87 GiB each, 2.94 GiB with keep-late).

**v0.5 live defaults:** `BIN=~/tf-setup/releases/v0.5-rc/tensorfold-native` (graphs and keep-late on by the engine default; unset in the wrapper unless overridden). All other defaults are unchanged from v0.4, including the `LOOP_PROMPT_CACHE` gate (copy that file next to the v0.5-rc binary so the cache stays on at T=2).

## Presence and frequency penalties (v0.6-rc1)

**What was missing.** The Flash Next CUDA lane backend (`cuda_lanes.zig`) never set the lane backend's `penalties` flag, so `/v1/models` said `penalties: false`, the server refused a nonzero `presence_penalty` / `frequency_penalty` with HTTP 400, and `--instruct-sampling card` dropped the card's thinking-off `presence_penalty 1.5` with the startup line "this engine applies no penalties". The pieces already in our base were not wired to this backend:
- `core/lanes/penalty_rows.zig` (shared): the counting. A row's entries are (row, token, presence + frequency × count) over the committed reply, the window's pending token, then the row's own draft path. It already had host tests, including "a verify row stages what the one-token round at its position stages, chain or tree".
- `kernels/cuda/sample_penalties.cuh` (`tf_penalize_rows`, in `sample.cu`) and `cuda.sample.Draws.penalize`: the device edit, used by the Qwen 3.5 CUDA engine (`qwen3_5/cuda_penalties.zig`).
- `families/flashnext/penalties.zig` and `backend.zig` `.penalties = true`: the **Metal/host** Flash Next backend only (a Metal kernel), not the CUDA lanes.
- The server side (`resolvePenalties`, `Info.penalties` from `backend.penalties` in `native/cuda.zig`, the card set in `family_sampling.zig`) needed no change.

**Design (v0.6).** All counting reuses `lanes.penalty_rows.Entries`, and all device edits reuse `tf_penalize_rows`. No new kernel was added.
- Semantics are OpenAI's, the same as vLLM's: logit −= presence (once a token has appeared) + frequency × count. This applies to greedy and sampled draws alike, before top-k, top-p and temperature. **Only the reply's tokens count, not the prompt's** (vLLM's output-only rule). On a multi-turn chat, earlier turns are prompt and are not counted. Forced tokens (`--loop-guard`, `--tool-think-close`) are reply tokens and count. A fresh reply's first token is unpenalized, as on Metal and in vLLM. `repetition_penalty` is not parsed by the chat API (it is only a speech field), so it is out of scope.
- **Counts come from the committed tokens**, which are `Stream.context` past `prompt_len`, plus the window's pending token and the row's draft path. Nothing is kept per lane. Accepted drafts are committed by the core and so count in the next window. A rejected draft never reaches `context`, so a rollback needs no undo. Each row of a verify window counts the drafts before it, so row r is lowered exactly as the undrafted reply's row at that position. Concurrency is per stream because the counts are the stream's own. Prompt-cache states need no penalty state, because restore only touches the prompt.
- **Drafted windows (MTP), on the device:** `cuda_lanes_verify.zig` calls `Cuda.penalize` after the verify pass and before any draw (argmax / top-k on the device, or a host download for masks). `cuda_penalties.stageRound` stages entries, one upload goes through `uploadAsync` (which owns a pinned copy), and then one `tf_penalize_rows` runs per segment, all on the engine stream:
  - Lone windows: each window's own `d.logits`, rows from 0.
  - A shared pass (several streams in one verify): the shared `self.logits` rows at each window's offset, then a device copy back to each penalized window's `d.logits`. The group's batched draws read the first, and a window drawn alone reads the second. Both carry the same bits.
  - `TF_FLASHNEXT_GRAPH_TAIL`: a penalized window does not queue its row best inside the verify graph (`best_ahead = false`). The best is taken after the edit. The CUDA graphs themselves are unchanged, and the edit runs eagerly after the replay.
- **Rows drawn on the host** (streams without drafts, and first tokens): `tokenAt` lowers its downloaded row with `penalty_rows.lower`, the bit-exact model of `__float2bfloat16(float(x) − sub)` (round to nearest even, −inf kept). Then the grammar mask, then the draw. A drafted and an undrafted reply therefore see the same bf16 logits row for row. That is the "penalized MTP == penalized no-draft" property.
- **Grammar masks** run after the penalty on both paths. A masked token stays −inf.
- **Zero penalties:** `pens.anyActive` is false, so nothing is staged, the sample module isn't even loaded, nothing is uploaded or launched, and the greedy no-draft path is still the plain host argmax. Every zero-penalty request runs v0.5's code path.
- **The sample module** (`cuda.kernels.sample`) is loaded the first time a penalized row is drawn on the device. Its device buffer grows as needed (64 KiB minimum). Both are freed on `release`.
- **Switch:** `TF_FLASHNEXT_PENALTIES=0` (default 1) leaves the flag off, which is exactly v0.5's behavior. Ranked serving (`--tp 2`) never offers penalties, because the ranks' rounds and draws aren't wired.

**Files** (under `zig/`):
- `src/families/flashnext/cuda_penalties.zig` (new): `on`/`offered`, `anyActive`, `Rows` (staging, upload, launches, lazy module), `stageRound`, `lowerWindowRow`, `lowerFirstRow`.
- `src/families/flashnext/cuda_penalties_test.zig` (new): 7 host tests.
- `src/families/flashnext/cuda_lanes.zig`: `.penalties = pens.offered(...)`, `Cuda.pens`, `Cuda.penalize`, `tokenAt` lowers host rows, `release` frees.
- `src/families/flashnext/cuda_lanes_verify.zig`: the penalize call between pass and draws, and `best_ahead` off for penalized rows.
- `src/families/flashnext/cuda_lanes_verify_test.zig`: a fake `penalize`, the call order, and zero penalties making no call.
- `src/families/flashnext/cuda_snap.zig`: the test block pulls the new tests into the family module.
- `build/flashnext_glue_host.zig`: step `test-flashnext-cuda-penalties-host`.
- `src/platform/environment.zig`, `docs/environment.md`, `docs/environment-names.md`: `TF_FLASHNEXT_PENALTIES`.
- `src/families/flashnext/cuda_lanes_restore_test.zig`: the rank-lifetime fixture fix (`engine.loop = null`), taken from the upstream trial. `test-flashnext-rank-lifetime-host` crashed 9/57 on v0.5.

**Behavior change to know about:** with v0.6 the server advertises `penalties: true`. So `--instruct-sampling card` (the `start_looped.sh` default) now really serves `presence_penalty 1.5` on **thinking-off sampled** chats, as the model card intends. Thinking-on chats (the default) have no penalty in the card's set. A client that sends zeros overrides it. `TF_FLASHNEXT_PENALTIES=0` gives v0.5 behavior.

**Cost per penalized round** (host): the counts are rebuilt from the reply each window, at O(reply length) hash updates. Then rows × distinct-token entries go up in one upload (12 bytes each). For an 8-row window late in a 30k-token reply with about 3k distinct tokens, that is about 24k entries (about 290 KB). The GPU kit measures the tok/s effect. Incremental per-stream counts are a possible later optimization.

**Host checks** (box, 2026-12-03, America/Denver):
- `zig build native -j2` EXIT 0. The binary reads `TF_FLASHNEXT_PENALTIES`.
- `zig fmt --check build.zig zig` is clean. `tools/zig/env_names.py`: 832 variables read, 0 problems. `lean_check` reports nothing new in the touched files.
- `test-flashnext-cuda-penalties-host` 43/43. That is the 7 new tests, 2 verify-dispatch tests (one new) and core's penalty_rows/sampling tests.
- The new tests cover these cases:
  - Zero penalties stage, launch and copy nothing.
  - Lone windows edit their own scores from row 0.
  - Shared passes edit at each window's offset and copy back.
  - Every drafted row equals the undrafted host row at its position.
  - Accepted drafts count, a rejected one doesn't, and prompt tokens don't.
  - First tokens.
  - Grammar −inf kept.
  - The switch.
  - The call order: pass, then penalties, then draws.
- Mutating the shared-row offset or dropping the penalize call fails them.
- `test-flashnext-rank-lifetime-host` is now 59/59 (it crashed 9/57 on v0.5 before the fixture fix).
- `-loop-graphs-host` 58/58, `-loop-snap-host` 48/48, `-rank-graphs-host` 52/52, `-mtp-prefill-host` 42/42, `-penalties-host` (Metal) and `-loop-adapter-host` pass.
- `test-server-cpu` 2280/2303 (23 skipped).
- Not provable on the host: the CUDA launch and the copies producing those bits on the GPU, and speed. `spark_v06_test.sh` checks them.

### GPU kit (`spark_v06_test.sh`) and live defaults

Needs the GPU free (the live server stopped). It builds `looped-adapter-v0.6-rc1` into `~/tf-setup/releases/v0.6-rc/`, then runs 8 servers on port 18081 at `--context 65536`, greedy, thinking off, prompt cache off unless noted. Every identity request sends `presence_penalty 0, frequency_penalty 0` explicitly.

| Server | Binary | What it runs |
|---|---|---|
| T1-v05-mtp | v0.5 | zero-penalty identity (3 × 256), speed (2 × 512), a pair |
| T1-mtp | v0.6 | the same, plus penalized identity (presence 1.5 / frequency 0.5 / both 0.7+0.3), penalized speed (presence 1.5), the 'hello ×300' repetition check (frequency 1.0), seeded sampled penalized runs, `json_object` + penalties, and a pair (one penalized, one not, at once) |
| T1-nodraft | v0.6 `--no-drafts` | the same without the pair |
| T2-v05-mtp | v0.5 | zero-penalty identity and speed |
| T2-mtp | v0.6 | as T1-mtp |
| T2-nodraft | v0.6 `--no-drafts` | as T1-nodraft |
| T2-off | v0.6, `TF_FLASHNEXT_PENALTIES=0` | zero identity; expects `penalties: false` and HTTP 400 for presence 1.5 |
| T2-cache | v0.6, `--prompt-cache-gib 8` | as T2-mtp, plus the same penalized request twice (warm) and a two-turn penalized chat |

**Required:**
- Zero penalties: v0.6 == v0.5 at T=1 and T=2 with MTP, and with the switch off.
- Penalized greedy and seeded-sampled MTP == no-draft at T=1, and at T=2 too if the zero-penalty T=2 pair matches, as it did in v0.5.
- Penalties change the output.
- The JSON parses.
- The repetition check cuts the top token's count.
- Concurrent == alone for both streams.
- The switch behaves.
- Penalized cache requests all succeed.
- No T=2 graph fell back to eager.

**Informational:** T=2 cache warm == cold (chunk variance, as in v0.4), and speed. Speed includes v0.6-zero vs v0.5 and presence 1.5 vs zero at T=1 and T=2.

**Time:** build about 10–30 min plus 8 servers at about 5–6 min, roughly 1–1.25 h. Results go to `~/tf-setup/releases/v0.6-rc/results-<date>/summary.txt`.

**GPU kit result** (2026-12-03, America/Denver), results in `~/tf-setup/releases/v0.6-rc/results-20261203-1820/summary.txt`: **PASS**. All required gates passed: zero-penalty v0.6==v0.5 at T=1 and T=2 and with `TF_FLASHNEXT_PENALTIES=0`; penalized MTP==no-draft at both T (greedy and seeded; T=2 zero-penalty MTP==no-draft also passed, so those T=2 gates were required); penalties changed all 3 greedy prompts; JSON+penalties parsed; 'hello'×300 frequency 1.0 cut the top token 282→9 at T=1 and 471→10 at T=2; concurrent penalized and unpenalized streams each matched their solo runs; the switch advertised `penalties: false` and returned HTTP 400; all prompt-cache penalized requests returned 200; no T=2 graph fell back to eager. Informational: T=2 cache warm==cold passed; `cached_tokens` was not reported (DIFF). Speed on 512-token prompts: T1-v05-mtp 97.8 tok/s (834/1149 = 73%); T1-mtp zero 103.8 (same 73%, 1.062× v0.5); T1-mtp presence 1.5 90.8 (830/1230 = 67%, 0.874× zero). T2-v05-mtp 71.5 tok/s (847/1183 = 72%); T2-mtp zero 71.1 (same 72%, 0.995× v0.5); T2-mtp presence 1.5 71.8 (847/1200 = 71%, 1.010× zero).

**v0.6 live defaults:** `BIN=~/tf-setup/releases/v0.6-rc/tensorfold-native` (`LOOP_PROMPT_CACHE` already beside it). All other defaults are unchanged from v0.5. The previous script is `~/tf-setup/start_looped.sh.bak-v0.5-20261203`. `--restart-after` now starts this v0.6 default.
