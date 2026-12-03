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
- Snapshot save returns `LoopAdapterKeepsNoPrompts`.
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
| v0.3.1 | `eb7aa338037545363826dea663ca4dffb6e5a9ca` (tag `looped-adapter-v0.3.1`) | v0.3 | `start_looped.sh` listens on all interfaces (`0.0.0.0`) by default; the LAN endpoint is `http://<spark-host>:18080/v1`. Engine still unchanged from v0.2; reuse the same binary. The `looped-adapter-v0.3` tag was left in place. |

Release files: `/workspace/looped/releases/v0.1/`, `v0.2-mtp/`, and `v0.3/` (patches, bundle, SHA256SUMS, scripts, notes). Nothing pushed.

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
start_looped.sh                  # T=2, MTP on, port 18080, listen on all interfaces, tmux session tf-looped
start_looped.sh --passes 1
start_looped.sh --passes 3 --port 18081
start_looped.sh --no-drafts
stop_looped.sh
stop_looped.sh --session tf-looped
```

Defaults match the passing v0.2 run, except the bind address: the v0.2 binary, the MLX 4-bit MTP snapshot, `--loop-adapter ~/models/looped-adapter/ckpt_final.safetensors --loop-passes 2`, MTP on, `--host 0.0.0.0` (all interfaces), `--context 8192 --temperature 0 --no-thinking --prompt-cache-gib 0 --no-update-check`. The server is reachable at `http://<spark-host>:18080/v1` (and `http://127.0.0.1:18080/v1` on the box itself). Env or flags override `PORT`, `LOOP_PASSES`, `NO_DRAFTS`, `HOST`, `CONTEXT`, `SESSION`, `BIN`, `ADAPTER`, `SNAP`. Logs go to `~/tf-setup/logs/<session>.log`.

Start refuses if the tmux session exists, the port is in use, the GPU already has a compute process, or the port is 8887. It waits until `/v1/models` answers and prints the local URL and the LAN URL (`http://<spark-host>:18080/v1` on the Spark's default port). Stop sends SIGTERM to only that session's tensorfold process, then SIGKILL after 20s, closes the tmux session, and reports whether the GPU is free. It will not signal a process serving port 8887 or any pid whose command line is not this server.

