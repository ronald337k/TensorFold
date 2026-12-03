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

Release files: `/workspace/looped/releases/v0.1/` and `/workspace/looped/releases/v0.2-mtp/` (patches, bundle, SHA256SUMS, Spark test script). Nothing pushed.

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

