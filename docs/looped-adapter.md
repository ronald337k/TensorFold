# Looped adapter on this TensorFold fork

This branch, `looped-adapter` on [ronald337k/TensorFold](https://github.com/ronald337k/TensorFold), teaches TensorFold's native CUDA Flash Next engine to run [alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next): a small recurrent-depth overlay on a frozen Qwen3.8-Flash-Next checkpoint.

It is a fork of [ashhart/TensorFold](https://github.com/ashhart/TensorFold). The branch currently sits on upstream base `f38491ee6bc12b856d409917e5fc4a8b2ca1f3a0` (`git describe`: `v1.3.6-1480-gf38491ee6`). Nothing here is on upstream `main`.

Weights are not stored in this repository. Pin the exact Hugging Face revisions in [looped-deps.pins](looped-deps.pins) and fetch them with [`scripts/fetch-looped-deps.sh`](../scripts/fetch-looped-deps.sh).

Engineering notes, GPU kits, and start/stop scripts also live under [`tools/looped/`](../tools/looped/). This page is the public overview. For how to publish later work, see [RELEASING-FORK.md](RELEASING-FORK.md).

## What changed, and why

Qwen3.8-Flash-Next has 48 layers. The trained adapter keeps the base weights frozen and adds a 268 MiB FP32 overlay (about 70.2M parameters). At runtime the engine:

- runs prelude layers 0..15 once
- repeats the core block (layers 16..31) **T** times, with per-pass LoRA, a workspace entry (passes after the first), and a cross-pass mixer
- runs coda layers 32..47 once, with coda LoRAs on layers 32..39

T is chosen at serve time (`--loop-passes`). T=1 is the stock model (this fork leaves `--loop-adapter` off in that case). T=2 is the usual setting from the adapter card. T may be 1..8; the sidecar also records `max_passes: 8`.

The fork adds the overlay loader, the looped layer schedule, MTP (speculative) draft verify/rollback that includes the extra pass slots, a prompt-cache path for those slots, CUDA graphs and pending DeltaNet rows at T≥2, and `presence_penalty` / `frequency_penalty` on the Flash Next CUDA lanes. Start and stop scripts plus Spark test kits are under `tools/looped/`.

## Credits

- **alesha-pro** trained the public adapter and published it, with a Strata and vLLM reference, at [Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next). This fork is an independent TensorFold port of that overlay, not a port of the Strata engine.
- The adapter card credits [@jasontitus](https://github.com/jasontitus)'s [loopedqwen](https://github.com/jasontitus/loopedqwen) (MIT) for the recurrent-core architecture and training framework.
- Stock TensorFold is [ashhart/TensorFold](https://github.com/ashhart/TensorFold). The base MLX 4-bit checkpoint used in the measurements below is [TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP](https://huggingface.co/TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP), a community conversion of Qwen's model.

## How to turn looping on

Engine flags (from `zig/src/server/cli_gpu_flags.zig` and `tools/looped/start_looped.sh`):

| Flag | Meaning |
|---|---|
| `--loop-adapter <path>` | Path to `ckpt_final.safetensors` (the sidecar `ckpt_final.json` sits next to it) |
| `--loop-passes <T>` | Loop count T, integer 1..8 |

`tools/looped/start_looped.sh` is the supported launcher on a Spark-class box. Its defaults (current tree) are:

- T=2 (`LOOP_PASSES` / `--passes`); at T=1 the script **does not** pass `--loop-adapter`, so the stock model and the stock prompt cache run
- checkpoint snapshot pinned to `2b170fa6309d5d1ee380b35636075fac7945f286`
- adapter at `~/models/looped-adapter/ckpt_final.safetensors`
- default binary `~/tf-setup/releases/v0.6-rc/tensorfold-native` (v0.6, penalties on)
- context 262144, `--max-tokens` 32768, thinking on, official card sampling, MTP on, `--loop-guard`, `--tool-think-close`
- listen on `0.0.0.0:18080` (override with `--host` / `--port`)
- prompt cache on at T≥2 only when a `LOOP_PROMPT_CACHE` file sits next to the binary (see [Known limits](#known-limits))

Example, T=2, greedy identity-style run:

```sh
tools/looped/start_looped.sh --passes 2 --greedy --dry-run
# or, equivalent engine flags:
#   tensorfold-native serve "$SNAP" --name flash-next \
#     --loop-adapter "$ADAPTER" --loop-passes 2 \
#     --temperature 0 --no-thinking ...
```

Useful environment switches (all documented in `docs/environment.md`):

| Variable | Default | Effect |
|---|---|---|
| `TF_FLASHNEXT_LOOP_GRAPHS` | on | Window / shared-window / rollback CUDA graphs at T≥2 |
| `TF_FLASHNEXT_LOOP_LATE` | on | Pending DeltaNet rows on the extra pass slots |
| `TF_FLASHNEXT_PENALTIES` | on (v0.6+) | `presence_penalty` / `frequency_penalty` on Flash Next CUDA lanes |
| `TF_FLASHNEXT_LOOP_DEBUG` | unset | Bitmask used to bisect the T=2 shared-expert bug; leave unset for serving |

Host-only tests on this branch:

```sh
zig build test-flashnext-loop-adapter-host
zig build test-flashnext-loop-snap-host
zig build test-flashnext-loop-graphs-host
zig build test-flashnext-loop-refusal-host
```

`zig build flashnext-loop-adapter-check` installs `zig-out/bin/flashnext-loop-adapter-check`, which folds the real checkpoint against a CPU reference.

## Dependencies (pinned)

Do not use a floating `main` or “latest” snapshot. A later upload can change results without a TensorFold change.

| Role | Repository | Full revision | License (as stated on the model card / LICENSE, fetched 2026-12-03) |
|---|---|---|---|
| Looped adapter (overlay only) | [alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next) | `6dd1db3e9e66ae80e29cfc816f604cc0960e0cec` | **MIT** (`cardData.license` is `mit`; HF tags include `license:mit`) |
| Base weights used in testing | [TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP](https://huggingface.co/TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP) | `2b170fa6309d5d1ee380b35636075fac7945f286` | **other** / **Qwen Community License 1.0** (`cardData.license` is `other`, `license_name` is `qwen-community-1.0`; the text is the `LICENSE` file in that revision) |

The adapter is a 268 MiB drop-in overlay. It does not include the base model. Serving needs both. The overlay's MIT license does not replace the base checkpoint's Qwen Community License 1.0, which has additional conditions (including attribution above stated user/revenue thresholds, and a separate Qwen license for some commercial “Model as a Service” or “AI Work Assistant” uses). Read that `LICENSE` before any commercial use or redistribution of the weights. This repository ships TensorFold under Apache-2.0; it does not redistribute either set of weights.

Verified SHA-256 of key files at those revisions (computed on the files used for the Spark runs) is in [looped-deps.sha256](looped-deps.sha256). The 22 base weight shards (~113 GB) are pinned by the snapshot revision, not by per-shard SHA-256 in that file.

```sh
scripts/fetch-looped-deps.sh                  # adapter + base
scripts/fetch-looped-deps.sh --adapter-only   # overlay only
```

## Tested hardware

NVIDIA **GB10** (DGX Spark), driver 580.142, aarch64, CUDA sm_121, TensorFold native binary. Dates below are America/Denver.

The FP8 vLLM/Strata reference from the adapter card was not run here: that checkpoint does not fit this box. Correctness claims are therefore TensorFold-internal (identity vs stock, self-consistency, coherence), not a match to alesha-pro's published vLLM scores.

## Measured results

Only numbers from Spark runs that already completed are listed. Conditions are noted next to each table.

### T=2 shared-expert fix (v0.1), 2026-12-02

Four greedy prompts (sky, first ten primes, a Fibonacci function, a Romeo and Juliet summary), 160 max tokens, `--context 8192 --temperature 0 --no-thinking --no-drafts --prompt-cache-gib 0`. Speed: 3 runs × 256 tokens, single stream.

- Stock rerun: identical tokens to the earlier stock run, 4/4.
- T=1 (`--loop-passes 1`) vs stock: identical token ids and texts on all 4 prompts (90 / 160 / 160 / 101 tokens). Decode 36.57 / 37.12 / 37.02 tok/s, same as stock.
- T=2 after the fix: coherent and deterministic. Sky matches stock for 34 tokens then rephrases; the primes list is correct with sum 129; the Fibonacci answer is a documented function; Romeo is a correct 3-sentence summary. The pre-fix binary produced broken loops such as “The sky appears is” and “securing” / “elij” repeats.
- Steady decode (runs 2–3): stock 37.65 / 37.33 and 37.09 / 37.06 (second session); T=2 24.44 / 24.42 (first T=2 run 20.96 includes warmup). TTFT 0.08 s (stock) vs 0.13 s (T=2). T=2 is about 0.65× stock, which matches 16 of 48 layers running twice plus LoRA hooks.

### v0.2 MTP drafts, 2026-12-02 19:17–20:22 America/Denver

Built from `98f9ba449…`, `--context 8192 --temperature 0 --no-thinking --prompt-cache-gib 0`. Seven prompts (the four short ones plus longer ones). Binary sha256 `edfd3a014ce4f09fd08816e92d487666aafed167afded8b884fdebf42ec950ad`. Log: `~/tf-setup/releases/v0.2/results-20261202-1917/summary.txt`. **RESULT: PASS** on every required identity pair.

| Pair | Token ids |
|---|---|
| v0.2, no adapter, no drafts vs stock, no drafts | IDENTICAL |
| v0.2, no adapter, MTP vs stock, MTP | IDENTICAL |
| T=1, no drafts vs stock, no drafts | IDENTICAL |
| T=1, MTP vs stock, MTP | IDENTICAL |
| T=2, MTP vs T=2, no drafts | IDENTICAL |
| T=3, MTP vs T=3, no drafts | IDENTICAL |

Client decode tok/s (3 runs × 256 tokens; first run includes warmup) and MTP accept rate:

| Config | tok/s | Steady | Accepted |
|---|---|---|---|
| stock, no drafts | 29.18 / 37.10 / 36.88 | ≈36.9 | — |
| stock + MTP | 53.77 / 61.85 / 61.84 | ≈61.8 | 1735/2994 = 57.9% |
| T=1, no drafts | 36.77 / 36.87 / 36.82 | ≈36.8 | — |
| T=1 + MTP | 61.53 / 61.71 / 61.53 | ≈61.6 | 1735/2994 = 57.9% |
| T=2, no drafts | 21.73 / 24.26 / 24.18 | ≈24.2 | — |
| T=2 + MTP | 35.96 / 39.82 / 39.77 | ≈39.8 | 1728/3069 = 56.3% |
| T=3, no drafts | 17.15 / 18.43 / 18.48 | ≈18.5 | — |
| T=3 + MTP | 31.89 / 33.95 / 33.85 | ≈33.9 | 1751/2891 = 60.6% |

### v0.4 prompt cache, kit 2026-12-02 23:57 America/Denver

Built from `2e39a6ba7` (`looped-adapter-v0.4-rc1`). **RESULT: FAIL** on the strict warm==cold token-id gate at T=2. T=1 passed. T=2 concurrent conversations matched running each one alone.

| Config | warm == cold (conv a / conv b, turns 1–4 + repeat) | Verdict |
|---|---|---|
| T1-nodraft | all Y / all Y | PASS |
| T1-mtp | all Y / all Y | PASS |
| T2-nodraft | NYNYY / YYYNN | FAIL |
| T2-mtp | NYNYY / YYYNN | FAIL |
| T2-mtp concurrent vs alone | Y / Y | PASS |

TTFT, ~19k-token prompts, turn 3: T=1 8.8 s cold → 0.22 s warm; T=2 24.8 s cold → 0.36 s warm. Turn 2 (~7k new tokens): T=1 8.7 → 3.3 s; T=2 24.6 → 8.9 s.

The first T=2 mismatches were late greedy flips (same with and without MTP). With the cache off, T=2 prefill was not bit-invariant to prompt chunk size. That is consistent with numeric chunk variance rather than a broken restore, but it was not proven (no logits comparison in that kit). T=2 is still served with the cache on only when `LOOP_PROMPT_CACHE` is present; that is a documented waiver of the strict identity gate, not a claim that warm and cold ids always match.

### v0.5 graphs and pending rows, 2026-12-03 06:30 America/Denver

Log: `~/tf-setup/releases/v0.5-rc/results-20261203-0630/summary.txt`. **RESULT: PASS** on every required identity check (T=1 v0.5==v0.4 and MTP==no-draft; T=2 base==v0.4; graphs, keep-late, and both == base; concurrent pair == alone). T=2 MTP==no-draft also passed (informational).

Speed on 512-token prompts, MTP acceptance 847/1183 (72%) at T=2:

| Config | tok/s |
|---|---|
| T1-v04-mtp | 94.0 |
| T1-mtp | 104.0 |
| T1-nodraft | 36.7 |
| T2-v04-mtp | 68.4 |
| T2-base | 71.3 |
| T2-graphs | 75.0 |
| T2-late | 72.3 |
| T2-both (graphs + keep-late) | 75.5 (1.10× v0.4) |
| T2-nodraft | 23.9 |

At the kit's 65536 context, T=2 still admitted 8 streams (2.87 GiB each, 2.94 GiB with keep-late).


### v0.6 penalties, 2026-12-03 19:14 America/Denver

Log: `~/tf-setup/releases/v0.6-rc/results-20261203-1820/summary.txt`. Built from `e18a7933a`, binary sha256 `b1dd153d…`, now the live default (`~/tf-setup/releases/v0.6-rc/tensorfold-native`). **RESULT: PASS** on every required gate.

- Zero-penalty v0.6==v0.5 at T=1 and T=2, and with `TF_FLASHNEXT_PENALTIES=0`.
- Penalized MTP==no-draft at both T (greedy and seeded). T=2 zero-penalty MTP==no-draft also passed, so those T=2 gates were required.
- Penalties changed all 3 greedy prompts. JSON+penalties parsed.
- 'hello'×300 at frequency 1.0 cut the top token 282→9 at T=1 and 471→10 at T=2.
- Concurrent penalized and unpenalized streams each matched their solo runs.
- The off switch advertised `penalties: false` and returned HTTP 400 for presence 1.5.
- All prompt-cache penalized requests returned 200. No T=2 graph fell back to eager.
- Informational: T=2 cache warm==cold passed; `cached_tokens` was not reported (DIFF).

Speed on 512-token prompts:

| Config | tok/s | MTP accept |
|---|---|---|
| T1-v05-mtp | 97.8 | 834/1149 = 73% |
| T1-mtp, zero penalties | 103.8 (1.062× v0.5) | 834/1149 = 73% |
| T1-mtp, presence 1.5 | 90.8 (0.874× zero) | 830/1230 = 67% |
| T2-v05-mtp | 71.5 | 847/1183 = 72% |
| T2-mtp, zero penalties | 71.1 (0.995× v0.5) | 847/1183 = 72% |
| T2-mtp, presence 1.5 | 71.8 (1.010× zero) | 847/1200 = 71% |

## Known limits

- No on-device numerical comparison of the entry/mixer kernels against the CPU reference, and no token-level match to vLLM/Strata at T=2.
- The shared-expert recompute on LoRA layers rounds the down projection to bf16 before widening, which can differ by rounding from the stock fused shared-expert kernel (only when an adapter is loaded).
- T=2 prompt-cache warm vs cold is not bit-identical on this hardware (v0.4 kit FAIL). Serving with the cache at T≥2 is opt-in via `LOOP_PROMPT_CACHE`.
- T=2 correctness beyond “coherent, deterministic, and self-consistent with MTP” is unproven.
- `TF_FLASHNEXT_LOOP_DEBUG` is a bisect tool. It should not be set in production, and may be removed before any upstream PR.

## The T=2 garbage bug and its fix

The first patched binary produced garbage at T=2 (broken phrases and token loops) while T=1 still matched stock. The root cause was in `cuda_loop_pass.zig`, in the shared-expert recompute used on LoRA layers (core 16..31 on later passes, and coda 32..39).

The down projection called the generic lane matmul as `lane(..., part=fp32_out, out=s.dummy, ..., sk=1)`. With a single K slice the lane kernel writes **bf16 into `out` only**; the fp32 `part` buffer is written only when SK>1. The buffer later copied into the shared-expert residual slot was therefore stale scratch, and the real result landed in `s.dummy`.

Debug probes (`TF_FLASHNEXT_LOOP_DEBUG`) showed a constant `recompute_rms` of 0.2834 at every layer and pass, versus 0.017–0.165 on the stock slot. Every mask that kept the recompute produced garbage; every mask with shared recompute disabled was coherent. Control masks that skipped the recompute also reproduced stock tokens, so the duplicated layer body and the per-pass caches were not the failure.

The fix (patch sha256 `4bc8fbb86fab066b027fffeda320f2d4ee99eecb13a0a3d4f2cb9fa332ae35f9`, which replaced `94e96916…`):

- the down projection writes bf16 into a new scratch buffer `sh_out16` (`out`), with `s.dummy` as `part`
- the call errors with `LoopAdapterSharedSlices` if the lane picks more than one K slice
- a new kernel `fn_loop_widen` widens bf16 to the fp32 buffer; LoRA and the slot copy then proceed as before

This fix is present on the published `looped-adapter` branch (`fork` tip `f373014ee`, and in the rewritten v0.1 commit `8caa3fff9`) and in the local tree. Markers: `fn_loop_widen`, `sh_out16`, `LoopAdapterSharedSlices` in `cuda_loop_pass.zig`, `cuda_loop_state.zig`, `cuda_loop.zig`, and `zig/kernels/cuda/flashnext_loop.cu`.

## Versioning

Released and candidate work on this branch is tagged `looped-adapter-vX.Y[.Z][-rcN]`. The tag annotation and [looped-adapter-CHANGELOG.md](looped-adapter-CHANGELOG.md) also record the exact upstream base SHA. See [RELEASING-FORK.md](RELEASING-FORK.md) for the scheme and for why a `v<upstream-release>-looped.N` tag is a poor fit until the branch is rebased onto a release tag.

As of 2026-12-03, those tags exist only in a local checkout. They have not been pushed to GitHub. Push them only after the identity checks in `scripts/fork-release.sh` pass.
