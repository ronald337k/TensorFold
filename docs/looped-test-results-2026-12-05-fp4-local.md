# Looped adapter GPU test results, 2026-12-05 (QAD FP4-Local)

Record of the GPU checks run on `pr/looped-adapter` at tip
`dc3c6e36e35e45adfcc65d225f4ffc68e7e98dcd`, rebased onto `origin/main` at
`bf1a2eb229fca83bda61125122b22c4edd5a5033`. These results follow the earlier
[2026-12-04 MLX-4bit-MTP pack](looped-test-results-2026-12-04.md), after the
out-projection LoRA fix landed and the test base moved to NVIDIA's QAD
FP4-Local checkpoint.

The feature under test is a quality and capability change, not a speedup.
`--loop-passes 1` (T=1) must stay bit-identical to stock. `--loop-passes 2`
(T=2) is expected to be slower and to give different answers from stock.
Parity at T=2 means the T=2 paths agree with each other (MTP on versus off,
graphs on versus off, late logs on versus off, penalties off versus default,
prompt cache on versus off, chunk size, warm versus cold). Performance at T=1
is checked for no regression against `origin/main`; T=2 numbers record the
cost of the second pass.

Times below are America/Denver (MST, UTC-7) on the afternoon of 4 December
2026. Hardware: one NVIDIA GB10 (sm_121). Primary model:
[nvidia/Qwen3.8-Flash-Next-FP4-Local](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-FP4-Local)
(snapshot `b9ce18a6887e18c089fdea8509a33e63429a3300`). The MLX re-check used
[TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP](https://huggingface.co/TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP).
Adapter checkpoint: `ckpt_final.safetensors` from
[alesha-pro/Looped-Qwen3.8-Flash-Next](https://huggingface.co/alesha-pro/Looped-Qwen3.8-Flash-Next).
Servers used a 65536-token window on a dedicated test port. No code on
`pr/looped-adapter` was changed for this results commit.

## What was tested

Branch `pr/looped-adapter` at `dc3c6e36e`:

| Commit | Subject |
|---|---|
| `921119c04` | presence and frequency penalties on the CUDA lanes |
| `74b94808d` | looped adapter overlay and pass schedule (`--loop-adapter`, `--loop-passes`) |
| `d163bafbd` | MTP drafts with the looped adapter at two passes or more |
| `ce7bceb99` | prompt-cache states with the looped adapter's extra slots |
| `0a3de92c8` | CUDA graphs and pending DeltaNet rows |
| `dc3c6e36e` | out-projection LoRAs added after the K slices are summed (tip) |

The last commit is the chunk-cut fix: for prompt chunks under 64 rows the MLX
out projection left eight partial sums, and the out-projection LoRA was added
into partial 0 before they were reduced. The fix reduces first, then adds the
LoRA. On FP4-Local the native MXFP8 out projections already reduce to one sum,
so the fix is nearly a no-op there; the MLX re-check is what shows the original
mismatch is cured.

T=1 comparisons used a native sm_121 build of `origin/main` at `bf1a2eb22`.
All 210 adapter LoRA targets resolve on FP4-Local (186 MXFP8, 24 BF16).

Checks run on the GPU:

- `tf-cuda-test kernel-contract loop` and `kernel-contract flashnext`
- `test-kernel-contract` and `zig build test test-golden` (rc=0)
- T=1 token identity versus main: MTP on and off, and the PR binary with no
  `--loop-adapter` flag (11 cells, 2,816 tokens)
- T=2 parity: MTP versus no-draft, `TF_FLASHNEXT_LOOP_GRAPHS=0`,
  `TF_FLASHNEXT_LOOP_LATE=0`, `TF_FLASHNEXT_PENALTIES=0`, prompt cache on
  versus off
- chunk-size invariance (`TF_FLASHNEXT_CHUNK=1000` versus the default 3072)
  at T=1 and T=2
- chunk-cut probe (`TF_FLASHNEXT_CHUNK=63`) at T=1 and T=2
- warm versus cold multi-turn at T=1 and T=2, and main versus PR multi-turn
- an MLX-4bit-MTP re-check: T=2 chunk 63 versus default (5 cells, 1,024 tokens)
- a fair-bench mirrored A/B for T=1 decode tok/s (main vs PR) and three T=2
  decode runs on the PR binary

Raw summaries sit in
[looped-test-results-2026-12-05-fp4-local/](looped-test-results-2026-12-05-fp4-local/).

## Kernel contract

`tf-cuda-test kernel-contract loop` on the GB10: **PASS**, rc=0.

> 22 kernels: 22 pass gates 1–4, 0 fail, 0 known findings; 13 controls: 13 red
> as planted, 0 missed; 0 limit problems.

`tf-cuda-test kernel-contract flashnext`: all 49 kernels pass gates 1–4, rc=1
only because of one limits problem:

> FAIL limits live flashnext_mtp fn_row_topk: 1024 threads launched, the driver
> allows 1024; 34 registers, 9228 + 0 shared bytes (recorded 0, 0)

The recorded limit is `registry.none` in `flashnext_tile_records.zig`. That
file is not in this PR's diff, and the same missing record is documented as
failing on `origin/main`. It was not edited.

`test-kernel-contract` rc=0 and `zig build test test-golden` rc=0 on the same
tree (`build-status.txt`: `TKC_EXIT 0`, `TEST_GOLDEN_EXIT 0`).

## T=1 identity versus main

**RESULT PASS** on every row. The PR binary at `--loop-passes 1`, and the same
binary with no `--loop-adapter` flag, matched `origin/main` bit-for-bit.

| Compare | Result |
|---|---|
| PR T=1 (`--loop-passes 1`) MTP == main MTP | PASS (11 cells, 2,816 tokens) |
| PR T=1 no-draft == main no-draft | PASS (11 cells, 2,816 tokens) |
| PR (no adapter flag) MTP == main MTP | PASS (11 cells, 2,816 tokens) |
| main MTP == main no-draft (control) | PASS (11 cells, 2,816 tokens) |
| PR T=1 MTP == PR T=1 no-draft | PASS (11 cells, 2,816 tokens) |

## T=2 parity

**RESULT PASS** on every row. T=2 answers differ from stock, as intended; the
rows below check that the T=2 paths agree with each other.

| Compare | Result |
|---|---|
| T=2 MTP == T=2 no-draft | PASS (11 cells, 2,816 tokens) |
| T=2 `LOOP_GRAPHS=0` == default | PASS (11 cells, 2,816 tokens) |
| T=2 `LOOP_LATE=0` == default | PASS (11 cells, 2,816 tokens) |
| T=2 `PENALTIES=0` == default (zero-penalty cells) | PASS (11 cells, 2,816 tokens) |
| T=2 prompt cache on == off | PASS (11 cells, 2,816 tokens) |
| T=1 chunk 1000 == default | PASS (11 cells, 2,816 tokens) |
| T=2 chunk 1000 == default | PASS (11 cells, 2,816 tokens) |
| T=1 chunk 63 == default | PASS (11 cells, 2,816 tokens) |
| T=2 chunk 63 == default | PASS (11 cells, 2,816 tokens) |
| T=1 warm (cache 8 GiB) == cold | PASS (10 turns) |
| T=2 warm (cache 8 GiB) == cold | PASS (10 turns) |
| main T=1 cold == PR T=1 cold (multi-turn) | PASS (10 turns) |

The T=2 chunk-63 row is the check that failed on the MLX base before the
out-projection fix. It passes here on FP4-Local, and in the MLX re-check
below.

## MLX re-check

Same PR tip `dc3c6e36e`, base
[TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP](https://huggingface.co/TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP),
`--loop-passes 2`. The probe repeats the original failing case: T=2 with
`TF_FLASHNEXT_CHUNK=63` versus the default chunk size.

**MLX T=2 chunk 63 == default: PASS** (5 cells, 1,024 tokens).

That is the confirmation that reducing the out projection before adding the
LoRA cures the cut-point mismatch on the MLX lane tile (eight partial sums
under 64 rows). Logs and the compare summary are in
[mlx-probe/](looped-test-results-2026-12-05-fp4-local/mlx-probe/).

## Performance (fair-bench)

Mirrored A/B with warmup, a noise phase of the base command against itself,
then comparison rounds in the order base, candidate, candidate, base. The
metric is decode tok/s. Verdict is FASTER or SLOWER only if one arm wins every
round and the median gap is above the noise floor.

### T=1: `origin/main` versus the PR binary, FP4-Local

Noise floor 0.28% (two AA rounds). Warmup unscored: 81.262 / 86.041.

| Round | main | PR | gap | better |
|---|---|---|---|---|
| 1 | 86.428 | 86.233 | −0.23% | main |
| 2 | 86.319 | 86.177 | −0.16% | main |
| 3 | 86.589 | 86.589 | +0.00% | tie |

Median gap **−0.16%**. **VERDICT: WITHIN NOISE** (PR better in 0 of 3 rounds;
the gap is under the 0.28% floor). About **86.3 tok/s** on both arms. No T=1
decode regression against stock on this checkpoint.

### T=2: PR binary on FP4-Local (`--loop-passes 2`)

Three decode runs (stock main has no two-pass path, so this is not an A/B
against main): **66.508**, **67.849**, **67.556** tok/s.

### MLX-4bit-MTP reference (prior 2026-12-04 pack)

On the earlier MLX-4bit-MTP fair-bench, recorded in
[looped-test-results-2026-12-04.md](looped-test-results-2026-12-04.md): T=1 was
about **104.7 tok/s** (within noise of main) and T=2 about **76 tok/s**. Those
are a different quant, not a regression of this tip; they are included so the
two bases can be compared. The afternoon MLX re-check was a parity probe, not
a second fair-bench.

## Load time and memory

Test servers used a 65536-token window on CUDA sm_121 (NVIDIA GB10).

- FP4-Local loads in about 48–57 s (one T=1 cache start is the 53.9 s figure).
- The MLX-4bit-MTP re-check loaded in **260.9 s** (T=2 MTP) and 251.4 s
  (T=2 chunk 63). The MLX path repacks experts on the host layer by layer.
- FP4-Local T=1 / stock: model **73.25 GiB**; 8 streams at 2.26 GiB each at a
  65536-token window; **29.8 GiB** left after a 12.2 GiB reserve.
- FP4-Local T=2 (adapter loaded): model **73.60 GiB**; 8 streams at 2.94 GiB
  each; **29.5 GiB** left after a 12.2 GiB reserve.
- MLX T=2 re-check: model **76.93 GiB**; 8 streams at 2.94 GiB each;
  **28.0 GiB** left after a 12.2 GiB reserve.

## Artifacts

Files in
[looped-test-results-2026-12-05-fp4-local/](looped-test-results-2026-12-05-fp4-local/):

| File | Contents |
|---|---|
| `compare.txt` / `parity/compare.txt` | Token-identity compare across the FP4-Local parity runs |
| `parity/run.log` | Scrubbed parity harness log |
| `t1.txt` / `perf/t1.txt` | Fair-bench T=1 receipt (main vs PR on FP4-Local) |
| `perf/t1.json` | Same T=1 receipt as JSON |
| `t2.txt` / `perf/t2.txt` | Three T=2 decode tok/s measurements |
| `pipeline.log` | Scrubbed pipeline status (bin SHAs, contract/parity/perf/MLX steps) |
| `build-status.txt` | Build and host-test exit codes (`TKC_EXIT 0`, `TEST_GOLDEN_EXIT 0`) |
| `contract-loop.log` | Kernel-contract loop PASS/FAIL/SUMMARY (compiler noise dropped) |
| `contract-flashnext.log` | Kernel-contract flashnext PASS/FAIL/SUMMARY, including the stock `fn_row_topk` limits line |
| `mlx-probe/compare.txt` | MLX T=2 chunk 63 versus default: PASS 5 cells, 1,024 tokens |
| `mlx-probe/run.log` | Scrubbed MLX re-check harness log |
| `mlx-probe/serve-pr-T2-mtp.log` | Scrubbed MLX T=2 default serve log |
| `mlx-probe/serve-pr-T2-chunk63.log` | Scrubbed MLX T=2 chunk-63 serve log |
| `refs/` | New T=2 reference completions plus `SHA256SUMS` |

Huge raw build directories and native binaries are not included. Serve-log
paths that named a home directory were scrubbed.
