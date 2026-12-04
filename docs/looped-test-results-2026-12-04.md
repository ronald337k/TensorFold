# Looped adapter GPU test results, 2026-12-04

Record of the GPU checks run on `pr/looped-adapter` at tip
`fd27b3d70fd020bd53be83da8673208bbc8bcb1c`. These results are kept here so
they stay in the repo; a pull request for the looped adapter is deferred until
the NVIDIA FP4 base is ready and the T=2 prefill cut-point issue below is
fixed.

The feature under test is a quality and capability change, not a speedup.
`--loop-passes 1` (T=1) must stay bit-identical to stock. `--loop-passes 2`
(T=2) is expected to be slower and to give different answers from stock.
Parity at T=2 means the T=2 paths agree with each other (graphs on versus off,
late logs on versus off, MTP on versus off). Performance at T=1 is checked for
no regression against `origin/main`; T=2 numbers record the cost of the second
pass.

Times below are America/Denver (MST, UTC-7) on the night of 3–4 December 2026.
Hardware: one NVIDIA GB10 (sm_121). Model:
[TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP](https://huggingface.co/TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP)
(snapshot `2b170fa6309d5d1ee380b35636075fac7945f286`). Adapter checkpoint:
`ckpt_final.safetensors`. Servers used a 65536-token window on a dedicated
test port. The live v0.6-rc server was not used as a test target and was
restored afterwards.

## What was tested

Branch `pr/looped-adapter` (not modified by this results commit):

| Commit | Subject |
|---|---|
| `715d638c8` | presence and frequency penalties on the CUDA lanes |
| `b7295e87e` | looped adapter overlay and pass schedule |
| `9eab7a5cb` | MTP drafts with the looped adapter at two passes or more |
| `57e0a46b7` | prompt-cache states with the looped adapter's extra slots |
| `fd27b3d70` | CUDA graphs and pending DeltaNet rows (tip) |

`origin/main` at the time of the build was `78d4b0211`. T=1 comparisons used a
native sm_121 build of that revision. T=2 cost used the v0.6-rc native binary
as the same-feature baseline (main has no two-pass path).

The first kernel-contract run on this branch failed gate 4 for `fn_loop_up_f32`
because the stress inputs were too weak (mirrored halves cancelled inside each
32-lane chain at rank 128, so simulated fp16 sums were exact). The overlay
commit was fixup-amended so those inputs are odd integers that stay exact in
fp32 and miss in fp16/bf16 by at least 100×. No threshold was loosened. All
results below are from tip `fd27b3d70` after that fix. Host checks on the tip
(fmt, `git diff --check`, the looped-adapter host tests, `compile-cuda-tests`,
`test-kernel-contract`, lean 88 vs 88 with 0 new, `pr_check`) passed.

Checks run on the GPU:

- kernel-contract gates 1–4 for the nine `fn_loop_*` kernels, plus planted
  controls and live register limits
- a scratch tolerance probe (not part of the branch) for measured max error
  and ULP, especially `up_bf16` and `swiglu_sums`
- T=1 token identity versus main: greedy and seeded, MTP on and off, and the
  PR binary with no `--loop-adapter` flag
- T=2 parity: default, `TF_FLASHNEXT_LOOP_GRAPHS=0`, `TF_FLASHNEXT_LOOP_LATE=0`,
  MTP on versus off, penalties off versus default
- prompt-cache on versus off, and warm versus cold multi-turn
- chunk-size invariance (`TF_FLASHNEXT_CHUNK=1000` versus the default 3072)
- the v0.6-rc penalties kit, pointed at the PR runs
- a fair-bench mirrored A/B for T=1 decode tok/s (main vs PR) and T=2 decode
  tok/s (v0.6-rc vs PR)

Raw summaries sit in [looped-test-results-2026-12-04/](looped-test-results-2026-12-04/).

## Kernel contract

`tf-cuda-test kernel-contract loop` on the GB10, after the up-kernel stress
fix: **PASS**, rc=0.

> 22 kernels: 22 pass gates 1–4, 0 fail, 0 known findings; 13 controls: 13 red
> as planted, 0 missed; 0 limit problems.

All thirteen planted controls tripped (inkling2 controls plus the loop
`short_k`, `short_rank`, `rms_divisor` and `stale_y` controls). Live register
limits matched the records (30, 24, 24, 37, 38, 24, 16, 23, 10 registers for
rms, down_bf16, down_f32, up_bf16, up_f32, entry, mixer, swiglu, widen).

Shapes, worst fraction of the declared bound:

| Kernel | worst / bound |
|---|---|
| `fn_loop_rms` | 0.161 |
| `fn_loop_down_bf16` | 0.046 |
| `fn_loop_down_f32` | 0.057 |
| `fn_loop_up_bf16` | 0.990 |
| `fn_loop_up_f32` add | 0.311 |
| `fn_loop_up_f32` store | 0.173 |
| `fn_loop_entry` | 0.996 |
| `fn_loop_mixer` | 0.996 |
| `fn_loop_swiglu` act | 0.927 |
| `fn_loop_swiglu` sums | 0.334 |
| `fn_loop_widen` | 0.000 |

Sums gate (simulated fp16 / bf16 miss margin versus the declared need):

| Kernel | result | fp16 | bf16 |
|---|---|---|---|
| `fn_loop_rms` | exact at k 2560 | inf | 6462× |
| `fn_loop_down_bf16` | exact at k 20480 | 1.46e9× | 4.28e9× |
| `fn_loop_down_f32` | exact at k 20480 | 1.29e9× | 4.03e9× |
| `fn_loop_up_bf16` | within bound at k 128 (`f16=0, bf16=0, exact=false`) | inf | 1.0× |
| `fn_loop_up_f32` add | exact at k 128 | inf | 68163× |
| `fn_loop_up_f32` store | exact at k 128 | inf | 138310× |
| `fn_loop_swiglu` sums | within bound at k 32 (`f16=0, bf16=0, exact=false`) | 0× | 0.4× |

The full PASS/FAIL/SUMMARY log is in `contract-loop.log`.

## T=1 identity versus main

**PASS.** Every required cell was bit-identical to stock main (11 cells, 2816
tokens each): greedy identity and speed prompts, plus seeded sampling (two
prompts at temperature 0.8, seeds 11 and 12) and a long prompt run twice.

| Comparison | Result |
|---|---|
| PR T=1 (`--loop-passes 1`) MTP == main MTP | PASS |
| PR T=1 no-draft == main no-draft | PASS |
| PR with no adapter flag, MTP == main MTP | PASS |
| main MTP == main no-draft (control) | PASS |
| PR T=1 MTP == PR T=1 no-draft | PASS |

T=1 stays bit-identical with the prompt cache on, and with
`TF_FLASHNEXT_CHUNK=1000` (see below).

## T=2 parity

T=2 paths must agree with each other. They are not required to match stock.

| Comparison | Result |
|---|---|
| T=2 MTP == T=2 no-draft | PASS (11 cells, 2816 tokens) |
| T=2 `TF_FLASHNEXT_LOOP_GRAPHS=0` == default | PASS (11 cells, 2816 tokens) |
| T=2 `TF_FLASHNEXT_LOOP_LATE=0` == default | PASS (11 cells, 2816 tokens) |
| T=2 `TF_FLASHNEXT_PENALTIES=0` == default (zero-penalty cells) | PASS (11 cells, 2816 tokens) |
| T=2 prompt cache on == off | **FAIL** (11 cells, 2816 tokens; differ `identity2@153`, `long0@69`, `long1@69`) |

The FAIL is diagnosed in the next section. It is not a graphs or late-logs
mismatch, and it is not an MTP mismatch.

## T=2 prompt cache on versus off: diagnosis

The FAIL is real and reproducible, but it is not a bug in saving or restoring
the extra-pass DeltaNet/attention slots. It is T=2 prefill sensitivity to
where the prompt is cut into passes. The cache happens to cut a short prompt
as a 63-row pass plus a 1-row tail, and that cut alone is enough.

Evidence:

1. In the T=2 cache-on serve log, the failing `identity2` prompt (64 tokens)
   was a cache *miss* (`resumed at 0`). Nothing was restored, yet the
   completion still diverged from cache-off at token 153.
2. With `--loop-adapter`, in-pass cache marks are disabled because their
   layout names only the model's own slots, so a pass stops at each mark.
   One planned mark sits one token before the end of a short prompt, which
   yields a 63+1 split. That rule is in the prompt-states commit (`57e0a46b7`)
   and is also how v0.6-rc behaves.
3. Diagnostic cell **D1**: cache off, `TF_FLASHNEXT_CHUNK=63` (so a 64-token
   prompt is still cut 63+1). `identity2` matched the cache-on tokens exactly
   and diverged from normal cache-off at the same index 153. The cut alone
   reproduces the FAIL, with no save or restore involved. The serve line was
   `prompts in passes of up to 63 rows, no prompt cache`.
4. **D2** (cache on, `--no-drafts`) and **D3** (cache on, repeated) both
   matched cache-on again, including `identity2@153`. The divergence is
   deterministic and does not depend on MTP.
5. The same first difference (`identity2` at token 153) is already present in
   the v0.6-rc T=2 cache-on versus cache-off results. This is not a regression
   introduced on `pr/looped-adapter` after v0.6.
6. T=1 is bit-identical across the same cuts, so the sensitivity is in a step
   that runs only at T=2. Large cuts are fine (`TF_FLASHNEXT_CHUNK=1000`
   versus 3072 passed at T=2). A few-row tail is not. That matches an earlier
   note that a pass size leaving a 3-row tail can flip T=2 prefill.

The adapter's own LoRA kernels are row-independent, so they are unlikely to be
the cut-sensitive step. Which T=2 step depends on pass size is still open; it
needs a GPU comparison of hidden states for a 64-row pass versus 63+1.

Because the cause is cut-point sensitivity rather than a broken snapshot, the
prompt cache was left on at T≥2. Refusing the cache (as `--learn-conversations`
is already refused at two passes or more) would not remove the sensitivity: a
T=2 prompt that happens to leave a short last pass would still differ, cache
or not, and it would drop a cache the user already accepted for live T=2
serving.

First-difference table (`None` means identical token ids):

| Run | vs T=2 cache off (default 3072) | vs T=2 cache on |
|---|---|---|
| D1: cache off, chunk 63 | `identity2@153` | identical |
| D2: cache on, no-draft | `identity2@153` | identical |
| D3: cache on, repeated | `identity2@153` | identical |

The long-prompt differences (`long0@69`, `long1@69`) in the original compare
were not re-probed with a forced 63+1 cut; D1 already shows that the short
`identity2` failure is explained by the cut.

## Chunk-size invariance

| Comparison | Result |
|---|---|
| T=1 `TF_FLASHNEXT_CHUNK=1000` == default 3072 | PASS (11 cells, 2816 tokens) |
| T=2 `TF_FLASHNEXT_CHUNK=1000` == default 3072 | PASS (11 cells, 2816 tokens) |

The T=2 pass at 1000 versus 3072 is required only as information in the
compare script; it passed anyway. The 63+1 split in the section above is a
much shorter tail than 1000.

## Warm versus cold prompt cache

| Comparison | Result |
|---|---|
| T=1 warm (8 GiB cache) == cold, multi-turn | PASS (10 turns; warm `cached_tokens` `[0, 12241, 18924, 18982, 19043, 25, 12237, 18922, 18980, 19041]`) |
| T=2 warm (8 GiB cache) == cold, multi-turn | DIFF, informational (10 turns; differ `at3`, `bt4`, `btrepeat`; turn 6 had `cached_tokens` 0 at T=2 versus 25 at T=1) |
| main T=1 cold == PR T=1 cold, multi-turn | PASS (10 turns, all cold `cached_tokens` 0) |

The T=2 warm/cold differences are the same class of issue as cache on versus
off: T=2 prefill is not bit-invariant to the cut points the cache introduces.
Cache hits and TTFT otherwise behave as designed. This matches the existing
T≥2 prompt-cache waiver recorded for v0.6.

## Penalties kit

The v0.6-rc compare script, pointed at the PR T=1/T=2 runs (and at main T=1
and the recorded v0.5 T=2 baseline for the zero-penalty identity cells):
**RESULT PASS**.

Selected checks (all PASS unless noted):

- T=1 and T=2 zero-penalty greedy: PR == v0.5 baseline; no-draft == MTP
- T=1 and T=2 penalized greedy and seeded: MTP == no-draft
- `capabilities.penalties` is true; a nonzero penalty changes greedy output
  on all three prompts; `json_object` plus penalties returns parseable JSON
- frequency 1.0 cuts the most repeated token (`hello` ×300): T=1 282 → 9,
  T=2 471 → 10
- concurrent penalized and unpenalized streams match the same request alone
- `TF_FLASHNEXT_PENALTIES=0`: capability false, `presence_penalty` 1.5
  refused with HTTP 400
- T=2 cache-on penalized requests all HTTP 200; warm repeat == cold; cold
  penalized == cache-off. One informational DIFF:
  `cached_tokens` was `None` on the repeated-request field the script reads
  (the serve log still shows kept-state resumes)

Decode tok/s of the 512-token prompts in that kit (not the fair-bench
receipt; MTP acceptance is accepted/drafted):

| Tag | Setting | tok/s | acceptance |
|---|---|---|---|
| T1-v05-mtp | zero | 92.0 | 834/1149 = 73% |
| T1-mtp (PR) | zero | 103.0 | 834/1149 = 73% |
| T1-mtp (PR) | presence 1.5 | 90.8 | 830/1230 = 67% |
| T1-nodraft | zero | 36.9 | — |
| T2-v05-mtp | zero | 71.5 | 847/1183 = 72% |
| T2-mtp (PR) | zero | 71.8 | 847/1183 = 72% |
| T2-mtp (PR) | presence 1.5 | 72.6 | 847/1200 = 71% |
| T2-nodraft | zero | 24.3 | — |

T=1 MTP zero-penalty versus v0.5: 1.119×. T=2 MTP zero-penalty versus v0.5:
1.004×.

## Performance (fair-bench)

Mirrored A/B with warmup, a noise phase of the base command against itself,
then comparison rounds in the order base, candidate, candidate, base. The
metric is decode tok/s over two 512-token greedy prompts, MTP on, prompt cache
off. Verdict is FASTER or SLOWER only if one arm wins every round and the
median gap is above the noise floor.

### T=1: `origin/main` versus the PR binary (no adapter flag)

Noise floor 0.30% (two AA rounds). Warmup unscored: 101.043 / 105.168.

| Round | main | PR | gap | better |
|---|---|---|---|---|
| 1 | 104.722 | 104.789 | +0.06% | PR |
| 2 | 104.772 | 104.661 | −0.11% | main |
| 3 | 104.566 | 104.571 | +0.00% | PR |

Median gap **+0.00%**. **VERDICT: WITHIN NOISE** (PR better in 2 of 3 rounds).
No T=1 decode regression.

### T=2: v0.6-rc versus the PR binary (`--loop-passes 2`)

Noise floor 0.15% (one AA round). Warmup unscored: 74.119 / 75.835.

| Round | v0.6-rc T=2 | PR T=2 | gap | better |
|---|---|---|---|---|
| 1 | 76.0325 | 75.752 | −0.37% | v0.6-rc |
| 2 | 76.1995 | 75.7425 | −0.60% | v0.6-rc |

Median gap **−0.48%**. The harness reported **SLOWER**, with the warning that
only two comparison rounds were taken, so one arm can win every round by
chance at least half the time and the verdict rests on the noise floor alone.

For scale, T=2 costs about 27% of T=1 decode speed on this model (about 76
versus 105 tok/s with MTP). That is the expected cost of the second pass, not
a claim that the branch is a speedup.

## Tolerance numbers

Measured by a scratch probe in `gates.zig` (worst `|got-want|`, worst ULP of
the output type, worst q = error / allowed bound). That patch is not on this
branch. The runner was built from tip `fd27b3d70` plus the probe only.

`up_bf16` (declared `sums.f16=0`, `sums.bf16=0`, `exact=false`):

| Gate | max \|err\| | max rel | max ULP | worst q |
|---|---|---|---|---|
| shapes | 9.7646e-3 | 1.000 | 255.465 | 0.9897 |
| sums | 2.0480e3 | 3.0766e-3 | 0.500 | 0.3915 |

Sums miss margins: fp16 inf, bf16 0.994×, consistent with the declaration.
The large absolute error on the sums gate is on ~1e6-scale integer sums; 0.5
ULP of bf16 is the meaningful figure there.

`swiglu` act rows (bf16):

| Gate | max \|err\| | max rel | max ULP | worst q |
|---|---|---|---|---|
| shapes | 1.4832e-2 | 7.2564e-3 | 1.366 | 0.9270 |

`swiglu_sums` (fp32 group sums; same declaration as `up_bf16`):

| Gate | max \|err\| | max rel | max ULP | worst q |
|---|---|---|---|---|
| shapes | 4.1933e-2 | 2.5120e1 | 3.505e8 | 0.3343 |
| sums | 2.4602e-2 | 1.3586e0 | 1.253e7 | 0.1567 |

Sums miss margins: fp16 0.050×, bf16 0.365×, consistent with the declaration.
The ULP figures are inflated when the exact answer is near zero; worst q
(fraction of the allowed bound) is the figure to use.

Other `fn_loop_*` probe lines are in `tolerance-loop.log`. Down and up_f32
sums were exact (max error 0, 0 ULP) on the stress inputs.

## Learn / recall / “improves over time” features

The T=2 cache divergence is not caused by an upstream feature that learns or
adapts over time. D1 reproduces it with the prompt cache off and no such flag
set.

Defaults in `zig/src/core/engine_api.zig` (all off unless a flag is passed):

| Flag | Field | Default |
|---|---|---|
| `--learn` / `--learn-dir` / `--learn-gib` | `learn: ?[]const u8` | `null` (off). Shared prompt prefixes on disk; refused on CUDA. |
| `--learn-conversations` | `learn_conversations: bool` | `false`. Also refused at T≥2 on this branch (no disk image for extra slots). |
| `--slide` | `slide: bool` | `false`. Sliding Weights / Living Weights, live learning into served weights. |
| `--recall` / `--recall-dir` / `--recall-read-only` | `recall: bool` | `false`. Recall's record of drafts from earlier requests. The Flash Next host path does not reference it. |
| `--spill-gib` | `spill` | `.off` |
| `--compact-at` | (compaction threshold) | not enabled in these runs |

No test cell and no v0.6-rc start command passed any of those flags.

Release-note entries that look like “learns / adapts / improves over time”
are opt-in or are about other families. Two that apply to Flash Next or the
prompt cache:

- Unreleased CHANGELOG, prompt-cache intermediate checkpoints (`#1953`):
  “The prompt cache can keep a bounded ladder of intermediate checkpoints
  under a long prompt's history mark, so a later, compacted prompt resumes
  inside its retained prefix instead of the shared cut. […]
  `TF_PROMPT_INTERMEDIATE=1` enables it for Flash Next on CUDA; it stays off
  by default.”
- 1.0.0-era CHANGELOG on `--learn` (`#` in the native CUDA refusal):
  “The native CUDA server refuses `--learn` at startup, and `--learn-dir` and
  `--learn-gib`, which turn it on, with one line: `--learn learns prompt
  prefixes on Macs only: serve without --learn, --learn-dir or --learn-gib on
  CUDA`.”

`--slide` / Living Weights also learns facts into the model, but only when
`--slide` is set; without learned facts, replies are unchanged. It was not
used here.

One default-on piece does adapt how *marks* are placed: the prompt cache can
keep a mark for a prompt a client repeats, or for a shared prefix (the fork
rule). That only chooses where a pass is cut. It can trigger the T=2
cut-point sensitivity; it is not the numerical cause. D1 has the cache off,
so that mark planner is not involved, and the 63+1 cut still matches
cache-on.

## Open issue and next steps

1. **Find the T=2 step that is sensitive to pass size.** Compare hidden
   states, and then logits, for a 64-row T=2 prefill versus the same prompt
   cut 63+1, with the cache off. The adapter LoRA kernels are an unlikely
   first suspect (they are row-independent). Until that step is fixed, T=2
   replies can flip when a short tail pass appears, including when the
   prompt cache stops at a mark one token before the end.
2. **Move the test and serve base to the NVIDIA FP4 Flash Next checkpoint**,
   and build the looped-adapter path with that quant, before opening a pull
   request. Tonight's numbers are on the MLX 4-bit MTP export.

No code on `pr/looped-adapter` was changed for this results commit. The
branch tip remains `fd27b3d70`.

## Artifacts

Files in [looped-test-results-2026-12-04/](looped-test-results-2026-12-04/):

| File | Contents |
|---|---|
| `compare.txt` | Token-identity compare across the parity runs |
| `t1.txt` | Fair-bench T=1 receipt (main vs PR) |
| `t2.txt` | Fair-bench T=2 receipt (v0.6-rc vs PR) |
| `penalties-summary.txt` | v0.6-rc penalties kit compare |
| `contract-loop.log` | Kernel-contract PASS/FAIL/SUMMARY (compiler noise dropped) |
| `tolerance-loop.log` | Tolerance probe TOL/PASS/FAIL/SUMMARY lines |
| `diag-status.txt` | D1–D3 run log (start/end times) |
| `diag-compare.txt` | First-difference table for D1–D3 versus cache on/off |
| `diag-serve-excerpts.txt` | Scrubbed serve lines: pass size, cache hits, `resumed at` |
