# Looped-adapter fork changelog

All notable changes on the `looped-adapter` branch of [ronald337k/TensorFold](https://github.com/ronald337k/TensorFold) are recorded here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the fork versions themselves are `looped-adapter-vX.Y[.Z][-rcN]` (see [RELEASING-FORK.md](RELEASING-FORK.md)). Upstream TensorFold continues to use the root `CHANGELOG.md`.

Upstream base for every entry below, unless an entry says otherwise: `f38491ee6bc12b856d409917e5fc4a8b2ca1f3a0` (`v1.3.6-1480-gf38491ee6`).

## [Unreleased]

## [looped-adapter-v0.6] - 2026-12-03

Promotes `looped-adapter-v0.6-rc1` after the Spark GPU kit passed. Tag: `looped-adapter-v0.6`. Live default on the DGX Spark GB10 as of 2026-12-03 19:14 America/Denver.

### Added

- Public fork documentation: `docs/looped-adapter.md`, this changelog, `docs/RELEASING-FORK.md`, pinned dependency files, `scripts/fetch-looped-deps.sh`, and `scripts/fork-release.sh`.
- A short notice at the top of `README.md` and a pointer at the top of `CHANGELOG.md`.

### Changed

- `start_looped.sh` defaults to the v0.6 binary at `~/tf-setup/releases/v0.6-rc/tensorfold-native` (`LOOP_PROMPT_CACHE` already beside it). Other serve defaults stay as in v0.5.

### Tests

- DGX Spark GB10, kit `~/tf-setup/releases/v0.6-rc/results-20261203-1820/summary.txt`, finished 2026-12-03 19:14 America/Denver: **PASS**. Zero-penalty v0.6==v0.5 at T=1 and T=2 and with `TF_FLASHNEXT_PENALTIES=0`. Penalized MTP==no-draft at both T (greedy and seeded). Penalties changed all 3 greedy prompts. JSON+penalties parsed. 'hello'×300 at frequency 1.0 cut the top token 282→9 at T=1 and 471→10 at T=2. Concurrent penalized and unpenalized streams matched their solo runs. The switch advertised `penalties: false` and returned HTTP 400. All prompt-cache penalized requests returned 200. No T=2 graph fell back to eager. Informational: T=2 cache warm==cold passed; `cached_tokens` was not reported (DIFF). Speed on 512-token prompts: T1-v05-mtp 97.8 tok/s (834/1149 = 73%); T1-mtp zero 103.8 (73%, 1.062× v0.5); T1-mtp presence 1.5 90.8 (830/1230 = 67%, 0.874× zero); T2-v05-mtp 71.5 tok/s (847/1183 = 72%); T2-mtp zero 71.1 (72%, 0.995× v0.5); T2-mtp presence 1.5 71.8 (847/1200 = 71%, 1.010× zero). Binary sha256 `b1dd153d…`, built from `e18a7933a` (replayed on this branch).

## [looped-adapter-v0.6-rc1] - 2026-12-03

Release candidate. Host-tested first; the GPU kit had not finished when the candidate was cut. Promoted to `looped-adapter-v0.6` the same day after the kit passed (see that entry).

### Added

- `presence_penalty` and `frequency_penalty` on the Flash Next CUDA lanes (OpenAI semantics over the reply's tokens) at every T, including MTP, concurrency, the prompt cache, and grammar masks.
- GPU kit: `tools/looped/spark_v06_test.sh`, `client_v06.py`, `compare_v06.py`.

### Fixed

- Rank-lifetime host fixtures set `engine.loop = null` so `test-flashnext-rank-lifetime-host` no longer crashes after the loop field was added (9/57 cases in v0.5).

### Changed

- Switch: `TF_FLASHNEXT_PENALTIES` (default on). Set to `0` to restore v0.5 behavior.

## [looped-adapter-v0.5] - 2026-12-03

### Changed

- `start_looped.sh` defaults to the v0.5-rc binary. Other serve defaults stay as in v0.4 (T=2, cache on when `LOOP_PROMPT_CACHE` is present, `--loop-guard`, `--tool-think-close`, context 262144, `--max-tokens` 32768, thinking on, card sampling, `0.0.0.0:18080`).

### Tests

- Same GPU kit as v0.5-rc1: PASS (see that entry). Live default became this binary.

## [looped-adapter-v0.5-rc1] - 2026-12-03

This is the tree currently on `https://github.com/ronald337k/TensorFold/tree/looped-adapter` (commit `f373014ee091dd7be9ffe7f7d35a4fab4b234fc5`).

### Added

- CUDA graphs for verify windows, shared windows, and rollback replay with the adapter at T≥2 (`TF_FLASHNEXT_LOOP_GRAPHS`, default on).
- Pending DeltaNet rows on the extra pass slots at T≥2 (`TF_FLASHNEXT_LOOP_LATE`, default on).
- GPU kit: `tools/looped/spark_v05_test.sh`, `client_v05.py`, `compare_v05.py`.

### Changed

- T=1 still runs the stock graph and late-row paths. Graphs stay off while `TF_FLASHNEXT_LOOP_DEBUG` is set.

### Tests

- DGX Spark GB10, 2026-12-03 06:30 America/Denver, `~/tf-setup/releases/v0.5-rc/results-20261203-0630/summary.txt`: **PASS**. T=2 MTP with graphs + keep-late: 75.5 tok/s on 512-token prompts, 1.10× v0.4, acceptance 847/1183 (72%).

## [looped-adapter-v0.4] - 2026-12-03

### Changed

- `start_looped.sh` defaults to T=2, the v0.4-rc binary, prompt cache on when `LOOP_PROMPT_CACHE` is present, `--loop-guard`, and `--tool-think-close`.
- The strict T=2 warm==cold cache-identity gate is waived for serving; see the v0.4-rc1 tests and [docs/looped-adapter.md](looped-adapter.md#known-limits).

## [looped-adapter-v0.4-rc1] - 2026-12-03

### Added

- Prompt-cache support with the adapter at every T: extra passes' DeltaNet, conv, and attention KV slots are saved and restored with the snapshot and counted in the cache budget.
- `start_looped.sh` turns the cache on at T=1 (stock path, no `--loop-adapter`), leaves it off at T≥2 unless `LOOP_PROMPT_CACHE` exists next to the binary, and can enable `--loop-guard`, `--tool-think-close`, and `--api-key-file`.
- GPU kit: `tools/looped/spark_cache_test.sh`, `client_cache.py`, `client_warm_ttft.py`, `compare_cache.py`.

### Changed

- Startup refusal for the prompt cache with an adapter is narrowed; `--learn-conversations` remains refused at T≥2.

### Tests

- Host tests added for the extra-slot snapshot path.
- DGX Spark, kit starting 2026-12-02 23:57 America/Denver: T=1 warm==cold **PASS**; T=2 warm==cold **FAIL** (late greedy flips, same with and without MTP); T=2 concurrency vs alone **PASS**. TTFT at ~19k tokens, turn 3: T=1 8.8 s → 0.22 s; T=2 24.8 s → 0.36 s.

## [looped-adapter-v0.3.2] - 2026-12-02

Engine unchanged from v0.2.

### Changed

- `start_looped.sh` coding/agent defaults: context 262144, `--passes` 1 at the time of this tag (later versions default to T=2), thinking on, official Qwen3.8-Flash-Next sampling, `--max-tokens` 32768, `--instruct-sampling card`. `--greedy` restores temperature 0 and thinking off.
- `libtfgrammar.so` (xgrammar v0.2.8) built on the Spark and placed where the v0.2 binary loads it.

## [looped-adapter-v0.3.1] - 2026-12-02

Engine unchanged from v0.2.

### Changed

- `start_looped.sh` listens on all interfaces (`0.0.0.0`) by default, port 18080.

## [looped-adapter-v0.3] - 2026-12-02

Engine unchanged from v0.2.

### Added

- `tools/looped/start_looped.sh` and `stop_looped.sh`, Spark test kit files, and in-tree notes. Default listen address in this tag was 127.0.0.1.

## [looped-adapter-v0.2] - 2026-12-02

### Added

- MTP (speculative) drafts with the adapter: the draft head reads the hidden state after all T passes; verify snapshots and restores every loop cache slot, not only pass 0.

### Tests

- DGX Spark, 2026-12-02 19:17–20:22 America/Denver: **PASS** on every required identity pair, including T=2 and T=3 MTP vs no-draft. Steady T=2 no-draft ≈24.2 tok/s; T=2 + MTP ≈39.8 tok/s (1728/3069 = 56.3% accept).

## [looped-adapter-v0.1] - 2026-12-02

### Added

- Looped Flash Next adapter in the native CUDA engine: `--loop-adapter` and `--loop-passes`, overlay load and fold, looped layer schedule, LoRA hooks, workspace entry, and cross-pass mixer.
- Host tests: `test-flashnext-loop-adapter-host` and `flashnext-loop-adapter-check`.
- Debug mask `TF_FLASHNEXT_LOOP_DEBUG` (off by default).

### Fixed

- Shared-expert recompute wrote the down-projection result into the wrong buffer at one K slice, which made T=2 output garbage. The down lane now writes bf16 into `sh_out16`, `fn_loop_widen` widens it to fp32, and a single-slice mismatch raises `LoopAdapterSharedSlices`. Patch sha256 `4bc8fbb86fab066b027fffeda320f2d4ee99eecb13a0a3d4f2cb9fa332ae35f9`.

### Tests

- T=1 vs stock: identical tokens on four greedy prompts. T=2 after the fix: coherent and deterministic. Steady decode about 37 tok/s stock vs 24.4 tok/s at T=2, no drafts, context 8192.
