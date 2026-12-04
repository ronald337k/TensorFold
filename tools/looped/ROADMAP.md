# Looped Flash Next on the Spark: what is missing or off, and the build order

Target setup: DGX Spark (GB10), TensorFold v0.2 looped binary, MLX 4-bit Qwen3.8-Flash-Next + alesha-pro looped adapter, a coding agent over the LAN. Written 2026-12-02 (America/Denver) from the live log, `/v1/models`, the startup warnings and the adapter code.

Status key: **on** = works now; **off** = available but not turned on; **refused** = the adapter blocks it; **missing** = this engine doesn't have it (stock TensorFold too).
T=1 means `--loop-passes 1`, where the adapter isn't loaded and the server is the stock model. T=2 means two loop passes with the adapter.

## Build order

### v0.4: prompt cache and free agent flags

**1. Prompt cache (multi-turn TTFT)**
- **What it gives you:** Each agent turn only prefills its new tokens instead of the whole conversation. Live TTFT is now 8 s at a 6k-token prompt and 49 s at 36k, because every turn re-prefills. With the cache, a follow-up turn should take seconds, roughly in proportion to the new tokens.
- **T=1:** refused today, only because `--loop-adapter` is on the command line. The adapter isn't even loaded at T=1. *Flag-only fix:* start without `--loop-adapter` at T=1 and drop `--prompt-cache-gib 0`. That works with the current v0.2 binary. v0.4 does it in `start_looped.sh` automatically.
- **T=2:** refused. v0.4 code saves and restores each extra pass's DeltaNet and conv states and its attention KV in the same snapshot as pass 0. It also counts their bytes in the cache budget and refuses a state whose slot shape differs. States stay in RAM, not on disk.
- **Effort:** T=1 is minutes (script only). T=2 is about a day: code and host tests are done in v0.4-rc. A ~1.5 h GPU test is still needed.
- **Risk:** Low at T=1 (the stock cache path). Medium at T=2: the warm-turn output has to equal cold prefill. The GPU kit checks token identity.
- **Memory note:** Unified memory is shared. With the default cache budget, the server may fit 2 streams instead of 3 at 262144 context. Read the startup line, and use `--prompt-cache-gib N` to trade cache size against streams.

**2. Agent-safety flags (flags only, no code)**
- `--loop-guard`: closes reasoning that repeats itself word for word. This is the "looping" you saw. `/v1/models` already reports `loop_guard: true`, so the engine supports it. **Off.** Works at T=1 and T=2.
- `--tool-think-close`: with thinking on, a required tool call closes its think block early enough that the call fits in `max_tokens`, instead of ending with `finish_reason: length`. **Off.** Both T.
- `--thinking-reserve N`: lets reasoning use N tokens beyond `max_tokens`, so the answer isn't starved. **Off.** Both T.
- **Effort:** minutes (script defaults, all overridable). **Risk:** low. `--loop-guard` can cut a legitimately repetitive passage. Use `--loop-guard` (close the think block), not `--loop-guard-stop` (end the reply).

**3. API key (LAN exposure)**
- **What it gives you:** The startup log warns `non-loopback server has no API key; requests are open`. Anyone on the LAN can use the GPU.
- **Status:** off at both T.
- **Fix:** `--api-key-file` with a 0600 file. Your agent then sends `Authorization: Bearer …`.
- **Effort:** minutes. **Risk:** only that the agent must be given the key.

**4. Verify concurrency at T=2 with MTP**
- **What it gives you:** Confidence that your 3 parallel agent streams are correct at T=2. Today only single-stream identity is proven.
- **Status:** T=1 is the stock path. T=2 is **untested**.
- **Effort:** included in the v0.4 GPU kit (about 15 min). **Risk:** none to test. If it fails, the fix comes before any T=2 production use.

### v0.5: T=2 speed (in service 2026-12-03)

**5. CUDA window, shared-window and rollback graphs with the adapter**
- **What it gives you:** Fewer kernel launches per decode/verify round at T≥2. This should raise T=2+MTP above about 40 tok/s per stream (stock MTP is about 62).
- **Status:** on at T=1. v0.5-rc1: on at T≥2 (keys extended with the extra passes' Keeps and the adapter scratch; `TF_FLASHNEXT_LOOP_GRAPHS=0` turns it off). GPU kit PASS 2026-12-03: T=1 and T=2 identity held; T=2 graphs+late 75.5 tok/s vs v0.4 68.4 (1.10×) at the same 72% acceptance. Live default is the v0.5-rc binary.
- **Effort:** 1–2 days. **Risk:** medium (graph replay must swap the extra spares too). The identity kit covers it.

**6. `TF_FLASHNEXT_KEEP_LATE` (pending DeltaNet rows) at T≥2**
- **What it gives you:** Less work per MTP verify round. Accepted rows land in the state late instead of being replayed.
- **Status:** on at T=1. v0.5-rc1: on at T≥2 with a log for each extra DeltaNet slot (`TF_FLASHNEXT_LOOP_LATE=0` turns it off). GPU kit PASS 2026-12-03 (keep-late alone 72.3 tok/s vs v0.4 68.4; combined with graphs 75.5). Live default on.
- **Effort:** 1 day. **Risk:** medium (rollback correctness).

### v0.6: sampling quality for coding (in service 2026-12-03)

**7. Presence/frequency penalties on Flash Next CUDA**
- **What it gives you:** The model card's thinking-off set uses presence_penalty 1.5 against repetition. The startup log says it is "not served: this engine applies no penalties". `/v1/models` reports `penalties: false`. A client that sends a nonzero penalty gets HTTP 400.
- **Status:** served at every T on the CUDA lanes (core's `penalty_rows` counts, `tf_penalize_rows` on the device for MTP windows, the same rounding on the host for undrafted rows), with MTP, concurrency, the prompt cache and grammar masks. Output-only counts (vLLM). `TF_FLASHNEXT_PENALTIES=0` restores v0.5. GPU kit PASS 2026-12-03: zero-penalty v0.6==v0.5 at T=1 and T=2; penalized MTP==no-draft at both T. T=2 zero 71.1 tok/s vs v0.5 71.5 (0.995×) at the same 72% acceptance; presence 1.5 71.8 tok/s at 71%. T=1 presence 1.5 90.8 vs 103.8 tok/s (0.874×), acceptance 73%→67%. Live default is the v0.6-rc binary.
- **Effort:** 2–3 days (port the logits-edit pass to the CUDA lanes, then exactness tests). **Risk:** medium. With the penalty at 0, output must stay unchanged.

### v0.7: persistence and capacity

**8. Prompt states on disk at T≥2 (`--learn-conversations`)**
- **What it gives you:** Conversation states survive a server restart and can spill past RAM.
- **Status:** T=1: allowed in v0.4 (the stock disk image). T≥2: **refused** (the disk image has no extra-slot layout).
- **Effort:** 1–2 days. **Risk:** low to medium.

**9. KV paging with the adapter**
- **What it gives you:** More streams, or longer windows, from the same memory. Pages are allocated as used instead of a full 262144-token reservation per stream.
- **Status:** T=1: stock behavior. T≥2: **refused**.
- **Effort:** 3+ days. **Risk:** medium to high.

### Later / low value for a single-GPU coding agent

| # | Item | T=1 | T≥2 | Value to you | Effort / risk |
|---|---|---|---|---|---|
| 10 | Decode CUDA graph (`cuda_round_graph`) | env opt-in | refused | Small decode speedup | 1–2 d / medium |
| 11 | `logprobs` / `prompt_logprobs` | missing (stock) | missing | Only if your agent scores options | 2 d / low |
| 12 | Tensor parallel (`--tp`) | n/a | refused | None (one GPU) | — |
| 13 | `--slide`, pockets (taught folders) | stock | refused | None for you now | — |
| 14 | `cache_salt` / per-key cache isolation | off | off | Only for multi-user | flag once the cache works |
| 15 | Thinking budget | flag available (`thinking_budget: true`) | same | Caps runaway reasoning. Prefer a per-request `reasoning_effort` or `thinking_budget` over a global cap | flag / low |

### Already fixed (for the record)
- Structured output / required tool calls: `libtfgrammar.so` (xgrammar v0.2.8) built on the Spark in v0.3.2. `structures: true`. A JSON request now returns HTTP 200 instead of 400.
- `max_tokens` was 4096, which caused the "looping" cutoffs. It is now 32768 by default.
- Sampling: official card values (thinking 1.0/0.95/20; thinking-off 0.7/0.8/20), thinking on.
- Tool-call parsing: the server parses the checkpoint chat template's tool calls (`thinking_switch`, `reasoning: true`). There is no separate parser flag to set. `--tool-think-close` (item 2) is the remaining agent-side tweak.

## Quick wins available with the current v0.2 binary (flags only, next restart)
1. At T=1: drop `--loop-adapter` and `--prompt-cache-gib 0`. This gives the stock prompt cache and warm turns.
2. `--loop-guard --tool-think-close`.
3. `--api-key-file ~/tf-setup/api-key` (chmod 600).
4. Optional: `--thinking-reserve 4096`.
