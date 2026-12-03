# v0.4-rc1 on the Spark (2026-12-03, America/Denver), built from tag looped-adapter-v0.4-rc1 = commit 2e39a6ba7
(c74440a02 differs only in the ROADMAP flag name; the kit builds from the rc1 bundle.) Binary sha256 fd3cbb66494fd681...

Kit result: RESULT FAIL (strict warm == cold token ids). 4 of 8 configs pass, all T=1; the T=2 pair fails; concurrency passes.

| config | warm == cold ids (conv a / conv b, turns 1-4 + repeat) | cache hits | verdict |
|---|---|---|---|
| T1-nodraft | YYYYY / YYYYY | turns 2+, repeat | PASS |
| T1-mtp | YYYYY / YYYYY | turns 2+, repeat | PASS |
| T2-nodraft | NYNYY / YYYNN | turns 2+, repeat | FAIL |
| T2-mtp | NYNYY / YYYNN | turns 2+, repeat | FAIL |
| T2-mtp concurrent (2 convs at once vs alone) | a Y / b Y | | PASS |

TTFT cold -> warm (19k-token prompts, turn 3): T=1 8.8 s -> 0.22 s; T=2 24.8 s -> 0.36 s. Turn 2 (7k new tokens): T=1 8.7 -> 3.3 s; T=2 24.6 -> 8.9 s.

T=2 diagnosis: first divergence is a late greedy flip (conv a turn 1 at token 74 with cached 0; conv a turn 3 at token 9; conv b turn 4 at token 19), identical for no-draft and MTP, and warm repeat == warm turn 4. Controls on a cache-OFF T=2 server: chunk 4096 == chunk 8192 (all Y), chunk 12241 (7-row tail) differs from chunk 8192 on conv b turn 1. So the T=2 prefill is not bit-invariant to how the prompt is cut into passes, and the cache cuts passes at its marks; the evidence points to numeric noise, not a restore bug, but it is not proven (no logits compare).

## Live serve (2026-12-03 02:10 MST, America/Denver)
The operator accepted T=2 with the cache on despite the FAIL. Started with the v0.4-rc binary (2e39a6ba7), --loop-passes 2, cache on (LOOP_PROMPT_CACHE next to the binary), --loop-guard and --tool-think-close, context 262144, 0.0.0.0:18080. Startup: 2 streams, 10.24 GiB each, 7.6 GiB prompt cache, adapter 2 passes. This is now the default of ~/tf-setup/start_looped.sh (old script saved as start_looped.sh.bak-v0.3.2-20261203).
