"""Greedy prompts (the 4 baseline ones + 3 longer) and decode speed against one TensorFold server.

usage: client_mtp.py PORT TAG OUT.json
"""
import json, sys, time, urllib.request

port, tag, out = sys.argv[1], sys.argv[2], sys.argv[3]
base = f"http://127.0.0.1:{port}"
mid = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]["id"]

stock = json.load(open(os.path.expanduser("~/tf-setup/results/stock.json")))["prompts"]
prompts = [(p["prompt"], 160) for p in stock]
facts = "\n".join(
    f"Record {i}: station S{i % 37:02d} measured {(i * 7919) % 1000 / 10:.1f} mm of rain on day {i % 365 + 1}; "
    f"the sensor was calibrated by team {chr(65 + i % 26)} and flagged {'ok' if i % 5 else 'suspect'}."
    for i in range(90)
)
prompts += [
    # longer than one 3,072-row prefill chunk: multi-chunk prefill before the drafted decode
    (facts + "\n\nUsing only the records above, list every station flagged suspect more than twice, then explain your method.", 256),
    ("Write a complete, well-commented Python module implementing a thread-safe LRU cache with TTL expiry, "
     "a decorator wrapper, and unit tests using unittest. Include type hints throughout.", 512),
    ("Explain step by step how a modern CPU executes an instruction, from fetch through retirement, covering "
     "pipelining, branch prediction, out-of-order execution, register renaming and the reorder buffer.", 512),
]


def chat(text, n):
    body = {"model": mid, "messages": [{"role": "user", "content": text}], "max_tokens": n, "temperature": 0, "return_token_ids": True}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    return r, time.time() - t0


res = {"tag": tag, "prompts": [], "speed": []}
for text, n in prompts:
    r, dt = chat(text, n)
    ids = (r.get("tensorfold") or {}).get("token_ids") or []
    msg = r["choices"][0]["message"].get("content") or ""
    res["prompts"].append({"prompt": text[:120], "n_max": n, "token_ids": ids, "text": msg, "finish": r["choices"][0].get("finish_reason"), "secs": round(dt, 3)})
    print(f"[{tag}] {len(ids)} tokens {dt:.1f}s {msg[:100]!r}", flush=True)

speed_prompt = "Write a detailed essay about the history of the printing press and its effect on European society."
for _ in range(3):
    body = {"model": mid, "messages": [{"role": "user", "content": speed_prompt}], "max_tokens": 256, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    first = None
    toks = 0
    with urllib.request.urlopen(req, timeout=3600) as f:
        for line in f:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:])
            if d.get("usage"):
                toks = d["usage"].get("completion_tokens", toks)
            if d.get("choices") and d["choices"][0].get("delta", {}).get("content"):
                if first is None:
                    first = time.time()
    end = time.time()
    rate = (toks - 1) / (end - first) if first and toks > 1 else 0.0
    res["speed"].append({"ttft_s": round((first or end) - t0, 3), "completion_tokens": toks, "decode_tok_s": round(rate, 2)})
    print(f"[{tag}] speed {rate:.2f} tok/s ({toks} tokens)", flush=True)
json.dump(res, open(out, "w"), indent=1)
