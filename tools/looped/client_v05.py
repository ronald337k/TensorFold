#!/usr/bin/env python3
"""v0.5 identity and speed client for one TensorFold server: fixed coding prompts, greedy, token ids, tok/s, acceptance.

usage: client_v05.py PORT TAG OUT.json [--pair]
Every request is greedy (temperature 0) with thinking off, so two servers that compute the same logits return the
same ids. --pair also runs prompts 0 and 1 at once (shared verify windows) and records them beside their solo runs.
"""
import json, sys, threading, time, urllib.request

port, tag, out = sys.argv[1], sys.argv[2], sys.argv[3]
pair = "--pair" in sys.argv[4:]
base = f"http://127.0.0.1:{port}"
mid = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]["id"]


def code_file(seed, n):
    rows = []
    for i in range(n):
        k = (i * 7919 + seed) % 1000
        rows.append(
            f"def handler_{seed}_{i}(request, store):\n"
            f"    \"\"\"Route {i}: validate the payload, look up key {k} and return a JSON reply.\"\"\"\n"
            f"    data = request.json() or {{}}\n"
            f"    if 'id' not in data:\n"
            f"        return {{'error': 'missing id', 'code': {400 + i % 7}}}\n"
            f"    item = store.get(data['id'], default={k})\n"
            f"    return {{'ok': True, 'item': item, 'route': {i}}}\n"
        )
    return "\n".join(rows)


PROMPTS = [
    ("You are a senior Python engineer.", "Write a complete Flask app with a /todos REST API (list, create, update, delete) backed by SQLite, with input validation and error handling. Output only code."),
    ("You are a senior Python engineer.", "Here is a module:\n\n" + code_file(5, 30) + "\n\nRefactor it so the 30 handlers share one validation helper and one lookup helper. Output only the new code."),
    ("You are a senior frontend engineer.", "Write a single-file HTML page with inline CSS and JavaScript for a responsive landing page of a coffee shop: header, hero, menu grid, contact form with client-side validation. Output only the HTML."),
]
SPEED = [
    ("You are a senior TypeScript engineer.", "Implement a typed LRU cache class in TypeScript with get, set, delete, has, size, and an onEvict callback, plus Jest tests covering eviction order. Output only code."),
    ("You are a senior Go engineer.", "Write a Go HTTP server with graceful shutdown, structured logging, a /healthz endpoint and a rate-limited /api/echo endpoint, plus a table-driven test. Output only code."),
]


def ask(system, user, n):
    body = {"model": mid, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": n, "temperature": 0, "return_token_ids": True, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    secs = time.time() - t0
    tf = r.get("tensorfold") or {}
    spec = r.get("speculative") or {}
    usage = r.get("usage") or {}
    return {"token_ids": tf.get("token_ids") or [], "text": (r["choices"][0]["message"].get("content") or "")[:200],
            "finish": r["choices"][0].get("finish_reason"), "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"), "ttft_s": tf.get("time_to_first_token"),
            "tok_s": tf.get("tokens_per_second"), "accepted": spec.get("accepted"), "drafted": spec.get("drafted"), "secs": round(secs, 3)}


res = {"tag": tag, "identity": [], "speed": [], "pair": None}
ask("You are terse.", "Say ok.", 4)  # warm-up (graphs are captured on a slot's second run)
for i, (s, u) in enumerate(PROMPTS):
    r = ask(s, u, 256)
    res["identity"].append(r)
    print(f"[{tag}] identity {i}: {r['completion_tokens']} tok, {r['tok_s']} tok/s, accepted {r['accepted']}/{r['drafted']}", flush=True)
for i, (s, u) in enumerate(SPEED):
    r = ask(s, u, 512)
    res["speed"].append(r)
    print(f"[{tag}] speed {i}: {r['completion_tokens']} tok, {r['tok_s']} tok/s, accepted {r['accepted']}/{r['drafted']}, ttft {r['ttft_s']}", flush=True)
if pair:
    got = [None, None]

    def go(k):
        got[k] = ask(PROMPTS[k][0], PROMPTS[k][1], 256)

    th = [threading.Thread(target=go, args=(k,)) for k in (0, 1)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    res["pair"] = got
    for k in (0, 1):
        same = got[k]["token_ids"] == res["identity"][k]["token_ids"]
        print(f"[{tag}] pair {k}: == alone {same}, {got[k]['tok_s']} tok/s", flush=True)
json.dump(res, open(out, "w"), indent=1)
