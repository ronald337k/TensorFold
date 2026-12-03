"""Multi-turn prompt-cache check against one TensorFold server: fixed turns, greedy replies, token ids and TTFT.

usage: client_cache.py PORT TAG OUT.json [--pair]
The assistant turns are fixed text, so every server sees the same prompts whatever it replies.
--pair also runs two conversations at once (each must equal its run alone).
"""
import json, sys, threading, time, urllib.request

port, tag, out = sys.argv[1], sys.argv[2], sys.argv[3]
pair = "--pair" in sys.argv[4:]
base = f"http://127.0.0.1:{port}"
mid = json.load(urllib.request.urlopen(base + "/v1/models"))["data"][0]["id"]


def code_file(seed, n):
    """A long, deterministic Python file (about 60 tokens a function)."""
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


def conversation(seed):
    system = "You are a senior software engineer helping build a small web app. Answer concisely."
    turns = [
        (f"Here is our app's routing module:\n\n```python\n{code_file(seed, 110)}\n```\n\nSummarise what these handlers do in three sentences.",
         "They validate a JSON payload, look up an item in the store and return a JSON reply with the route number."),
        (f"Here is the second module:\n\n```python\n{code_file(seed + 1, 60)}\n```\n\nWhich handler returns code 403 for a missing id? Name one.",
         "handler_%d_3 returns 403 when the id is missing." % (seed + 1)),
        ("Write a Flask app factory that registers handler_%d_0 and handler_%d_1 as POST routes. Code only." % (seed, seed),
         "```python\nfrom flask import Flask\n\ndef create_app(store):\n    app = Flask(__name__)\n    return app\n```"),
        ("Now add a pytest test for the factory that posts an empty JSON body and checks the error reply.", None),
    ]
    return system, turns


def ask(messages, n=96):
    body = {"model": mid, "messages": messages, "max_tokens": n, "temperature": 0, "return_token_ids": True,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    secs = time.time() - t0
    tf = r.get("tensorfold") or {}
    usage = r.get("usage") or {}
    spec = r.get("speculative") or {}
    return {"token_ids": tf.get("token_ids") or [], "text": r["choices"][0]["message"].get("content") or "",
            "finish": r["choices"][0].get("finish_reason"), "prompt_tokens": usage.get("prompt_tokens"),
            "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
            "ttft_s": round(tf.get("time_to_first_token") or secs, 3), "secs": round(secs, 3),
            "tok_s": tf.get("tokens_per_second"), "accepted": spec.get("accepted"), "drafted": spec.get("drafted")}


def run(seed, label):
    system, turns = conversation(seed)
    messages = [{"role": "system", "content": system}]
    rows = []
    for i, (user, reply) in enumerate(turns):
        messages.append({"role": "user", "content": user})
        r = ask(messages)
        r["turn"] = i + 1
        rows.append(r)
        print(f"[{tag}:{label}] turn {i + 1}: prompt {r['prompt_tokens']} cached {r['cached_tokens']} ttft {r['ttft_s']}s "
              f"{len(r['token_ids'])} ids {r['text'][:60]!r}", flush=True)
        messages.append({"role": "assistant", "content": reply if reply is not None else r["text"]})
    # the last turn again: a repeat reads the whole prompt from the cache and must give the same reply
    messages.pop()
    again = ask(messages)
    again["turn"] = "repeat"
    rows.append(again)
    print(f"[{tag}:{label}] repeat: cached {again['cached_tokens']} ttft {again['ttft_s']}s", flush=True)
    return rows


res = {"tag": tag, "solo": {"a": run(11, "a"), "b": run(23, "b")}}
if pair:
    got = {}
    threads = [threading.Thread(target=lambda s=s, k=k: got.__setitem__(k, run(s, k + "-pair"))) for s, k in ((101, "a"), (123, "b"))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    res["pair"] = got
    # the same two conversations alone, after the pair, for the comparison
    res["pair_solo"] = {"a": run(101, "a-alone"), "b": run(123, "b-alone")}
json.dump(res, open(out, "w"), indent=1)
