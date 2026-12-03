"""Short 3-turn growing chat against a live TensorFold server: TTFT and cache hits.

usage: client_warm_ttft.py [PORT]
"""
import json, sys, time, urllib.request

port = int(sys.argv[1]) if len(sys.argv) > 1 else 18080
base = f"http://127.0.0.1:{port}"
mid = json.load(urllib.request.urlopen(base + "/v1/models", timeout=10))["data"][0]["id"]
# Long enough that a cache miss is clearly slower, short enough for a live check.
blob = "\n".join(
    f"def handler_{i}(request):\n    data = request.json() or {{}}\n    return {{'ok': True, 'route': {i}}}\n"
    for i in range(80)
)

turns = [
    [{"role": "user", "content": "Here is a Python module. In one short sentence, what does it do?\n\n" + blob}],
]
# grow: fixed prior assistant text so the prompt is deterministic
turns.append(
    turns[0]
    + [
        {"role": "assistant", "content": "It defines 80 route handlers that parse JSON and return ok."},
        {"role": "user", "content": "Name the function for route 42, and nothing else."},
    ]
)
turns.append(
    turns[1]
    + [
        {"role": "assistant", "content": "handler_42"},
        {"role": "user", "content": "Now name the function for route 7, and nothing else."},
    ]
)

for i, messages in enumerate(turns, 1):
    body = json.dumps(
        {
            "model": mid,
            "messages": messages,
            "max_tokens": 64,
            "temperature": 0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode()
    req = urllib.request.Request(
        base + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    secs = time.time() - t0
    u = d.get("usage") or {}
    details = u.get("prompt_tokens_details") or {}
    tf = d.get("tensorfold") or {}
    ttft = round(tf.get("time_to_first_token") or secs, 3)
    msg = (d["choices"][0]["message"].get("content") or "").replace("\n", " ")[:80]
    print(
        f"turn {i}: prompt={u.get('prompt_tokens')} cached={details.get('cached_tokens')} "
        f"completion={u.get('completion_tokens')} finish={d['choices'][0].get('finish_reason')} "
        f"ttft={ttft}s elapsed={round(secs,3)}s text={msg!r}"
    )
