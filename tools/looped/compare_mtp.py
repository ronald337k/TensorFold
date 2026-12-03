"""Identity, speed and draft acceptance across the runs spark_mtp_test.sh made.

usage: compare_mtp.py RESULTS_DIR
"""
import json, os, re, sys

d = sys.argv[1]


def load(tag):
    p = os.path.join(d, tag + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def accept(tag):
    """Sum of accepted/offered drafts and the server's own tok/s over the speed runs, from its log."""
    p = os.path.join(d, "serve-" + tag + ".log")
    if not os.path.exists(p):
        return None
    acc = off = 0
    rates = []
    for line in open(p, errors="replace"):
        m = re.search(r"accepted=(\d+)/(\d+)", line)
        if m:
            acc += int(m.group(1))
            off += int(m.group(2))
        m = re.search(r"tokens=256 .*tok/s=([\d.]+)", line)
        if m:
            rates.append(float(m.group(1)))
    return acc, off, rates


# (candidate, reference): token ids must match exactly on every prompt
pairs = [
    ("v02-nodraft", "stock-nodraft"),
    ("v02-mtp", "stock-mtp"),
    ("v02-T1-nodraft", "stock-nodraft"),
    ("v02-T1-mtp", "stock-mtp"),
    ("stock-mtp", "stock-nodraft"),
    ("v02-T2-mtp", "v02-T2-nodraft"),
    ("v02-T3-mtp", "v02-T3-nodraft"),
]
ok_all = True
print("== identity (token ids, greedy) ==")
for a, b in pairs:
    A, B = load(a), load(b)
    if not A or not B:
        print(f"{a} vs {b}: missing")
        continue
    rows = []
    same_all = True
    for pa, pb in zip(A["prompts"], B["prompts"]):
        x, y = pa["token_ids"], pb["token_ids"]
        k = 0
        for u, v in zip(x, y):
            if u != v:
                break
            k += 1
        same = x == y and len(x) > 0
        same_all &= same
        rows.append("=" if same else f"{k}/{min(len(x), len(y))}")
    # stock+MTP vs stock without drafts is informative only: the bar is each config against its own reference
    if (a, b) != ("stock-mtp", "stock-nodraft"):
        ok_all &= same_all
    print(f"{a:16s} vs {b:16s}: {'IDENTICAL' if same_all else 'DIFFERS'}  [{' '.join(rows)}]")

print("\n== speed (client decode tok/s, 3 runs x 256 tokens) and drafts accepted/offered ==")
for tag in ["stock-nodraft", "stock-mtp", "v02-nodraft", "v02-mtp", "v02-T1-mtp", "v02-T2-nodraft", "v02-T2-mtp", "v02-T3-nodraft", "v02-T3-mtp"]:
    R = load(tag)
    if not R:
        continue
    sp = [s["decode_tok_s"] for s in R["speed"]]
    a = accept(tag)
    acc = f"{a[0]}/{a[1]} = {a[0] / a[1]:.1%}" if a and a[1] else "n/a"
    print(f"{tag:16s} {sp}  server {a[2] if a else []}  accepted {acc}")

print("\n== T=2+MTP sample texts ==")
R = load("v02-T2-mtp")
if R:
    for p in R["prompts"]:
        print("-", repr(p["text"][:300]))
print("\nRESULT:", "PASS" if ok_all else "FAIL")
