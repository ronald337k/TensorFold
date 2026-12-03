#!/usr/bin/env python3
"""Compare spark_v05_test.sh results: identity across switches and versions, MTP vs no-draft, pair == alone, speed.

usage: compare_v05.py RESULTS_DIR
"""
import json, os, re, sys

d = sys.argv[1]
ok = True


def load(tag):
    p = os.path.join(d, tag + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def ids(r):
    return [x["token_ids"] for x in r["identity"]]


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def same(a, b, label, required=True):
    global ok
    A, B = load(a), load(b)
    if not A or not B:
        print(f"{label}: MISSING {a if not A else b}")
        ok = ok and not required
        return
    per = [x == y for x, y in zip(ids(A), ids(B))]
    where = [first_diff(x, y) for x, y in zip(ids(A), ids(B))]
    good = all(per) and len(per) == 3 and all(len(x) > 0 for x in ids(A))
    print(f"{label}: {'PASS' if good else ('FAIL' if required else 'DIFF (informational)')} per prompt {['Y' if p else 'N' for p in per]} first diff {where}")
    if required and not good:
        ok = False


# T=1 must stay stock: v0.5 == v0.4, and greedy MTP == no-draft
same("T1-mtp", "T1-v04-mtp", "T=1 MTP: v0.5 == v0.4 (bit-identical stock path)")
same("T1-mtp", "T1-nodraft", "T=1: MTP == no-draft (greedy)")
# T=2: each switch against the switches off (v0.4's path), and that against the v0.4 binary
same("T2-base", "T2-v04-mtp", "T=2 MTP switches off: v0.5 == v0.4")
same("T2-graphs", "T2-base", "T=2 MTP: graphs on == off")
same("T2-late", "T2-base", "T=2 MTP: keep-late on == off")
same("T2-both", "T2-base", "T=2 MTP: graphs + keep-late == off")
same("T2-nodraft", "T2-base", "T=2: MTP == no-draft (greedy; informational, v0.4 did not gate it)", required=False)
B = load("T2-both")
if B and B.get("pair"):
    for k in (0, 1):
        g = B["pair"][k]["token_ids"] == B["identity"][k]["token_ids"]
        print(f"T=2 MTP concurrent prompt {k}: pair == alone {'PASS' if g else 'FAIL'}")
        ok = ok and g
else:
    print("T=2 concurrency: MISSING")
    ok = False

print("\nspeed (tok/s per request, MTP acceptance accepted/drafted, speed prompts at 512 tokens):")
rows = {}
for tag in ("T1-v04-mtp", "T1-mtp", "T1-nodraft", "T2-v04-mtp", "T2-base", "T2-graphs", "T2-late", "T2-both", "T2-nodraft"):
    r = load(tag)
    if not r:
        continue
    sp = r["speed"]
    toks = [x["tok_s"] for x in sp if x["tok_s"]]
    acc = sum(x["accepted"] or 0 for x in sp)
    dr = sum(x["drafted"] or 0 for x in sp)
    mean = sum(toks) / len(toks) if toks else 0
    rows[tag] = mean
    print(f"  {tag:12s} {mean:6.1f} tok/s   acceptance {acc}/{dr} = {100 * acc / dr:.0f}%" if dr else f"  {tag:12s} {mean:6.1f} tok/s")
if rows.get("T2-v04-mtp") and rows.get("T2-both"):
    print(f"  T=2 MTP speedup v0.5 (graphs + keep-late) over v0.4: {rows['T2-both'] / rows['T2-v04-mtp']:.2f}x")

for f in sorted(os.listdir(d)):
    if f.startswith("serve-") and f.endswith(".log"):
        t = open(os.path.join(d, f), errors="replace").read()
        off = re.findall(r"graphs off: capture failed \(([^)]*)\)", t)
        if off:
            print(f"WARNING {f}: a graph cache fell back to eager: {sorted(set(off))}")
            if f.startswith("serve-T2-graphs") or f.startswith("serve-T2-both"):
                ok = False
print("RESULT", "PASS" if ok else "FAIL")
