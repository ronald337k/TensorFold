#!/usr/bin/env python3
"""Compare spark_v06_test.sh results: zero-penalty identity with v0.5, penalized MTP == no-draft, concurrency,
grammar, the switch, the prompt cache, a repetition sanity check, and speed.

usage: compare_v06.py RESULTS_DIR
"""
import json, os, re, sys
from collections import Counter

d = sys.argv[1]
ok = True


def load(tag):
    p = os.path.join(d, tag + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def check(label, good, required=True, detail=""):
    global ok
    word = "PASS" if good else ("FAIL" if required else "DIFF (informational)")
    print(f"{label}: {word}{' ' + detail if detail else ''}")
    if required and not good:
        ok = False
    return good


def same(a, b, field, label, required=True):
    A, B = load(a), load(b)
    if not A or not B or not A.get(field) or not B.get(field):
        return check(label, False, required, f"MISSING {a}/{b} {field}")
    x = [r["token_ids"] for r in A[field]]
    y = [r["token_ids"] for r in B[field]]
    per = [p == q for p, q in zip(x, y)]
    good = len(x) == len(y) and all(per) and all(len(t) > 0 for t in x)
    return check(label, good, required, f"per request {['Y' if p else 'N' for p in per]} first diff {[first_diff(p, q) for p, q in zip(x, y)]}")


# zero penalties: v0.6 == v0.5 (the same path: nothing staged, nothing launched)
same("T1-mtp", "T1-v05-mtp", "identity", "T=1 MTP, zero penalties: v0.6 == v0.5")
same("T1-nodraft", "T1-mtp", "identity", "T=1, zero penalties: no-draft == MTP")
same("T2-mtp", "T2-v05-mtp", "identity", "T=2 MTP, zero penalties: v0.6 == v0.5")
t2_plain = same("T2-nodraft", "T2-mtp", "identity", "T=2, zero penalties: no-draft == MTP (informational, as in v0.5)", required=False)
same("T2-off", "T2-v05-mtp", "identity", "T=2 MTP, TF_FLASHNEXT_PENALTIES=0: v0.6 == v0.5")

# penalties on: drafted rows equal the undrafted ones (greedy and seeded sampling)
same("T1-nodraft", "T1-mtp", "penalized", "T=1 penalized greedy: MTP == no-draft")
same("T2-nodraft", "T2-mtp", "penalized", "T=2 penalized greedy: MTP == no-draft" + ("" if t2_plain else " (informational: the zero-penalty pair differs too)"), required=t2_plain)
same("T1-nodraft", "T1-mtp", "sampled", "T=1 penalized seeded sampling: MTP == no-draft")
same("T2-nodraft", "T2-mtp", "sampled", "T=2 penalized seeded sampling: MTP == no-draft", required=t2_plain)
for tag in ("T1-mtp", "T2-mtp"):
    R = load(tag)
    if not R:
        check(f"{tag} penalized output", False, True, "MISSING")
        continue
    check(f"{tag}: capabilities.penalties is true", R["capabilities"].get("penalties") is True)
    diff = [p["token_ids"] != z["token_ids"] for p, z in zip(R["penalized"], R["identity"])]
    check(f"{tag}: penalties change greedy output on at least 2 of 3 prompts", sum(diff) >= 2, True, f"changed {diff}")
    g = R.get("grammar") or {}
    check(f"{tag}: json_object + penalties returns parseable JSON", g.get("status") == 200 and g.get("json_ok") is True, True, f"HTTP {g.get('status')} finish {g.get('finish')}")
    a, b = R.get("repeat") or {}, R.get("repeat_pen") or {}
    ca = Counter(a.get("token_ids") or []).most_common(1)
    cb = Counter(b.get("token_ids") or []).most_common(1)
    na, nb = (ca[0][1] if ca else 0), (cb[0][1] if cb else 0)
    check(f"{tag}: frequency 1.0 cuts the most repeated token ('hello' x300)", nb < na, True, f"top token count {na} -> {nb}")
    errs = [r for r in R["penalized"] + R["sampled"] + R["speed_pen"] if r.get("status") != 200]
    check(f"{tag}: every penalized request HTTP 200", not errs, True, f"{len(errs)} failed")

# concurrency: a penalized and an unpenalized stream in one shared verify group, each == alone
for tag in ("T1-mtp", "T2-mtp"):
    R = load(tag)
    if not R or not R.get("pair"):
        check(f"{tag} concurrency", False, True, "MISSING")
        continue
    runs = R["pair"]["runs"]
    check(f"{tag}: concurrent penalized stream == alone", runs[0]["token_ids"] == R["penalized"][0]["token_ids"])
    check(f"{tag}: concurrent unpenalized stream == alone", runs[1]["token_ids"] == R["identity"][1]["token_ids"])

# the switch: off refuses a nonzero penalty and advertises none
R = load("T2-off")
if R:
    check("T2-off: capabilities.penalties is false", R["capabilities"].get("penalties") is False)
    check("T2-off: presence_penalty 1.5 refused with HTTP 400", (R.get("refused") or {}).get("status") == 400)
else:
    check("T2-off", False, True, "MISSING")

# the prompt cache at T=2 (the live setup): requests complete; warm == cold is informational (T=2 chunk variance)
R = load("T2-cache")
if R and R.get("cache"):
    c = R["cache"]
    allr = c["repeat"] + c["turns"]
    check("T2-cache: penalized requests with the prompt cache all HTTP 200", all(r.get("status") == 200 for r in allr))
    hit = (c["repeat"][1].get("cached_tokens") or 0) > 0
    check("T2-cache: the repeated request starts from a kept state", hit, False, f"cached_tokens {c['repeat'][1].get('cached_tokens')}")
    check("T2-cache: warm repeat == cold", c["repeat"][0]["token_ids"] == c["repeat"][1]["token_ids"], False)
    m = load("T2-mtp")
    if m:
        check("T2-cache: cold penalized == T2-mtp penalized (cache off)", c["repeat"][0]["token_ids"] == m["penalized"][0]["token_ids"], False)
else:
    check("T2-cache", False, True, "MISSING")

print("\nspeed (mean tok/s of the 512-token prompts; MTP acceptance accepted/drafted):")
rows = {}
for tag in ("T1-v05-mtp", "T1-mtp", "T1-nodraft", "T2-v05-mtp", "T2-mtp", "T2-nodraft", "T2-off", "T2-cache"):
    R = load(tag)
    if not R:
        continue
    for field, label in (("speed", "zero"), ("speed_pen", "presence 1.5")):
        sp = [x for x in R.get(field) or [] if x.get("status") == 200]
        if not sp:
            continue
        toks = [x["tok_s"] for x in sp if x.get("tok_s")]
        acc = sum(x.get("accepted") or 0 for x in sp)
        dr = sum(x.get("drafted") or 0 for x in sp)
        mean = sum(toks) / len(toks) if toks else 0
        rows[(tag, label)] = mean
        a = f"   acceptance {acc}/{dr} = {100 * acc / dr:.0f}%" if dr else ""
        print(f"  {tag:11s} {label:13s} {mean:6.1f} tok/s{a}")
for t, o in (("T1-mtp", "T1-v05-mtp"), ("T2-mtp", "T2-v05-mtp")):
    if rows.get((t, "zero")) and rows.get((o, "zero")):
        print(f"  {t} zero penalties vs v0.5: {rows[(t, 'zero')] / rows[(o, 'zero')]:.3f}x")
    if rows.get((t, "presence 1.5")) and rows.get((t, "zero")):
        print(f"  {t} presence 1.5 vs zero: {rows[(t, 'presence 1.5')] / rows[(t, 'zero')]:.3f}x")

for f in sorted(os.listdir(d)):
    if f.startswith("serve-") and f.endswith(".log"):
        t = open(os.path.join(d, f), errors="replace").read()
        off = re.findall(r"graphs off: capture failed \(([^)]*)\)", t)
        if off:
            print(f"WARNING {f}: a graph cache fell back to eager: {sorted(set(off))}")
            if f.startswith("serve-T2-mtp") or f.startswith("serve-T2-cache"):
                ok = False  # v0.5 captured every graph at T=2; a penalized round must not break that
        for line in re.findall(r".*(?:PenaltiesUnsupported|PositionMismatch|panic).*", t)[:3]:
            print(f"WARNING {f}: {line.strip()[:200]}")
            ok = False
print("RESULT", "PASS" if ok else "FAIL")
