"""Compare spark_cache_test.sh results: warm (prompt cache on) against cold (off) token ids, cache hits, TTFT.

usage: compare_cache.py RESULTS_DIR
"""
import json, os, sys

d = sys.argv[1]
ok = True


def load(tag):
    p = os.path.join(d, tag + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def ids(rows):
    return [r["token_ids"] for r in rows]


for cfg in ("T1-nodraft", "T1-mtp", "T2-nodraft", "T2-mtp"):
    cold, warm = load(cfg + "-cold"), load(cfg + "-warm")
    if not cold or not warm:
        print(f"{cfg}: MISSING ({'cold' if not cold else 'warm'})")
        ok = False
        continue
    for conv in ("a", "b"):
        c, w = cold["solo"][conv], warm["solo"][conv]
        same = [x == y for x, y in zip(ids(c), ids(w))]
        hits = [r["cached_tokens"] for r in w]
        empty = any(len(r["token_ids"]) == 0 for r in c + w)
        line = f"{cfg} conv {conv}: warm==cold per turn {['Y' if s else 'N' for s in same]}; cached {hits}; "
        line += "TTFT cold/warm " + ", ".join(f"{a['ttft_s']:.2f}/{b['ttft_s']:.2f}" for a, b in zip(c, w))
        print(line)
        if empty:
            print(f"  {cfg} conv {conv}: no token ids returned: identity unchecked")
            ok = False
        if not all(same):
            ok = False
        # turns 2.. and the repeat must hit the cache on the warm server
        if not all(h and h > 0 for h in hits[1:]):
            print(f"  {cfg} conv {conv}: a later turn did not hit the cache")
            ok = False
    if "pair" in warm:
        for conv in ("a", "b"):
            p, s = warm["pair"][conv], warm["pair_solo"][conv]
            same = ids(p) == ids(s)
            print(f"{cfg} concurrent conv {conv}: pair==alone {'Y' if same else 'N'}")
            ok = ok and same
print("RESULT", "PASS" if ok else "FAIL")
