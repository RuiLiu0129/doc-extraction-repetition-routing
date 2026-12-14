"""Analyze expensive-3 schema/full-text probe (Dec 14, 2026)."""
import json, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from step1_multipage_smoke import norm

MODELS = {
    "sonnet": "openrouter_anthropic_claude-sonnet-4.5",
    "gpt5": "openrouter_openai_gpt-5",
    "gemini": "openrouter_google_gemini-3.1-pro-preview",
}

def rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []

def mcnemar(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)

def target_map(path, arm=None):
    out = {}
    for r in rows(path):
        doc = r["doc"]
        if arm:
            doc = doc.replace(f"cuad-probe-{arm}-", "").replace(f"probe-{arm}-", "")
        key = (doc, r["key"])
        prev = out.get(key)
        if prev is None or (r["correct"] and not prev[0]):
            out[key] = (bool(r["correct"]), r["pred"])
    return out

man = json.load(open("results/probe_schema_fulltext_manifest.json", encoding="utf-8"))
res = {}
for short, prefix in MODELS.items():
    ctrl = target_map(f"results/{prefix}_test102_fulltext_schema.jsonl")
    entry, per_doc = {}, {}
    for arm in ("control", "identical", "conflicting"):
        mp = ctrl if arm == "control" else target_map(
            f"results/{prefix}_probe_{arm}_schema_fulltext.jsonl", arm)
        ok = picks = missed = 0
        per_doc[arm] = []
        for m in man:
            got = mp.get((m["source_doc"], m["field"]))
            if got is None:
                missed += 1; per_doc[arm].append(False); continue
            correct, pred = got
            per_doc[arm].append(correct); ok += correct
            if arm == "conflicting" and not correct and norm(pred) == norm(m["injected_value"]):
                picks += 1
        entry[arm] = {"correct": ok, "picks": picks, "missed": missed}
    for arm in ("identical", "conflicting"):
        b = sum(1 for a, c in zip(per_doc["control"], per_doc[arm]) if a and not c)
        c = sum(1 for a, c in zip(per_doc["control"], per_doc[arm]) if c and not a)
        entry[arm]["mcnemar_b_c"] = [b, c]
        entry[arm]["mcnemar_p"] = mcnemar(b, c)
    res[short] = entry
    print(short, json.dumps(entry))
json.dump(res, open("results/probe_expensive_schema_2026-12-14.json", "w"), indent=1)
print("wrote results/probe_expensive_schema_2026-12-14.json")
