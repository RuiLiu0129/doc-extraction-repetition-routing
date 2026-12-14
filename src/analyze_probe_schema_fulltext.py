"""Analyze schema/full-text probe (Dec 14, 2026) + CUAD seeds variance.

Probe: control = main schema/full-text CUAD outputs; arms = new probe files.
Seeds: seed1 = main outputs, seed2/3 = new files; exact F1 via stored
correct flags + gold denominator from load_cuad; strata from stored stratum.
"""
import json
import math
import os
import statistics
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from step1_multipage_smoke import load_cuad, norm  # noqa: E402

MODELS = {
    "qwen": "openrouter_qwen_qwen3-235b-a22b-2507",
    "mini": "openrouter_openai_gpt-5-mini",
    "flash": "openrouter_google_gemini-3-flash-preview",
    "haiku": "openrouter_anthropic_claude-haiku-4.5",
}
OLD_FLASH = "openrouter_google_gemini-2.5-flash"


def rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")] if os.path.exists(path) else []


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def target_map(path, arm=None):
    """{(source_doc, field): (correct, pred)} first row per doc+field; correct if any."""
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


def probe():
    man = json.load(open("results/probe_schema_fulltext_manifest.json", encoding="utf-8"))
    res = {}
    for short, prefix in MODELS.items():
        ctrl = target_map(f"results/{prefix}_test102_fulltext_schema.jsonl")
        entry = {}
        per_doc = {}
        for arm in ("control", "identical", "conflicting"):
            if arm == "control":
                mp = ctrl
            else:
                mp = target_map(f"results/{prefix}_probe_{arm}_schema_fulltext.jsonl", arm)
            ok = picks = missed = 0
            per_doc[arm] = []
            for m in man:
                got = mp.get((m["source_doc"], m["field"]))
                if got is None:
                    missed += 1
                    per_doc[arm].append(False)
                    continue
                correct, pred = got
                per_doc[arm].append(correct)
                ok += correct
                if arm == "conflicting" and not correct and norm(pred) == norm(m["injected_value"]):
                    picks += 1
            entry[arm] = {"correct": ok, "picks": picks, "missed": missed}
        for arm in ("identical", "conflicting"):
            b = sum(1 for a, c in zip(per_doc["control"], per_doc[arm]) if a and not c)
            c = sum(1 for a, c in zip(per_doc["control"], per_doc[arm]) if c and not a)
            entry[arm]["mcnemar_b_c"] = [b, c]
            entry[arm]["mcnemar_p"] = mcnemar(b, c)
        res[short] = entry
        print(short, entry)
    # old probe for comparison (control = old test102 key-names/12k)
    old = {}
    for short, prefix in MODELS.items():
        p = OLD_FLASH if short == "flash" else prefix
        ctrl = target_map(f"results/{p}_test102.jsonl")
        man0 = json.load(open("results/probe_injected_conflict_manifest.json", encoding="utf-8"))
        e = {}
        for arm in ("control", "identical", "conflicting"):
            mp = ctrl if arm == "control" else target_map(f"results/{p}_probe_{arm}.jsonl", arm)
            ok = picks = 0
            for m in man0:
                got = mp.get((m["source_doc"], m["field"]))
                if got:
                    ok += got[0]
                    if arm == "conflicting" and not got[0] and norm(got[1]) == norm(m["injected_value"]):
                        picks += 1
            e[arm] = {"correct": ok, "picks": picks}
        old[short] = e
        print("OLD", short, e)
    return {"new": res, "old": old}


def f1_of(path, ngold):
    rs = rows(path)
    tp = sum(1 for r in rs if r["correct"])
    npred = len(rs)
    p = tp / npred if npred else 0
    rc = tp / ngold if ngold else 0
    return (2 * p * rc / (p + rc) if p + rc else 0), tp, npred


def seeds():
    from score_two_tier import load_gold, score_file
    gold_by_doc, stratum_counts, ngold = load_gold("cuad")
    res = {}
    for short, prefix in MODELS.items():
        files = [f"results/{prefix}_test102_fulltext_schema.jsonl",
                 f"results/{prefix}_test102_fulltext_schema_seed2.jsonl",
                 f"results/{prefix}_test102_fulltext_schema_seed3.jsonl"]
        f1s, sem_f1s = [], []
        strata = defaultdict(list)
        for f in files:
            if not os.path.exists(f):
                f1s.append(None)
                sem_f1s.append(None)
                continue
            r = score_file(f, "cuad", "fulltext", gold_by_doc,
                           stratum_counts, ngold)
            f1s.append(r["exact"]["f1"])
            sem_f1s.append(r["semantic"]["f1"])
            for s in ("single", "repeated-identical", "repeated-conflicting"):
                strata[s].append(r["per_stratum"][s]["exact_f1"])
        vals = [x for x in f1s if x is not None]
        res[short] = {"exact_f1s": f1s, "semantic_f1s": sem_f1s,
                      "mean": statistics.mean(vals) if vals else None,
                      "sd": statistics.stdev(vals) if len(vals) > 1 else None,
                      "range": [min(vals), max(vals)] if vals else None,
                      "strata_exact_f1": dict(strata),
                      "gold_stratum_counts": stratum_counts, "ngold": ngold}
        print(short, res[short])
    return res


if __name__ == "__main__":
    out = {"probe": probe(), "seeds": seeds()}
    json.dump(out, open("results/probe_seeds_cheap4_2026-12-14.json", "w"),
              indent=1, ensure_ascii=False)
    print("wrote results/probe_seeds_cheap4_2026-12-14.json")
