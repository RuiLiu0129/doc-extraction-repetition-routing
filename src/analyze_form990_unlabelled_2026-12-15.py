#!/usr/bin/env python3
"""Score Form 990 unlabelled ablation vs Dec 13 labelled leg (offline)."""
import json, os, re, sys
from collections import Counter, defaultdict
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src")); os.chdir(BASE)
from step1_multipage_smoke import norm

MODELS = {
    "qwen": "results/openrouter_qwen_qwen3-235b-a22b-2507_form990_fulltext_schema.jsonl",
    "mini": "results/openrouter_openai_gpt-5-mini_form990_fulltext_schema.jsonl",
    "flash": "results/openrouter_google_gemini-3-flash-preview_form990_fulltext_schema.jsonl",
    "haiku": "results/openrouter_anthropic_claude-haiku-4.5_form990_fulltext_schema.jsonl",
}
# gold field -> competing (prior/beginning) line label in original text
COMPETING = {
    "contributions_and_grants_current_year": "8 Contributions and grants (Part VIII, line 1h) prior year",
    "program_service_revenue_current_year": "9 Program service revenue (Part VIII, line 2g) prior year",
    "total_revenue_current_year": "12 Total revenue (add lines 8 through 11) prior year",
    "total_expenses_current_year": "18 Total expenses (add lines 13-17) prior year",
    "total_assets_end_of_year": "20 Total assets (Part X, line 16) beginning of year",
    "total_liabilities_end_of_year": "21 Total liabilities (Part X, line 26) beginning of year",
    "net_assets_end_of_year": "22 Net assets or fund balances (Part X, line 32) beginning of year",
}
N = 170  # reduced from 200 Dec 15: projected ~$4.86 > $4.50 cap
docs = [json.loads(l) for l in open("data/form990/docs.jsonl")][:N]
DOCSET = {d["doc_id"] for d in docs}
gold = {d["doc_id"]: dict(d["gold"]) for d in docs}
stats = {d["doc_id"]: d["field_stats"] for d in docs}
# stratum per (doc,key) from labelled results (identical across models)
stratum = {}
for line in open(MODELS["qwen"]):
    r = json.loads(line)
    if r["doc"] in DOCSET:
        stratum[(r["doc"], r["key"])] = r["stratum"]
# competing values parsed from original labelled text
competing = {}
for d in docs:
    lines = {}
    for line in d["text"].split("\n"):
        if ": " in line:
            k, v = line.split(": ", 1)
            lines.setdefault(k, v)
    for field, label in COMPETING.items():
        if label in lines:
            competing[(d["doc_id"], field)] = lines[label]

def score(path):
    rows = [r for r in (json.loads(l) for l in open(path) if l.strip())
            if r["doc"] in DOCSET]
    by = defaultdict(lambda: [0, 0])  # stratum -> [tp, attempted]
    prior_picks = prior_eligible = 0
    errors = []
    seen = set()
    for r in rows:
        s = stratum.get((r["doc"], r["key"]), r.get("stratum"))
        by[s][1] += 1; by["all"][1] += 1
        if r["correct"]:
            by[s][0] += 1; by["all"][0] += 1
        seen.add((r["doc"], r["key"]))
        cv = competing.get((r["doc"], r["key"]))
        gv = gold[r["doc"]].get(r["key"])
        if cv is not None and gv is not None and norm(cv) != norm(gv):
            prior_eligible += 1
            if norm(r["pred"]) == norm(cv):
                prior_picks += 1
        if not r["correct"]:
            errors.append({"doc": r["doc"], "key": r["key"], "pred": r["pred"],
                           "gold": gv, "competing": cv, "stratum": s})
    gold_n = Counter(stratum.values()); gold_n["all"] = sum(gold_n.values())
    out = {}
    for s in ["all", "repeated-conflicting", "single", "repeated-identical"]:
        tp, att = by[s]; g = gold_n[s]
        p = tp / att if att else 0; r_ = tp / g if g else 0
        out[s] = {"tp": tp, "attempted": att, "gold": g,
                  "f1": round(2 * p * r_ / (p + r_), 4) if p + r_ else 0.0}
    out["prior_year_picks"] = prior_picks
    out["prior_year_eligible_attempted"] = prior_eligible
    out["prior_year_pick_rate"] = round(prior_picks / prior_eligible, 4) if prior_eligible else None
    out["docs_seen"] = len({r["doc"] for r in rows})
    out["errors"] = errors
    return out

result = {}
for m, labelled in MODELS.items():
    unlabelled = f"results/form990_unlabelled_{m}_2026-12-15.jsonl"
    result[m] = {"labelled": score(labelled), "unlabelled": score(unlabelled)}
    for cond in ("labelled", "unlabelled"):
        s = result[m][cond]
        print(f"{m:6s} {cond:10s} all F1={s['all']['f1']:.4f} ({s['all']['tp']}/{s['all']['gold']}) "
              f"conflicting F1={s['repeated-conflicting']['f1']:.4f} ({s['repeated-conflicting']['tp']}/{s['repeated-conflicting']['gold']}) "
              f"single F1={s['single']['f1']:.4f} identical F1={s['repeated-identical']['f1']:.4f} "
              f"prior_picks={s['prior_year_picks']}/{s['prior_year_eligible_attempted']} docs={s['docs_seen']}")
with open("results/form990_unlabelled_analyses_2026-12-15.json", "w") as fh:
    json.dump(result, fh, indent=1)
print("wrote results/form990_unlabelled_analyses_2026-12-15.json")
