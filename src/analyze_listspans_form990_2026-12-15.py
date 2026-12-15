#!/usr/bin/env python3
"""Score Dec 15 evening legs (offline): list-of-spans CUAD, Form 990
unlabelled-200 (finished), Form 990 swapped-column-170.

List scoring: per field, one-to-one matching between predicted span list
and DISTINCT annotated spans (norm equality; norm2 secondary). Micro
P=TP/pred_spans, R=TP/gold_distinct_spans, F1. Subsets identical to
analyze_legA_setvalued_2026-12-15.py. Single-value comparison numbers
read from results/legA_setvalued_2026-12-15.json.
Form 990 scoring replicates analyze_form990_unlabelled_2026-12-15.py
(stratum from labelled qwen rows, prior-pick vs competing line value).
"""
import glob, importlib.util, json, os, random, re, sys, unicodedata
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE); sys.path.insert(0, os.path.join(BASE, "src"))
spec = importlib.util.spec_from_file_location("ab", "src/run_legAB_2026-12-15.py")
ab = importlib.util.module_from_spec(spec); spec.loader.exec_module(ab)
from step1_multipage_smoke import norm, stratum, count_occurrences

def norm2(s):
    t = unicodedata.normalize("NFKC", str(s)).lower()
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = re.sub(r"^\s*(section|article|clause|§)?\s*\d+(\.\d+)*[.):\-]?\s+", "", t)
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()

# ---------- CUAD list-of-spans ----------
docs = ab.load_all(); gold = {}; strat = {}; allans = {}
for d in docs:
    for lab, val in d["gold"]:
        k = (d["doc_id"], lab); gold[k] = val
        allans[k] = d["all_answers"].get(lab, [val])
        strat[k] = stratum(count_occurrences(val, d["text"]),
                           len({norm(v) for v in allans[k]}), len(allans[k]))
allk = list(gold)
subsets = {
    "all": allk,
    "single": [k for k in allk if strat[k] == "single"],
    "identical": [k for k in allk if strat[k] == "repeated-identical"],
    "multi_as_annotated": [k for k in allk if strat[k] == "repeated-conflicting"],
    "multi_clean367": [k for k in allk if strat[k] == "repeated-conflicting"
                       and k[1] not in ("Parties", "Effective Date")],
    "multi_excl_parties": [k for k in allk if strat[k] == "repeated-conflicting"
                           and k[1] != "Parties"],
}
clean_labels = sorted({k[1] for k in subsets["multi_clean367"]})
subsets["single_same_clean_labels"] = [k for k in allk if strat[k] == "single"
                                       and k[1] in clean_labels]
assert len(subsets["multi_clean367"]) == 367 and len(subsets["single_same_clean_labels"]) == 507

def load_list(model):
    rows = {}; files = sorted(glob.glob(f"results/listspans_{model}*_2026-12-15.jsonl"))
    for fn in files:
        for line in open(fn):
            if line.strip():
                r = json.loads(line)
                if r.get("key"):
                    rows.setdefault((r["doc"], r["key"]), r)
    docs_seen = set()
    for fn in files:
        for line in open(fn):
            if line.strip():
                docs_seen.add(json.loads(line)["doc"])
    return rows, files, docs_seen

def field_counts(pred, k, fn=norm):
    gold_distinct = {fn(v) for v in allans[k]}
    r = pred.get(k)
    plist = [str(v) for v in (r.get("pred_list") or [])] if r else []
    plist = [p for p in plist if p.strip()]
    remaining = Counter(gold_distinct); tp = 0
    for p in plist:
        if remaining[fn(p)] > 0:
            tp += 1; remaining[fn(p)] -= 1
    return tp, len(plist), len(gold_distinct)

def score_list(pred, keys, fn=norm):
    tp = att = g = fields_attempted = any_match = 0
    for k in keys:
        t, a, gg = field_counts(pred, k, fn)
        tp += t; att += a; g += gg
        fields_attempted += a > 0; any_match += t > 0
    p = tp / att if att else 0; r = tp / g if g else 0
    return {"n_fields": len(keys), "fields_attempted": fields_attempted,
            "pred_spans": att, "gold_distinct_spans": g, "tp": tp,
            "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "any_match_fields": any_match,
            "any_match_rate": round(any_match / len(keys), 4)}

def boot_gap(pred, keys_a, keys_b, reps=10000):
    """Doc-bootstrap CI for F1(keys_a) - F1(keys_b), paired."""
    per = {}
    for name, keys in (("a", keys_a), ("b", keys_b)):
        bydoc = defaultdict(lambda: [0, 0, 0])
        for k in keys:
            t, a, g = field_counts(pred, k)
            c = bydoc[k[0]]; c[0] += t; c[1] += a; c[2] += g
        per[name] = bydoc
    union = sorted(set(per["a"]) | set(per["b"]))
    rng = random.Random(20261215); vals = []
    for _ in range(reps):
        s = [union[rng.randrange(len(union))] for _ in union]
        def f1(name):
            tp = sum(per[name][d][0] for d in s if d in per[name])
            att = sum(per[name][d][1] for d in s if d in per[name])
            g = sum(per[name][d][2] for d in s if d in per[name])
            return 2 * tp / (att + g) if att + g else 0.0
        vals.append(f1("a") - f1("b"))
    vals.sort()
    return [round(vals[250], 4), round(vals[9750], 4)]

ref = json.load(open("results/legA_setvalued_2026-12-15.json"))
list_out = {}
for m in ["qwen", "mini", "flash", "haiku"]:
    pred, files, docs_seen = load_list(m)
    entry = {"docs_seen": len(docs_seen), "files": files,
             "subsets": {name: score_list(pred, keys) for name, keys in subsets.items()},
             "subsets_norm2": {name: score_list(pred, subsets[name], norm2)
                               for name in ("multi_clean367", "single_same_clean_labels")},
             "single_value_ref": {
                 "multi_clean367_set_exact_f1":
                     ref["models"][m]["subsets"]["conflicting_clean_excl_parties_effdate"]["set_exact"]["f1"],
                 "single_same_set_exact_f1":
                     ref["models"][m]["subsets"]["single_same_clean_labels"]["set_exact"]["f1"]}}
    gap = round(entry["subsets"]["single_same_clean_labels"]["f1"]
                - entry["subsets"]["multi_clean367"]["f1"], 4)
    entry["list_gap_single_minus_multi367"] = {
        "gap_f1": gap,
        "ci95": boot_gap(pred, subsets["single_same_clean_labels"], subsets["multi_clean367"])}
    list_out[m] = entry
    c, s = entry["subsets"]["multi_clean367"], entry["subsets"]["single_same_clean_labels"]
    print(f"LIST {m:6s} docs={len(docs_seen)} multi367 F1={c['f1']:.3f} "
          f"(P{c['precision']:.3f} R{c['recall']:.3f} tp{c['tp']}/{c['gold_distinct_spans']} "
          f"pred{c['pred_spans']}) singleSame F1={s['f1']:.3f} gap={gap} "
          f"{entry['list_gap_single_minus_multi367']['ci95']} | single-value multi "
          f"{entry['single_value_ref']['multi_clean367_set_exact_f1']} single "
          f"{entry['single_value_ref']['single_same_set_exact_f1']}")

# ---------- Form 990 ----------
COMPETING = {
    "contributions_and_grants_current_year": "8 Contributions and grants (Part VIII, line 1h) prior year",
    "program_service_revenue_current_year": "9 Program service revenue (Part VIII, line 2g) prior year",
    "total_revenue_current_year": "12 Total revenue (add lines 8 through 11) prior year",
    "total_expenses_current_year": "18 Total expenses (add lines 13-17) prior year",
    "total_assets_end_of_year": "20 Total assets (Part X, line 16) beginning of year",
    "total_liabilities_end_of_year": "21 Total liabilities (Part X, line 26) beginning of year",
    "net_assets_end_of_year": "22 Net assets or fund balances (Part X, line 32) beginning of year",
}
LABELLED = {
    "qwen": "results/openrouter_qwen_qwen3-235b-a22b-2507_form990_fulltext_schema.jsonl",
    "mini": "results/openrouter_openai_gpt-5-mini_form990_fulltext_schema.jsonl",
    "flash": "results/openrouter_google_gemini-3-flash-preview_form990_fulltext_schema.jsonl",
    "haiku": "results/openrouter_anthropic_claude-haiku-4.5_form990_fulltext_schema.jsonl",
}
all_docs = [json.loads(l) for l in open("data/form990/docs.jsonl")]

def form990_score(path, n):
    docs = all_docs[:n]; docset = {d["doc_id"] for d in docs}
    gold_d = {d["doc_id"]: dict(d["gold"]) for d in docs}
    stratum_d = {}
    for line in open(LABELLED["qwen"]):
        r = json.loads(line)
        if r["doc"] in docset:
            stratum_d[(r["doc"], r["key"])] = r["stratum"]
    competing = {}
    for d in docs:
        lines = {}
        for line in d["text"].split("\n"):
            if ": " in line:
                k, v = line.split(": ", 1); lines.setdefault(k, v)
        for field, label in COMPETING.items():
            if label in lines:
                competing[(d["doc_id"], field)] = lines[label]
    rows = [r for r in (json.loads(l) for l in open(path) if l.strip())
            if r["doc"] in docset and r.get("key")]
    by = defaultdict(lambda: [0, 0])
    prior_picks = prior_eligible = 0; errors = []
    for r in rows:
        s = stratum_d.get((r["doc"], r["key"]), r.get("stratum"))
        by[s][1] += 1; by["all"][1] += 1
        if r["correct"]:
            by[s][0] += 1; by["all"][0] += 1
        cv = competing.get((r["doc"], r["key"])); gv = gold_d[r["doc"]].get(r["key"])
        if cv is not None and gv is not None and norm(cv) != norm(gv):
            prior_eligible += 1
            if norm(r["pred"]) == norm(cv):
                prior_picks += 1
        if not r["correct"]:
            errors.append({"doc": r["doc"], "key": r["key"], "pred": r["pred"],
                           "gold": gv, "competing": cv, "stratum": s})
    gold_n = Counter(stratum_d.values()); gold_n["all"] = sum(gold_n.values())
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

form_out = {}
for m in LABELLED:
    form_out[m] = {
        "labelled_170": form990_score(LABELLED[m], 170),
        "unlabelled_170": form990_score(f"results/form990_unlabelled_{m}_2026-12-15.jsonl", 170),
        "unlabelled_200": form990_score(f"results/form990_unlabelled_{m}_2026-12-15.jsonl", 200),
        "labelled_200": form990_score(LABELLED[m], 200),
        "swapped_170": form990_score(f"results/form990_swapped_{m}_2026-12-15.jsonl", 170),
    }
    for cond, s in form_out[m].items():
        print(f"F990 {m:6s} {cond:15s} conf F1={s['repeated-conflicting']['f1']:.4f} "
              f"({s['repeated-conflicting']['tp']}/{s['repeated-conflicting']['gold']}) "
              f"all F1={s['all']['f1']:.4f} single {s['single']['f1']:.4f} "
              f"ident {s['repeated-identical']['f1']:.4f} "
              f"prior {s['prior_year_picks']}/{s['prior_year_eligible_attempted']} docs={s['docs_seen']}")

ordering = {
    "first170": "form990-0..169, first 170 of docs.jsonl; selected set was "
                "shuffled with seed 20261213 in prepare_form990.py, so first-170 "
                "is a random subset",
    "schedule_j_first170": f"{sum(d['meta']['has_schedule_j'] for d in all_docs[:170])}/170",
    "schedule_j_last30": f"{sum(d['meta']['has_schedule_j'] for d in all_docs[170:])}/30",
    "schedule_j_all200": f"{sum(d['meta']['has_schedule_j'] for d in all_docs)}/200",
}
out = {"meta": {"date": "2026-12-15",
                "list_scoring": "one-to-one norm matching vs distinct annotated spans, micro P/R/F1",
                "subset_sizes": {k: len(v) for k, v in subsets.items()},
                "form990_ordering": ordering},
       "list_spans": list_out, "form990": form_out}
json.dump(out, open("results/listspans_form990_analyses_2026-12-15.json", "w"), indent=1)
print("ordering:", ordering)
print("wrote results/listspans_form990_analyses_2026-12-15.json")
