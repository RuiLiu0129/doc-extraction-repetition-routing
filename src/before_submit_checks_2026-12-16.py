#!/usr/bin/env python3
"""Before-submitting checks: stability CI/standardisation, signed overshoot.
Offline, stored outputs only."""
import glob, importlib.util, json, os, random, statistics, sys
from collections import defaultdict
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE); sys.path.insert(0, os.path.join(BASE, "src"))
spec = importlib.util.spec_from_file_location("ab", "src/run_legAB_2026-12-15.py")
ab = importlib.util.module_from_spec(spec); spec.loader.exec_module(ab)
from step1_multipage_smoke import norm, stratum, count_occurrences, CUAD_SHORT_LABELS

docs = ab.load_all(); gold, strat = {}, {}
for d in docs:
    for lab, val in d["gold"]:
        k = (d["doc_id"], lab); gold[k] = val
        strat[k] = stratum(count_occurrences(val, d["text"]),
                           len({norm(v) for v in d["all_answers"].get(lab, [val])}),
                           len(d["all_answers"].get(lab, [val])))
CHEAP = ["qwen", "mini", "flash", "haiku"]
PREFIX = {"qwen": "openrouter_qwen_qwen3-235b-a22b-2507",
          "mini": "openrouter_openai_gpt-5-mini",
          "flash": "openrouter_google_gemini-3-flash-preview",
          "haiku": "openrouter_anthropic_claude-haiku-4.5"}
def load_first(paths):
    rows = {}
    for fn in paths:
        for line in open(fn):
            if line.strip():
                r = json.loads(line); rows.setdefault((r["doc"], r["key"]), r)
    return rows
def pred_of(pred, k):
    r = pred.get(k)
    if r is None or not str(r.get("pred", "")).strip(): return None
    return str(r["pred"])

k10 = [k for k in gold if k[1] in CUAD_SHORT_LABELS]
clean41 = [k for k in k10 if strat[k] == "repeated-conflicting"
           and k[1] not in ("Parties", "Effective Date")]
single = [k for k in k10 if strat[k] == "single"]
# per (model, field): attempted-all-3, identical
rows = []  # (doc, label, group, attempted, identical)
for m in CHEAP:
    preds = [load_first([f"results/{PREFIX[m]}_test102_fulltext_schema{s}.jsonl"])
             for s in ("", "_seed2", "_seed3")]
    for group, keys in (("clean41", clean41), ("single", single)):
        for k in keys:
            ps = [pred_of(p, k) for p in preds]
            att = all(p is not None for p in ps)
            rows.append((k[0], k[1], group, att, att and len(set(ps)) == 1))

def rates(sample_rows):
    out = {}
    for group in ("clean41", "single"):
        a = [r for r in sample_rows if r[2] == group and r[3]]
        out[group] = (sum(r[4] for r in a), len(a))
    # label-standardised single: reweight single label rates to clean41
    # attempted label distribution (labels present in both attempted sets)
    cl = defaultdict(lambda: [0, 0]); sl = defaultdict(lambda: [0, 0])
    for r in sample_rows:
        if not r[3]: continue
        t = cl if r[2] == "clean41" else sl
        t[r[1]][0] += r[4]; t[r[1]][1] += 1
    labs = [l for l in cl if sl[l][1] > 0]
    wsum = sum(cl[l][1] for l in labs)
    std = sum(cl[l][1] / wsum * sl[l][0] / sl[l][1] for l in labs) if wsum else None
    out["std_single"] = std; out["std_labels"] = labs
    out["clean_in_std"] = (sum(cl[l][0] for l in labs), wsum)
    return out

base = rates(rows)
print("base", base)
# document bootstrap (resample docs, all models/fields within)
by_doc = defaultdict(list)
for r in rows: by_doc[r[0]].append(r)
doclist = sorted(by_doc); rng = random.Random(20261216)
boots = {"clean41": [], "single": [], "std_single": [], "gap_std": [], "gap_raw": []}
for _ in range(10000):
    sample = []
    for _ in doclist:
        sample += by_doc[doclist[rng.randrange(len(doclist))]]
    rr = rates(sample)
    if rr["clean41"][1] == 0 or rr["single"][1] == 0 or rr["std_single"] is None:
        continue
    c = rr["clean41"][0] / rr["clean41"][1]
    s = rr["single"][0] / rr["single"][1]
    boots["clean41"].append(c); boots["single"].append(s)
    boots["std_single"].append(rr["std_single"])
    boots["gap_std"].append(rr["std_single"] - c)
    boots["gap_raw"].append(s - c)
for k, v in boots.items():
    v.sort(); print(k, "n", len(v), "CI", round(v[250], 4), round(v[9750], 4))
print("clean rate", base["clean41"][0]/base["clean41"][1],
      "single", base["single"][0]/base["single"][1],
      "std_single", base["std_single"], "labels", base["std_labels"],
      "clean_in_std", base["clean_in_std"])
json.dump({"base": {k: v for k, v in base.items()},
           "boot_ci": {k: [sorted(v)[250], sorted(v)[9750]] for k, v in boots.items()}},
          open("results/before_submit_stability_2026-12-16.json", "w"), indent=1, default=str)
