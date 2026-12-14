#!/usr/bin/env python3
"""Third external review, W1: decompose CUAD non-Parties conflicting fields
by label and gold length; exact vs any-annotated vs overlap. Offline, $0."""
import importlib.util, json, os, re, sys
from collections import defaultdict
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src")); os.chdir(BASE)
spec = importlib.util.spec_from_file_location(
    "off", os.path.join(BASE, "src", "offline_analyses_schema_2026-12-13.py"))
off = importlib.util.module_from_spec(spec); spec.loader.exec_module(off)
from step1_multipage_smoke import norm, CUAD_SHORT_LABELS

raw = json.load(open("data/test.json")); all_ans = {}
for i, entry in enumerate(raw["data"][:102]):
    for para in entry["paragraphs"]:
        for qa in para["qas"]:
            mm = re.search(r'related to "([^"]+)"', qa["question"])
            if not mm or mm.group(1) not in CUAD_SHORT_LABELS:
                continue
            vals = [a["text"] for a in qa.get("answers") or [] if a.get("text")]
            if vals:
                all_ans.setdefault((f"cuad-test-{i}", mm.group(1)), []).extend(vals)

def toks(s):
    return set(re.findall(r"[a-z0-9]+", str(s).lower()))

def jac(a, b):
    A, B = toks(a), toks(b)
    return len(A & B) / len(A | B) if A and B else 0.0

cuad = off.DS("cuad")
conf = [k for k, s in cuad.gold_stratum.items() if s == "repeated-conflicting"]
nonp = [k for k in conf if k[1] != "Parties"]

def ntok(k):
    return len(str(cuad.gold_val[k]).split())

def score_keys(keys, model):
    """exact (first-span), any-annotated exact, overlap-any; F1 with
    attempted predictions as precision denominator (as in paper)."""
    tp = {"exact": 0, "any": 0, "overlap": 0}; att = 0
    for k in keys:
        r = cuad.pred[model].get(k)
        if r is None:
            continue
        att += 1
        pred = r.get("pred", "")
        if norm(pred) == norm(cuad.gold_val[k]):
            tp["exact"] += 1
        if any(norm(pred) == norm(c) for c in all_ans.get(k, [])):
            tp["any"] += 1
        if any(jac(pred, c) >= 0.5 for c in all_ans.get(k, [])):
            tp["overlap"] += 1
    return {mode: {"tp": tp[mode], "attempted": att, "gold": len(keys),
                   "f1": off.f1(tp[mode], att, len(keys))[2]}
            for mode in tp}

out = {"by_label": {}, "by_length": {}, "strata_overlap": {}}
labels = sorted({k[1] for k in nonp}, key=lambda l: -sum(1 for k in nonp if k[1] == l))
for lab in labels:
    ks = [k for k in nonp if k[1] == lab]
    out["by_label"][lab] = {
        "n": len(ks),
        "gold_tokens_median": sorted(ntok(k) for k in ks)[len(ks) // 2],
        "gold_tokens_range": [min(ntok(k) for k in ks), max(ntok(k) for k in ks)],
        "models": {m: score_keys(ks, m) for m in off.MODELS},
    }
    print(lab, len(ks), "tokmed", out["by_label"][lab]["gold_tokens_median"],
          {m: (round(out["by_label"][lab]["models"][m]["exact"]["f1"], 3),
               round(out["by_label"][lab]["models"][m]["overlap"]["f1"], 3))
           for m in off.MODELS})

# length split: short gold (<=8 tokens: dates, jurisdictions, amounts as
# annotated) vs clause-length gold (>8 tokens)
for name, ks in (("short_le8tok", [k for k in nonp if ntok(k) <= 8]),
                 ("clause_gt8tok", [k for k in nonp if ntok(k) > 8]),
                 ("date_labels", [k for k in nonp if "Date" in k[1]]),
                 ("nondate_labels", [k for k in nonp if "Date" not in k[1]])):
    out["by_length"][name] = {"n": len(ks),
                              "labels": {l: sum(1 for k in ks if k[1] == l)
                                         for l in labels if any(k[1] == l for k in ks)},
                              "models": {m: score_keys(ks, m) for m in off.MODELS}}
    print(name, len(ks),
          {m: (round(out["by_length"][name]["models"][m]["exact"]["f1"], 3),
               round(out["by_length"][name]["models"][m]["any"]["f1"], 3),
               round(out["by_length"][name]["models"][m]["overlap"]["f1"], 3))
           for m in off.MODELS})

# overlap F1 by stratum (excl Parties for conflicting) to test "weakest"
for stratum in ("single", "repeated-identical", "repeated-conflicting"):
    ks = [k for k, s in cuad.gold_stratum.items() if s == stratum]
    if stratum == "repeated-conflicting":
        ks = [k for k in ks if k[1] != "Parties"]
    out["strata_overlap"][stratum] = {"n": len(ks),
                                      "models": {m: score_keys(ks, m) for m in off.MODELS}}
    print("stratum", stratum, len(ks),
          {m: round(out["strata_overlap"][stratum]["models"][m]["overlap"]["f1"], 3)
           for m in off.MODELS})

json.dump(out, open("results/review3_fixes_2026-12-14.json", "w"), indent=1)
print("wrote results/review3_fixes_2026-12-14.json")
