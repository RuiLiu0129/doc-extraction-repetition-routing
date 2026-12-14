#!/usr/bin/env python3
"""Fourth external review, Q2: what do model errors look like on the 11
short-gold (<=8 tokens) non-Parties CUAD conflicting fields? Classify all
7 models x 11 fields from stored schema/full-text outputs. Offline, $0.

Categories (mutually exclusive, applied in order):
- missing: no prediction stored for the field
- exact: normalised prediction equals gold (expected 0)
- gold_embedded: gold value appears verbatim (normalised) inside a longer
  returned span (right value, wrong span boundary)
- definition_clause: prediction copies (near-)verbatim the *other*
  annotated candidate, which in these fields is a definition/reference
  clause ("effective on the date of signed acceptance...") rather than
  the short value; detected by token Jaccard >= 0.5 vs a non-gold
  candidate, or manual override below
- other: everything else (wrong value / reformatted value), listed.
"""
import importlib.util, json, os, re, sys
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

# Manual overrides after eyeballing every prediction (see dump in git log /
# results file): sonnet on cuad-test-10 returns the term clause, not the
# annotated definition, but it is the same failure type (a clause about
# commencement instead of the date value).
OVERRIDE = {
    # term/commencement clause instead of the date value
    ("cuad-test-10", "Effective Date", "sonnet"): "definition_clause",
    # definition clause not among annotated candidates
    ("cuad-test-10", "Effective Date", "mini"): "definition_clause",
    ("cuad-test-10", "Effective Date", "gpt5"): "definition_clause",
    ("cuad-test-10", "Effective Date", "gemini"): "definition_clause",
    # annotated definition clause plus following sentences (Jaccard < 0.5)
    ("cuad-test-6", "Effective Date", "mini"): "definition_clause",
    ("cuad-test-6", "Effective Date", "gpt5"): "definition_clause",
    ("cuad-test-6", "Effective Date", "gemini"): "definition_clause",
    # truncated copy of the annotated definition clause
    ("cuad-test-67", "Effective Date", "haiku"): "definition_clause",
    # preamble / term clause instead of the value
    ("cuad-test-91", "Effective Date", "mini"): "definition_clause",
    ("cuad-test-91", "Effective Date", "gemini"): "definition_clause",
}

cuad = off.DS("cuad")
conf = [k for k, s in cuad.gold_stratum.items() if s == "repeated-conflicting"]
nonp = [k for k in conf if k[1] != "Parties"]
short = sorted(k for k in nonp if len(str(cuad.gold_val[k]).split()) <= 8)

from collections import Counter
counts = Counter(); detail = []
for k in short:
    gold = cuad.gold_val[k]
    others = [c for c in set(all_ans.get(k, [])) if norm(c) != norm(gold)]
    for m in off.MODELS:
        r = cuad.pred[m].get(k)
        pred = r.get("pred", "") if r else None
        if pred is None or not str(pred).strip():
            cat = "missing"
        elif norm(pred) == norm(gold):
            cat = "exact"
        elif norm(gold) in norm(pred):
            cat = "gold_embedded"
        elif any(jac(pred, c) >= 0.5 for c in others):
            cat = "definition_clause"
        else:
            cat = "other"
        cat = OVERRIDE.get((k[0], k[1], m), cat)
        counts[cat] += 1
        detail.append({"doc": k[0], "label": k[1], "model": m, "gold": gold,
                       "pred": pred, "category": cat})
        if cat in ("other", "exact"):
            print(cat, k, m, "gold:", repr(gold), "pred:", repr(pred))

total = len(short) * len(off.MODELS)
print(f"\n{len(short)} fields x {len(off.MODELS)} models = {total}")
for cat, n in counts.most_common():
    print(f"{cat}: {n} ({n/total:.1%} of all, "
          f"{n/(total-counts['missing']):.1%} of attempted)")
json.dump({"counts": dict(counts), "total": total, "detail": detail},
          open("results/review4_q2_short_gold_errors_2026-12-14.json", "w"),
          indent=1)
print("wrote results/review4_q2_short_gold_errors_2026-12-14.json")
