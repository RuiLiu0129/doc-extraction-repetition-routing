"""Two-tier scorer for Paper 3 (offline, $0 — no model calls).

Scores model output files (one JSONL row per predicted field, as written by
``run_llm`` in step1_multipage_smoke.py) under TWO tiers, side by side:

- Tier 1 "exact" (完全一模一样): the prediction matches gold exactly, under
  the run-time scorer's own definition — ``norm()`` equality
  (``src/step1_multipage_smoke.py``: lowercase; strip ``$``/``£``/commas/
  whitespace; a parenthesised number is negative; a trailing all-zero
  decimal is dropped) with per-doc multiset consumption (each gold value
  can only be matched once, in file order). This tier is DEFINED to
  reproduce the previously reported headline F1s, so it uses the stored
  ``correct`` flags (the run-time scorer's own judgments) and the RECORDED
  recall denominators (CUAD 605, Kleister 3423, ExtractBench 7383). An
  independent recomputation via ``norm()`` is reported as a cross-check.
- Tier 2 "semantic" (语义一样): the prediction means the same thing even
  if worded/formatted differently. Both gold and prediction are passed
  through ``canon()`` before the same multiset-consumption matching:
  dates parsed to ISO (MM/DD/YYYY, Month D YYYY, D Month YYYY with
  ordinals and "day of", ISO, 2-digit years with pivot 30; numeric dates
  read month-first, the US convention for these datasets); money/numbers
  parsed to float (symbols/commas stripped, paren-negatives, 2-decimal
  rounding); strings stripped of case/punctuation/whitespace; booleans
  unified (true/false/yes/no/checkbox X -> True/False); nested lists/dicts
  compared field-wise recursively, lists as ORDER-INSENSITIVE multisets of
  their canonical elements (so a code/amount row list matches regardless
  of row order; null/blank sub-keys match each other).

The gap (semantic F1 - exact F1) quantifies how much of the failure is
formatting vs real error. The semantic tier is a SUPERSET judgement in
practice (anything exact-equal is also semantic-equal, except pathological
cases, which are reported): a bare date never matches a full-clause gold
(both sides must parse as a date for the date rule to apply), and an empty
prediction never matches anything.

Recall denominators
-------------------
- 12k-baseline files: CUAD 605, Kleister 3423, ExtractBench **7383**
  (the denominators the published F1s were computed against).
- ``_fulltext`` / ``_fulltext_schema`` files: CUAD 605, Kleister 3423,
  ExtractBench **7440** (the current loader total). The 57-field
  difference: the Nov 23 analyzer counted 7,383 ExtractBench gold fields;
  the loader as of Dec 10 counts 7,440. All 252 docs have rows in the 12k
  files, so no doc was skipped at run time; the difference is in the gold
  count itself and is not recoverable from the files (the Nov 23 runs used
  loader code that predates the Nov 24 commit). The scorer therefore uses
  the recorded denominator for 12k files (so the exact tier reproduces the
  published numbers) and the current loader total for full-text files
  (whose runs saw all 252 docs). Auto-detected from the filename;
  override with --ngold.

Usage:
    .venv/bin/python src/score_two_tier.py [--all-12k] [--files F ... --dataset D --variant 12k|fulltext]
    Writes results/two_tier_2026-12-10.json and prints the table.
    Exits non-zero if any exact-tier F1 fails to reproduce its recorded
    value (validation gate).
"""
import argparse
import ast
import datetime
import json
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

from step1_multipage_smoke import (  # noqa: E402
    count_occurrences,
    load_cuad,
    load_extractbench,
    load_form990,
    load_kleister,
    norm,
    stratum,
)

RECORDED_NGOLD = {"cuad": 605, "kleister": 3423, "extractbench": 7383}

# All 19 published 12k headline F1s (results summary + analyze_fulltext).
EXPECTED_12K = {
    ("cuad", "mini"): 0.310, ("cuad", "qwen"): 0.334, ("cuad", "flash"): 0.342,
    ("cuad", "haiku"): 0.353, ("cuad", "sonnet"): 0.370, ("cuad", "gpt5"): 0.375,
    ("cuad", "gempro"): 0.381,
    ("kleister", "flash"): 0.491, ("kleister", "qwen"): 0.506,
    ("kleister", "mini"): 0.514, ("kleister", "sonnet"): 0.547,
    ("kleister", "haiku"): 0.548, ("kleister", "gpt5"): 0.556,
    ("kleister", "gempro"): 0.563,
    ("extractbench", "flash"): 0.284, ("extractbench", "qwen"): 0.307,
    ("extractbench", "mini"): 0.322, ("extractbench", "haiku"): 0.348,
    ("extractbench", "gpt5"): 0.412, ("extractbench", "sonnet"): 0.419,
}

FILES_12K = {
    ("cuad", "mini"): "results/openrouter_openai_gpt-5-mini_test102.jsonl",
    ("cuad", "qwen"): "results/openrouter_qwen_qwen3-235b-a22b-2507_test102.jsonl",
    ("cuad", "flash"): "results/openrouter_google_gemini-2.5-flash_test102.jsonl",
    ("cuad", "haiku"): "results/openrouter_anthropic_claude-haiku-4.5_test102.jsonl",
    ("cuad", "sonnet"): "results/openrouter_anthropic_claude-sonnet-4.5_test102.jsonl",
    ("cuad", "gpt5"): "results/openrouter_openai_gpt-5_test102.jsonl",
    ("cuad", "gempro"): "results/openrouter_google_gemini-2.5-pro_test102.jsonl",
    ("kleister", "mini"): "results/openrouter_openai_gpt-5-mini_kleister-dev0.jsonl",
    ("kleister", "qwen"): "results/openrouter_qwen_qwen3-235b-a22b-2507_kleister-dev0.jsonl",
    ("kleister", "flash"): "results/openrouter_google_gemini-2.5-flash_kleister-dev0.jsonl",
    ("kleister", "haiku"): "results/openrouter_anthropic_claude-haiku-4.5_kleister-dev0.jsonl",
    ("kleister", "sonnet"): "results/openrouter_anthropic_claude-sonnet-4.5_kleister-dev0.jsonl",
    ("kleister", "gpt5"): "results/openrouter_openai_gpt-5_kleister-dev0.jsonl",
    ("kleister", "gempro"): "results/openrouter_google_gemini-2.5-pro_kleister-dev0.jsonl",
    ("extractbench", "mini"): "results/openrouter_openai_gpt-5-mini_extractbench-short.jsonl",
    ("extractbench", "qwen"): "results/openrouter_qwen_qwen3-235b-a22b-2507_extractbench-short.jsonl",
    ("extractbench", "flash"): "results/openrouter_google_gemini-2.5-flash_extractbench-short.jsonl",
    ("extractbench", "haiku"): "results/openrouter_anthropic_claude-haiku-4.5_extractbench-short.jsonl",
    ("extractbench", "sonnet"): "results/openrouter_anthropic_claude-sonnet-4.5_extractbench-short.jsonl",
    ("extractbench", "gpt5"): "results/openrouter_openai_gpt-5_extractbench-short.jsonl",
}

STRATA = ("single", "repeated-identical", "repeated-conflicting")

# ---------------------------------------------------------------------------
# Semantic canonicalisation
# ---------------------------------------------------------------------------

NONE = ("none",)  # top-level empty prediction: never matches anything.

_BOOL_TRUE = {"true", "yes", "checked", "x", "\u2713", "\u2714", "\u2611"}
_BOOL_FALSE = {"false", "no", "unchecked"}

_MONTHS = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9, "oct": 10,
    "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_MON = "|".join(sorted(_MONTHS, key=len, reverse=True))


def _valid_date(y, m, d):
    try:
        return datetime.date(y, m, d).isoformat()
    except ValueError:
        return None


def _try_parse_date(s):
    """Parse a whole value as a date -> 'YYYY-MM-DD', else None.

    Only the ENTIRE value (modulo a leading 'the'/'this' and trailing
    punctuation such as a sentence-final comma or period, or a dangling
    open bracket from a truncated annotation span) may be a date:
    a long clause that merely CONTAINS a date does not parse, so a
    bare-date prediction never matches a clause gold. Numeric dates are
    read month-first (US convention for these datasets); 2-digit years
    pivot at 30 (00-29 -> 20xx, 30-99 -> 19xx).
    """
    t = s.strip().lower().rstrip(".,;:([{").strip()
    t = re.sub(r"^(the|this)\s+", "", t)
    t = re.sub(r"\s+", " ", t)
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", t)
    if m:
        return _valid_date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = re.fullmatch(
        rf"(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:day\s+of\s+)?({_MON})\s*,?\s*(\d{{4}})", t)
    if m:
        return _valid_date(int(m.group(3)), _MONTHS[m.group(2)], int(m.group(1)))
    m = re.fullmatch(
        rf"({_MON})\s+(\d{{1,2}})(?:st|nd|rd|th)?\s*,?\s*(\d{{4}})", t)
    if m:
        return _valid_date(int(m.group(3)), _MONTHS[m.group(1)], int(m.group(2)))
    m = re.fullmatch(r"(\d{1,2})[-/](\d{1,2})[-/](\d{2,4})", t)
    if m:
        y = int(m.group(3))
        if y < 100:
            y += 2000 if y < 30 else 1900
        return _valid_date(y, int(m.group(1)), int(m.group(2)))
    m = re.fullmatch(rf"({_MON})\s+(\d{{4}})", t)
    if m:
        return f"{int(m.group(2)):04d}-{_MONTHS[m.group(1)]:02d}"
    return None


_NUM_RE = re.compile(r"[+-]?\d+(?:\.\d+)?")


def _try_number(s):
    """Parse a whole value as a number -> rounded float, else None."""
    t = s.strip()
    if not t:
        return None
    t = (t.replace("\u2212", "-").replace("\u2013", "-")
          .replace("\u2014", "-").replace("$", "").replace("\u00a3", "")
          .replace("\u20ac", "").replace(",", "").replace("%", "").strip())
    neg = False
    if t.startswith("(") and t.endswith(")"):
        neg = True
        t = t[1:-1].strip()
    t = t.rstrip(".")
    if not _NUM_RE.fullmatch(t):
        return None
    try:
        v = float(t)
    except ValueError:
        return None
    return round(-abs(v) if neg else v, 2)


def _try_parse_structured(s):
    t = s.strip()
    if not (t.startswith("[") or t.startswith("{")):
        return None
    try:
        return json.loads(t)
    except (json.JSONDecodeError, ValueError):
        pass
    try:
        return ast.literal_eval(t)
    except (ValueError, SyntaxError):
        return None


def _canon_str(s):
    t = unicodedata.normalize("NFKD", s.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def canon(value):
    """Canonical form of one gold/prediction value (hashable).

    Returns a tuple tagged by kind: ("none",) for empty, ("bool", b),
    ("date", "YYYY-MM-DD"), ("num", float), ("str", s),
    ("list", (...)) / ("dict", (...)) for nested values (lists compared
    as ORDER-INSENSITIVE multisets of canonical elements; dicts sorted
    by key; null/blank sub-values canonicalise to ("none",) and match
    each other INSIDE a structure — the never-matches rule applies only
    at the top level of a field comparison).
    """
    if value is None:
        return NONE
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        return ("num", round(float(value), 2))
    if isinstance(value, (list, tuple)):
        return ("list", tuple(sorted((canon(v) for v in value), key=repr)))
    if isinstance(value, dict):
        return ("dict", tuple(sorted(
            ((str(k), canon(v)) for k, v in value.items()), key=repr)))
    s = str(value).strip()
    if not s:
        return NONE
    st = _try_parse_structured(s)
    if st is not None:
        return canon(st)
    low = s.lower()
    if low in _BOOL_TRUE:
        return ("bool", True)
    if low in _BOOL_FALSE:
        return ("bool", False)
    d = _try_parse_date(s)
    if d is not None:
        return ("date", d)
    num = _try_number(s)
    if num is not None:
        return ("num", num)
    return ("str", _canon_str(s))


# ---------------------------------------------------------------------------
# Loading gold + strata
# ---------------------------------------------------------------------------

def load_gold(dataset):
    """Return (gold_by_doc, gold_stratum_counts, current_ngold).

    gold_by_doc: doc_id -> list of (key, value-string) gold pairs.
    gold_stratum_counts: stratum -> number of gold fields, assigned the
    same way run_llm assigns a row's stratum (per (doc, key): max
    normalised occurrences over that key's gold values + field_stats).
    """
    if dataset == "cuad":
        docs = load_cuad(102, split="test")
    elif dataset == "kleister":
        docs = load_kleister(440, split="test")
    elif dataset == "extractbench":
        docs = load_extractbench(252)
    elif dataset == "form990":
        docs = load_form990(200)
    else:
        raise ValueError(f"unknown dataset {dataset!r}")
    gold_by_doc = {}
    stratum_counts = Counter()
    for d in docs:
        gold_by_doc[d["doc_id"]] = list(d["gold"])
        keys = {k for k, _ in d["gold"]}
        for key in keys:
            vals = [v for k, v in d["gold"] if k == key]
            n_occ = max((count_occurrences(v, d["text"]) for v in vals), default=0)
            fs = d.get("field_stats", {}).get(key, {"distinct": 1, "n_annot": 1})
            s = stratum(n_occ, fs["distinct"], fs["n_annot"])
            stratum_counts[s] += len(vals)
    ngold = sum(len(v) for v in gold_by_doc.values())
    return gold_by_doc, dict(stratum_counts), ngold


def f1(tp, npred, ngold):
    p = tp / npred if npred else 0.0
    r = tp / ngold if ngold else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


# ---------------------------------------------------------------------------
# Scoring one file
# ---------------------------------------------------------------------------

def score_file(path, dataset, variant, gold_by_doc, stratum_counts, ngold):
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    docs_seen = {r["doc"] for r in rows}

    # Per-doc gold multisets, one per tier (consumption in file order,
    # exactly like run_llm).
    exact_gold = {
        doc: Counter((k, norm(v)) for k, v in pairs)
        for doc, pairs in gold_by_doc.items()
    }
    sem_gold = {
        doc: Counter((k, canon(v)) for k, v in pairs)
        for doc, pairs in gold_by_doc.items()
    }
    # Gold values per (doc, key) for rescued-sample display.
    gold_vals = defaultdict(list)
    for doc, pairs in gold_by_doc.items():
        for k, v in pairs:
            gold_vals[(doc, k)].append(v)

    tp_flag = 0
    tp_exact_recomp = 0
    tp_sem = 0
    flag_mismatch = []  # (doc, key, pred, flag, recomputed)
    sem_tp_by_stratum = Counter()
    exact_tp_by_stratum = Counter()
    rescued = []  # rows semantic-correct but exact-incorrect
    lost = []  # rows exact-correct but semantic-incorrect (canon bug signal)
    for r in rows:
        doc, key = r["doc"], r["key"]
        pred = r.get("pred", "")
        flag = bool(r.get("correct"))
        if flag:
            tp_flag += 1
            exact_tp_by_stratum[r.get("stratum")] += 1
        item_e = (key, norm(pred))
        ok_e = False
        c = exact_gold.get(doc)
        if c is not None and c.get(item_e, 0) > 0:
            c[item_e] -= 1
            ok_e = True
        if ok_e:
            tp_exact_recomp += 1
        if flag != ok_e:
            flag_mismatch.append((doc, key, pred, flag, ok_e))
        item_s = (key, canon(pred))
        ok_s = False
        if item_s[1] != NONE:
            c2 = sem_gold.get(doc)
            if c2 is not None and c2.get(item_s, 0) > 0:
                c2[item_s] -= 1
                ok_s = True
        if ok_s:
            tp_sem += 1
            sem_tp_by_stratum[r.get("stratum")] += 1
        if ok_s and not flag:
            rescued.append((doc, key, pred, gold_vals.get((doc, key), [])))
        if flag and not ok_s:
            lost.append((doc, key, pred, gold_vals.get((doc, key), [])))

    npred = len(rows)
    p_e, r_e, f_e = f1(tp_flag, npred, ngold)
    p_s, r_s, f_s = f1(tp_sem, npred, ngold)
    per_stratum = {}
    for s in STRATA:
        g = stratum_counts.get(s, 0)
        tpe = exact_tp_by_stratum.get(s, 0)
        tps = sem_tp_by_stratum.get(s, 0)
        att = sum(1 for r in rows if r.get("stratum") == s)
        _, _, fe = f1(tpe, att, g) if g else (0, 0, 0)
        _, _, fs = f1(tps, att, g) if g else (0, 0, 0)
        # NOTE: per-stratum F1 here uses stratum-attempted as npred and
        # stratum gold as ngold; attempted rows carry the row's stratum.
        per_stratum[s] = {
            "gold": g, "attempted": att,
            "exact_tp": tpe, "exact_f1": round(fe, 4),
            "semantic_tp": tps, "semantic_f1": round(fs, 4),
        }
    return {
        "file": path, "dataset": dataset, "variant": variant,
        "rows": npred, "docs_seen": len(docs_seen),
        "ngold": ngold, "stratum_gold": stratum_counts,
        "exact": {"tp": tp_flag, "p": round(p_e, 4), "r": round(r_e, 4),
                  "f1": round(f_e, 4)},
        "exact_recomputed_tp": tp_exact_recomp,
        "flag_mismatch": flag_mismatch,
        "semantic": {"tp": tp_sem, "p": round(p_s, 4), "r": round(r_s, 4),
                     "f1": round(f_s, 4)},
        "gap": round(f_s - f_e, 4),
        "rescued": tp_sem - tp_flag,
        "lost": len(lost),
        "per_stratum": per_stratum,
        "rescued_samples": rescued[:5],
        "lost_samples": lost[:5],
    }


def detect_dataset(filename):
    """Dataset from a result filename (test102 -> cuad, kleister-dev0 ->
    kleister, extractbench-short -> extractbench)."""
    base = os.path.basename(filename)
    if "form990" in base:
        return "form990"
    if "kleister" in base:
        return "kleister"
    if "extractbench" in base:
        return "extractbench"
    if "test102" in base:
        return "cuad"
    return None


def main():
    ap = argparse.ArgumentParser(description="Two-tier scorer (exact vs semantic).")
    ap.add_argument("--files", nargs="*", default=None,
                    help="Result JSONL files to score (default: all 12k files). "
                         "Dataset is auto-detected from each filename unless "
                         "--dataset is given.")
    ap.add_argument("--dataset", choices=["cuad", "kleister", "extractbench", "form990"],
                    default=None, help="Dataset for --files (overrides auto-detection).")
    ap.add_argument("--variant", choices=["12k", "fulltext"], default=None,
                    help="Recall-denominator variant; default auto-detects from "
                         "the filename ('_fulltext' in name -> fulltext).")
    ap.add_argument("--model", default=None,
                    help="Model label for --files output (default: filename).")
    ap.add_argument("--out", default="results/two_tier_2026-12-10.json",
                    help="JSON report path.")
    args = ap.parse_args()

    jobs = []
    if args.files:
        for f in args.files:
            ds = args.dataset or detect_dataset(f)
            if not ds:
                raise SystemExit(f"cannot detect dataset from filename: {f} "
                                 "(pass --dataset)")
            variant = args.variant or ("fulltext" if "_fulltext" in f else "12k")
            jobs.append((ds, args.model or os.path.basename(f), f, variant))
    else:
        for (ds, model), f in sorted(FILES_12K.items()):
            jobs.append((ds, model, f, "12k"))

    gold_cache = {}
    results = {}
    gate_failures = []
    for dataset, model, path, variant in jobs:
        if not os.path.exists(path):
            print(f"{dataset:12s} {model:7s} MISSING ({path})")
            continue
        if dataset not in gold_cache:
            gold_cache[dataset] = load_gold(dataset)
        gold_by_doc, stratum_counts, current_ngold = gold_cache[dataset]
        ngold = (current_ngold if variant == "fulltext"
                 else RECORDED_NGOLD[dataset])
        res = score_file(path, dataset, variant, gold_by_doc,
                         stratum_counts, ngold)
        results[f"{dataset}/{model}"] = res
        exp = EXPECTED_12K.get((dataset, model)) if variant == "12k" else None
        gate = ""
        if exp is not None:
            diff = res["exact"]["f1"] - exp
            ok = abs(diff) <= 0.001
            gate = f" gate {'PASS' if ok else 'FAIL'} (expected {exp:.3f}, diff {diff:+.4f})"
            if not ok:
                gate_failures.append((dataset, model, res["exact"]["f1"], exp))
        print(f"{dataset:12s} {model:7s} rows={res['rows']:5d} docs={res['docs_seen']:3d} "
              f"exact P={res['exact']['p']:.3f} R={res['exact']['r']:.3f} F1={res['exact']['f1']:.3f} | "
              f"sem P={res['semantic']['p']:.3f} R={res['semantic']['r']:.3f} F1={res['semantic']['f1']:.3f} | "
              f"gap={res['gap']:+.3f} rescued={res['rescued']} lost={res['lost']} "
              f"recomp_tp={res['exact_recomputed_tp']} vs flag_tp={res['exact']['tp']} "
              f"mismatch={len(res['flag_mismatch'])} ngold={ngold}{gate}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, ensure_ascii=False, indent=1, default=str)
        print(f"\nJSON report -> {args.out}")
    if gate_failures:
        print("\nGATE FAILURES (exact tier did not reproduce recorded F1):")
        for ds, m, got, exp in gate_failures:
            print(f"  {ds}/{m}: got {got:.4f}, expected {exp:.3f}")
        raise SystemExit(1)
    print("\nExact-tier validation gate: all checked legs reproduced "
          "(within 0.001 of recorded F1).")


if __name__ == "__main__":
    main()
