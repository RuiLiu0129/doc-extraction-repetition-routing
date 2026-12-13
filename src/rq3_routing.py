#!/usr/bin/env python3
"""Paper 3 — RQ3 routing/cascade simulation, OFFLINE from stored outputs.

Compares, per dataset (CUAD test102, Kleister dev-0, ExtractBench short):
  1. always-cheap / always-expensive baselines
  2. post-confidence cascade (doc-level replace + field-level merge variant)
  3. two-cheap cross-check (haiku primary; mini/flash/qwen checker)
  4. oracle upper bound (escalate only docs the cheap model got wrong)

No API calls. Costs are reconstructed from OpenRouter list prices and
measured text lengths (see COST MODEL in the output markdown).
Deterministic (fixed seed for bootstrap).

Usage (from the repo root):
    .venv/bin/python src/rq3_routing.py [--out-dir results] [--no-bootstrap]
"""
import argparse
import json
import lzma
import os
import re
import sys
from collections import Counter, defaultdict

# Force offline HF cache use (ExtractBench gold comes from the local cache).
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(BASE, "results")
DATA = os.path.join(BASE, "data")

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------
# short -> (openrouter id, tier, results filename prefix)
MODELS = {
    "mini":   ("openai/gpt-5-mini", "cheap", "openrouter_openai_gpt-5-mini"),
    "qwen":   ("qwen/qwen3-235b-a22b-2507", "cheap", "openrouter_qwen_qwen3-235b-a22b-2507"),
    "flash":  ("google/gemini-2.5-flash", "cheap", "openrouter_google_gemini-2.5-flash"),
    "haiku":  ("anthropic/claude-haiku-4.5", "cheap", "openrouter_anthropic_claude-haiku-4.5"),
    "sonnet": ("anthropic/claude-sonnet-4.5", "expensive", "openrouter_anthropic_claude-sonnet-4.5"),
    "gpt5":   ("openai/gpt-5", "expensive", "openrouter_openai_gpt-5"),
    "gempro": ("google/gemini-2.5-pro", "expensive", "openrouter_google_gemini-2.5-pro"),
}
CHEAP = [m for m in ("mini", "qwen", "flash", "haiku") ]
EXPENSIVE = ["sonnet", "gpt5", "gempro"]
DATASETS = {
    "cuad": {"split": "test102", "ndocs": 102, "ngold": 605},
    "kleister": {"split": "kleister-dev0", "ndocs": 440, "ngold": 3423},
    "extractbench": {"split": "extractbench-short", "ndocs": 252, "ngold": 7383},
}
# Models actually run per dataset (gempro never ran ExtractBench).
DATASET_MODELS = {
    "cuad": ["mini", "qwen", "flash", "haiku", "sonnet", "gpt5", "gempro"],
    "kleister": ["mini", "qwen", "flash", "haiku", "sonnet", "gpt5", "gempro"],
    "extractbench": ["mini", "qwen", "flash", "haiku", "sonnet", "gpt5"],
}

# Validation gate: headline micro-F1s from docs/paper3-results-summary-2026-11-24.md
EXPECTED_F1 = {
    "cuad": {"mini": 0.310, "qwen": 0.334, "flash": 0.342, "haiku": 0.353,
             "sonnet": 0.370, "gpt5": 0.375, "gempro": 0.381},
    "kleister": {"mini": 0.514, "qwen": 0.506, "flash": 0.491, "haiku": 0.548,
                 "sonnet": 0.547, "gpt5": 0.556, "gempro": 0.563},
    "extractbench": {"haiku": 0.348, "mini": 0.322, "qwen": 0.307,
                     "flash": 0.284, "sonnet": 0.419, "gpt5": 0.412},
}
EXPECTED_STP = {"cuad": 0, "kleister": 0, "extractbench": 0}

# OpenRouter list prices, $ per token (fetched 2026-12-10 from
# https://openrouter.ai/api/v1/models; gemini-2.5-flash is DELISTED as of
# Dec 10, so its price is the Nov 22-23 list price; gemini-2.5-pro is
# confirmed live at the same price under google/gemini-2.5-pro-preview).
PRICE_PER_TOKEN = {
    "mini":   (0.25e-6, 2.00e-6),
    "qwen":   (0.09e-6, 0.55e-6),
    "flash":  (0.30e-6, 2.50e-6),   # Nov 22-23 list price (delisted Dec 10)
    "haiku":  (1.00e-6, 5.00e-6),
    "sonnet": (3.00e-6, 15.00e-6),
    "gpt5":   (1.25e-6, 10.00e-6),
    "gempro": (1.25e-6, 10.00e-6),  # live Dec 10 via -preview listing
}

MAX_CHARS = 12000
THRESHOLDS = [0, 50, 60, 70, 80, 85, 90, 95, 100]

PROMPT_TEMPLATE = """Extract the following fields from this contract text.
Return ONLY a JSON object: {{"fields": [{{"key": ..., "value": ..., "confidence": ...}}, ...]}}
- key: one of {labels}.
- value: the text exactly as printed in the document, or "" if the field does not appear.
- confidence: probability (0-100) that this value is exactly correct.
Only include fields that appear in the document.
Document text (truncated to {max_chars} characters):
---
{text}
---
"""

CUAD_SHORT_LABELS = {
    "Document Name", "Parties", "Agreement Date", "Effective Date",
    "Expiration Date", "Governing Law", "Notice Period To Terminate Renewal",
    "Termination For Convenience", "Price Restrictions", "Minimum Commitment",
}
KLEISTER_KEYS = [
    "address__post_town", "address__postcode", "address__street_line",
    "charity_name", "charity_number",
    "income_annually_in_british_pounds", "report_date",
    "spending_annually_in_british_pounds",
]
KLEISTER_MONEY_KEYS = {
    "income_annually_in_british_pounds", "spending_annually_in_british_pounds",
}

# ---------------------------------------------------------------------------
# Normalisation / stratum helpers (same rules as src/step1_multipage_smoke.py)
# ---------------------------------------------------------------------------
_MONEY_RE = re.compile(r"£\s*\d[\d,]*(\.\d{1,2})?|\d{1,3}(,\d{3})+(\.\d{1,2})?|\d+\.\d{2}")


def norm(s):
    s = str(s).lower().replace("_", " ")
    s = s.replace("$", "").replace("£", "").replace(",", "")
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) >= 2 and s.startswith("(") and s.endswith(")"):
        inner = s[1:-1].strip()
        if re.fullmatch(r"-?[\d\s.,]+", inner):
            return "-" + norm(inner)
        s = inner
    s = s.strip("()").strip()
    if re.fullmatch(r"-?\d+\.\d+", s):
        whole, frac = s.split(".")
        if set(frac) == {"0"}:
            s = whole
    return s


def unescape_kleister_text(t):
    return (t.replace("\\\\", "\x00").replace("\\n", "\n").replace("\\t", " ")
             .replace("\\f", "\n").replace("\x00", "\\"))


def kleister_money_distinct(gold_value, text):
    gold = norm(gold_value)
    if not gold:
        return 1
    distinct = set()
    for line in text.split("\n"):
        amounts = {norm(m.group(0)) for m in _MONEY_RE.finditer(line)}
        if gold in amounts:
            distinct |= amounts
    return max(1, len(distinct))


def count_occurrences(value, text):
    v = norm(value)
    if not v or len(v) < 2:
        return 0
    return norm(text).count(v)


def stratum(n_occurrences, n_distinct_values, n_annotated=1):
    if n_distinct_values >= 2:
        return "repeated-conflicting"
    if n_occurrences >= 2 or n_annotated >= 2:
        return "repeated-identical"
    return "single"


# ---------------------------------------------------------------------------
# Dataset loaders (gold + text). Independent re-implementation of the
# loader logic in src/step1_multipage_smoke.py; no import of that module.
# ---------------------------------------------------------------------------
def load_cuad_test():
    with open(os.path.join(DATA, "test.json"), encoding="utf-8") as fh:
        raw = json.load(fh)
    docs = []
    for i, entry in enumerate(raw["data"][:102]):
        text = " ".join(p.get("context", "") for p in entry["paragraphs"])
        pairs, seen, all_answers = [], set(), {}
        for para in entry["paragraphs"]:
            for qa in para["qas"]:
                m = re.search(r'related to "([^"]+)"', qa["question"])
                if not m:
                    continue
                label = m.group(1)
                if label not in CUAD_SHORT_LABELS:
                    continue
                for a in qa.get("answers") or []:
                    if a.get("text"):
                        all_answers.setdefault(label, []).append(a["text"])
                if label in seen or not qa.get("answers"):
                    continue
                value = qa["answers"][0]["text"]
                if value:
                    seen.add(label)
                    pairs.append((label, value))
        if not text or not pairs:
            continue
        field_stats = {
            label: {"distinct": max(1, len({norm(v) for v in vals})), "n_annot": len(vals)}
            for label, vals in all_answers.items()
        }
        docs.append({"doc_id": f"cuad-test-{i}", "text": text, "gold": pairs,
                     "field_stats": field_stats})
    return docs


def load_kleister_test():
    data_dir = os.path.join(DATA, "kleister-charity", "dev-0")
    with open(os.path.join(data_dir, "expected.tsv"), encoding="utf-8") as fh:
        expected = [ln.rstrip("\n") for ln in fh]
    docs = []
    with lzma.open(os.path.join(data_dir, "in.tsv.xz"), "rt", encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            if i >= 440 or i >= len(expected):
                break
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 6:
                continue
            text = unescape_kleister_text(parts[5])
            pairs, field_stats = [], {}
            for kv in expected[i].split(" "):
                if "=" not in kv:
                    continue
                key, value = kv.split("=", 1)
                if key not in KLEISTER_KEYS or not value:
                    continue
                pairs.append((key, value.replace("_", " ")))
                if key in KLEISTER_MONEY_KEYS:
                    field_stats[key] = {"distinct": kleister_money_distinct(value, text), "n_annot": 1}
                else:
                    field_stats[key] = {"distinct": 1, "n_annot": 1}
            if not text or not pairs:
                continue
            docs.append({"doc_id": f"kleister-test-{i}", "text": text, "gold": pairs,
                         "field_stats": field_stats})
    return docs


def load_extractbench_short():
    from datasets import load_dataset
    ds = load_dataset("llamaindex/ExtractBench", split="short")
    docs = []
    for i in range(min(252, len(ds))):
        ex = ds[i]
        expected = ex.get("expected_output") or {}
        if isinstance(expected, str):
            try:
                expected = json.loads(expected)
            except json.JSONDecodeError:
                expected = {}
        pairs = [(k, str(v)) for k, v in expected.items() if v not in (None, "")]
        if not pairs:
            continue
        pdf_rel = ex.get("pdf") or ""
        txt_path = os.path.join(DATA, "extractbench", pdf_rel[:-4] + ".txt")
        text = ""
        if os.path.exists(txt_path):
            with open(txt_path, encoding="utf-8", errors="replace") as fh:
                text = fh.read()
        if text and pairs:
            docs.append({"doc_id": f"extractbench-short-{i}", "text": text,
                         "gold": pairs, "field_stats": {}})
    return docs


LOADERS = {"cuad": load_cuad_test, "kleister": load_kleister_test,
           "extractbench": load_extractbench_short}


def gold_stratum(doc, key, value):
    """Stratum of one gold field, same rule the runner used for rows."""
    n_occ = count_occurrences(value, doc["text"])
    fs = doc.get("field_stats", {}).get(key, {"distinct": 1, "n_annot": 1})
    return stratum(n_occ, fs["distinct"], fs["n_annot"])


# ---------------------------------------------------------------------------
# Result files
# ---------------------------------------------------------------------------
def load_rows(dataset, model):
    path = os.path.join(RESULTS, f"{MODELS[model][2]}_{DATASETS[dataset]['split']}.jsonl")
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def dedupe_first(rows):
    """One prediction per (doc, key): first row in file order (emission order)."""
    seen = {}
    for r in rows:
        k = (r["doc"], r["key"])
        if k not in seen:
            seen[k] = r
    return seen  # (doc, key) -> row


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score_predictions(pred, gold_per_doc, gold_stratum_map, doc_ids):
    """pred: dict (doc, key) -> row (with 'correct'). Returns metrics dict."""
    tp = 0
    attempted = 0
    tp_s = Counter()
    att_s = Counter()
    gold_s = Counter()
    correct_per_doc = Counter()
    for (doc, key), r in pred.items():
        attempted += 1
        s = r["stratum"]
        att_s[s] += 1
        if r["correct"]:
            tp += 1
            tp_s[s] += 1
            correct_per_doc[doc] += 1
    for (doc, key), s in gold_stratum_map.items():
        gold_s[s] += 1
    ngold = sum(gold_per_doc.values())
    p = tp / attempted if attempted else 0.0
    rc = tp / ngold if ngold else 0.0
    f1 = 2 * p * rc / (p + rc) if (p + rc) else 0.0
    by = {}
    for s in ("single", "repeated-identical", "repeated-conflicting"):
        ps = tp_s[s] / att_s[s] if att_s[s] else 0.0
        rs = tp_s[s] / gold_s[s] if gold_s[s] else 0.0
        fs = 2 * ps * rs / (ps + rs) if (ps + rs) else 0.0
        by[s] = {"f1": fs, "p": ps, "r": rs, "tp": tp_s[s],
                 "attempted": att_s[s], "gold": gold_s[s],
                 "attempted_acc": tp_s[s] / att_s[s] if att_s[s] else 0.0}
    stp = sum(1 for d in doc_ids if correct_per_doc.get(d, 0) == gold_per_doc[d])
    return {"f1": f1, "p": p, "r": rc, "tp": tp, "attempted": attempted,
            "gold": ngold, "stp": stp, "ndocs": len(doc_ids), "by_stratum": by}


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------
def prompt_chars_for_doc(doc):
    labels = ", ".join(sorted({k for k, _ in doc["gold"]}))
    return len(PROMPT_TEMPLATE.format(labels=labels, max_chars=MAX_CHARS, text=""))


def estimate_costs(dataset, docs, rows_by_model):
    """Per-model per-doc estimated cost in $. Returns cost[model][doc] and a
    diagnostics dict. Input tokens = (prompt + truncated text)/4 chars;
    output tokens = reconstructed emitted JSON/4 chars."""
    doc_by_id = {d["doc_id"]: d for d in docs}
    # median output tokens per model (for zero-row docs: call happened, output unknown)
    median_out = {}
    out_chars = {}
    for model, rows in rows_by_model.items():
        per_doc = defaultdict(list)
        for r in rows:
            per_doc[r["doc"]].append(r)
        oc = {}
        for doc_id, rs in per_doc.items():
            chars = 14  # {"fields": [...]}
            for r in rs:
                conf = r.get("confidence")
                conf_s = str(conf) if conf is not None else "null"
                chars += 38 + len(r["key"]) + len(str(r["pred"])) + len(conf_s)
            oc[doc_id] = chars / 4.0
        out_chars[model] = oc
        vals = sorted(oc.values())
        median_out[model] = vals[len(vals) // 2] if vals else 100.0
    cost = {}
    diag = {}
    for model, rows in rows_by_model.items():
        pin, pout = PRICE_PER_TOKEN[model]
        c = {}
        for d in docs:
            doc_id = d["doc_id"]
            in_tok = (prompt_chars_for_doc(d) + min(len(d["text"]), MAX_CHARS)) / 4.0
            out_tok = out_chars[model].get(doc_id, median_out[model])
            c[doc_id] = in_tok * pin + out_tok * pout
        cost[model] = c
        diag[model] = {"cost_per_doc": sum(c.values()) / len(c),
                       "total": sum(c.values()),
                       "in_tok_per_doc": sum((prompt_chars_for_doc(d) + min(len(d["text"]), MAX_CHARS)) / 4.0 for d in docs) / len(docs),
                       "out_tok_per_doc": sum(out_chars[model].get(d["doc_id"], median_out[model]) for d in docs) / len(docs)}
    return cost, diag


# ---------------------------------------------------------------------------
# Routing methods
# ---------------------------------------------------------------------------
def doc_min_conf(cheap_by_doc, doc_id):
    """Minimum cheap confidence across the doc's fields. None if no rows."""
    rows = cheap_by_doc.get(doc_id, {})
    if not rows:
        return None
    confs = [r.get("confidence") if r.get("confidence") is not None else 0
             for r in rows.values()]
    return min(confs)


def apply_method(kind, cheap, expensive, T, docs, gold_per_doc, gold_stratum_map,
                 doc_ids, cheap_by_doc, exp_by_doc, checker_by_doc=None):
    """Returns (final pred dict, escalated set of doc ids). *_by_doc are
    {doc: {key: row}} dicts (deduped, first row per key)."""
    escalated = set()
    final = {}
    for d in doc_ids:
        cheap_rows = cheap_by_doc.get(d, {})
        exp_rows = exp_by_doc.get(d, {})
        esc = False
        if kind == "cascade-doc" or kind == "cascade-field":
            mc = doc_min_conf(cheap_by_doc, d)
            esc = (mc is None) or (mc < T)
        elif kind == "crosscheck":
            chk_rows = checker_by_doc.get(d, {}) if checker_by_doc else {}
            keys = set(cheap_rows) | set(chk_rows)
            for k in keys:
                if k in cheap_rows and k in chk_rows:
                    if norm(cheap_rows[k]["pred"]) != norm(chk_rows[k]["pred"]):
                        esc = True
                        break
                else:
                    esc = True  # one model attempted a field the other did not
                    break
        elif kind == "oracle":
            gold_n = gold_per_doc[d]
            correct_n = sum(1 for r in cheap_rows.values() if r["correct"])
            esc = correct_n < gold_n
        if esc:
            escalated.add(d)
        if kind == "cascade-field" and esc:
            merged = dict(cheap_rows)
            for k, er in exp_rows.items():
                cr = cheap_rows.get(k)
                if cr is None or (cr.get("confidence") if cr.get("confidence") is not None else 0) < T:
                    merged[k] = er
            chosen = merged
        elif esc:
            chosen = exp_rows
        else:
            chosen = cheap_rows
        for k, r in chosen.items():
            final[(d, k)] = r
    return final, escalated


def method_cost(kind, cheap, expensive, escalated, doc_ids, cost, checker=None):
    total = 0.0
    for d in doc_ids:
        total += cost[cheap][d]
        if checker is not None:
            total += cost[checker][d]
        if d in escalated:
            total += cost[expensive][d]
    return total / len(doc_ids)


# ---------------------------------------------------------------------------
# Bootstrap CI for an F1 delta between two methods (resample docs)
# ---------------------------------------------------------------------------
def bootstrap_f1_delta(final_a, final_b, gold_per_doc, gold_stratum_map, doc_ids,
                       n_boot=1000, seed=42):
    import random
    rng = random.Random(seed)
    doc_list = list(doc_ids)
    gold_a = gold_per_doc
    deltas = []
    # Precompute per-doc tp/attempted for each method
    def per_doc(final):
        tp_d, att_d = {}, {}
        for (d, k), r in final.items():
            att_d[d] = att_d.get(d, 0) + 1
            if r["correct"]:
                tp_d[d] = tp_d.get(d, 0) + 1
        return tp_d, att_d
    tp_a, att_a = per_doc(final_a)
    tp_b, att_b = per_doc(final_b)
    ngold_total = sum(gold_a.values())
    for _ in range(n_boot):
        sample = [rng.choice(doc_list) for _ in doc_list]
        tpa = sum(tp_a.get(d, 0) for d in sample)
        ata = sum(att_a.get(d, 0) for d in sample)
        tpb = sum(tp_b.get(d, 0) for d in sample)
        atb = sum(att_b.get(d, 0) for d in sample)
        nga = sum(gold_a[d] for d in sample)
        pa, ra = (tpa / ata if ata else 0.0), (tpa / nga if nga else 0.0)
        pb, rb = (tpb / atb if atb else 0.0), (tpb / nga if nga else 0.0)
        fa = 2 * pa * ra / (pa + ra) if (pa + ra) else 0.0
        fb = 2 * pb * rb / (pb + rb) if (pb + rb) else 0.0
        deltas.append(fa - fb)
    deltas.sort()
    lo = deltas[int(0.025 * n_boot)]
    hi = deltas[int(0.975 * n_boot)]
    return lo, hi


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(BASE, "results"))
    ap.add_argument("--no-bootstrap", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    all_results = {"meta": {"thresholds": THRESHOLDS, "max_chars": MAX_CHARS,
                            "prices_per_token": {m: list(PRICE_PER_TOKEN[m]) for m in PRICE_PER_TOKEN}},
                   "datasets": {}}

    for dataset in ("cuad", "kleister", "extractbench"):
        print(f"\n===== {dataset} =====")
        docs = LOADERS[dataset]()
        doc_ids = [d["doc_id"] for d in docs]
        gold_per_doc = {d["doc_id"]: len(d["gold"]) for d in docs}
        ngold = sum(gold_per_doc.values())
        print(f"loaded docs={len(docs)} gold={ngold} (expected {DATASETS[dataset]['ndocs']} docs / {DATASETS[dataset]['ngold']} gold)")
        assert len(docs) == DATASETS[dataset]["ndocs"], "doc count mismatch"
        assert ngold == DATASETS[dataset]["ngold"], "gold count mismatch"
        gold_stratum_map = {}
        for d in docs:
            for k, v in d["gold"]:
                gold_stratum_map[(d["doc_id"], k)] = gold_stratum(d, k, v)

        rows_by_model = {}
        for m in DATASET_MODELS[dataset]:
            rows_by_model[m] = load_rows(dataset, m)

        # ---- Validation gate: raw-row counting, exactly like the original analyzers
        print("--- validation gate (raw rows, no dedup) ---")
        gate_ok = True
        for m in DATASET_MODELS[dataset]:
            rows = rows_by_model[m]
            tp = sum(1 for r in rows if r["correct"])
            npr = len(rows)
            p = tp / npr if npr else 0.0
            rc = tp / ngold if ngold else 0.0
            f1 = 2 * p * rc / (p + rc) if (p + rc) else 0.0
            corr = Counter(r["doc"] for r in rows if r["correct"])
            stp = sum(1 for d in doc_ids if corr.get(d, 0) == gold_per_doc[d])
            exp_f1 = EXPECTED_F1[dataset][m]
            ok = round(f1, 3) == exp_f1 and stp == EXPECTED_STP[dataset]
            gate_ok &= ok
            print(f"  {m:7s} F1={f1:.3f} (expected {exp_f1:.3f}) STP={stp}/{len(doc_ids)} {'OK' if ok else 'MISMATCH'}")
        if not gate_ok:
            print("VALIDATION GATE FAILED — stopping before any routing number.")
            sys.exit(3)
        print("validation gate PASSED")

        # ---- Stratum consistency check: row stratum vs recomputed gold stratum
        mism = 0
        tot = 0
        for m in DATASET_MODELS[dataset]:
            for r in rows_by_model[m]:
                gs = gold_stratum_map.get((r["doc"], r["key"]))
                if gs is not None:
                    tot += 1
                    if gs != r["stratum"]:
                        mism += 1
        print(f"stratum check: {mism}/{tot} attempted rows disagree with recomputed gold stratum")

        # ---- Dedupe (first row per doc,key) for routing
        pred_by_model = {m: dedupe_first(rows_by_model[m]) for m in DATASET_MODELS[dataset]}
        by_doc = {}
        for m in DATASET_MODELS[dataset]:
            d = defaultdict(dict)
            for (doc, key), r in pred_by_model[m].items():
                d[doc][key] = r
            by_doc[m] = dict(d)

        # ---- Cost model
        cost, cost_diag = estimate_costs(dataset, docs, rows_by_model)
        print("--- cost model ($/doc, token reconstruction) ---")
        for m in DATASET_MODELS[dataset]:
            d = cost_diag[m]
            print(f"  {m:7s} ${d['cost_per_doc']:.5f}/doc  (in {d['in_tok_per_doc']:.0f} tok, out {d['out_tok_per_doc']:.0f} tok)")

        ds_out = {"baselines": {}, "cascade_doc": {}, "cascade_field": {},
                  "crosscheck": {}, "oracle": {}, "cost_diag": cost_diag,
                  "pareto": [], "spend_to_99pct": {}}
        all_results["datasets"][dataset] = ds_out

        # ---- Baselines (deduped)
        print("--- baselines (deduped) ---")
        base_final = {}
        for m in DATASET_MODELS[dataset]:
            sc = score_predictions(pred_by_model[m], gold_per_doc, gold_stratum_map, doc_ids)
            base_final[m] = pred_by_model[m]
            cpd = cost_diag[m]["cost_per_doc"]
            ds_out["baselines"][m] = {"f1": sc["f1"], "p": sc["p"], "r": sc["r"],
                                      "stp": sc["stp"], "cost_per_doc": cpd,
                                      "by_stratum": sc["by_stratum"]}
            print(f"  {m:7s} F1={sc['f1']:.3f} P={sc['p']:.3f} R={sc['r']:.3f} STP={sc['stp']} ${cpd:.5f}/doc")

        # ---- Cascade (doc-level + field-level merge), all pairs x thresholds
        print("--- cascade ---")
        for cheap in CHEAP:
            if cheap not in DATASET_MODELS[dataset]:
                continue
            for exp in EXPENSIVE:
                if exp not in DATASET_MODELS[dataset]:
                    continue
                pair = f"{cheap}->{exp}"
                ds_out["cascade_doc"][pair] = {}
                ds_out["cascade_field"][pair] = {}
                for T in THRESHOLDS:
                    for kind, store in (("cascade-doc", "cascade_doc"), ("cascade-field", "cascade_field")):
                        final, esc = apply_method(kind, cheap, exp, T, docs, gold_per_doc,
                                                  gold_stratum_map, doc_ids,
                                                  by_doc[cheap], by_doc[exp])
                        sc = score_predictions(final, gold_per_doc, gold_stratum_map, doc_ids)
                        cpd = method_cost(kind, cheap, exp, esc, doc_ids, cost)
                        ds_out[store][pair][str(T)] = {
                            "f1": sc["f1"], "p": sc["p"], "r": sc["r"], "stp": sc["stp"],
                            "esc_rate": len(esc) / len(doc_ids), "n_esc": len(esc),
                            "cost_per_doc": cpd, "by_stratum": sc["by_stratum"]}
                # spend to reach 99% of this expensive model's F1 (doc-level cascade)
                exp_f1 = ds_out["baselines"][exp]["f1"]
                target = 0.99 * exp_f1
                reached = None
                for T in THRESHOLDS:
                    row = ds_out["cascade_doc"][pair][str(T)]
                    if row["f1"] >= target:
                        reached = {"T": T, "f1": row["f1"], "cost_per_doc": row["cost_per_doc"],
                                   "esc_rate": row["esc_rate"]}
                        break
                ds_out["spend_to_99pct"][pair] = {"target_f1": target, "reached": reached}

        # ---- Two-cheap cross-check (haiku primary)
        print("--- cross-check (primary=haiku) ---")
        for checker in ("mini", "flash", "qwen"):
            if checker not in DATASET_MODELS[dataset]:
                continue
            for exp in EXPENSIVE:
                if exp not in DATASET_MODELS[dataset]:
                    continue
                triple = f"haiku+{checker}->{exp}"
                final, esc = apply_method("crosscheck", "haiku", exp, None, docs,
                                          gold_per_doc, gold_stratum_map, doc_ids,
                                          by_doc["haiku"], by_doc[exp],
                                          checker_by_doc=by_doc[checker])
                sc = score_predictions(final, gold_per_doc, gold_stratum_map, doc_ids)
                cpd = method_cost("crosscheck", "haiku", exp, esc, doc_ids, cost, checker=checker)
                ds_out["crosscheck"][triple] = {
                    "f1": sc["f1"], "p": sc["p"], "r": sc["r"], "stp": sc["stp"],
                    "esc_rate": len(esc) / len(doc_ids), "n_esc": len(esc),
                    "cost_per_doc": cpd, "by_stratum": sc["by_stratum"]}
                print(f"  {triple:22s} F1={sc['f1']:.3f} STP={sc['stp']} esc={len(esc)/len(doc_ids):.2f} ${cpd:.5f}/doc")

        # ---- Oracle
        print("--- oracle ---")
        for cheap in CHEAP:
            if cheap not in DATASET_MODELS[dataset]:
                continue
            for exp in EXPENSIVE:
                if exp not in DATASET_MODELS[dataset]:
                    continue
                pair = f"{cheap}->{exp}"
                final, esc = apply_method("oracle", cheap, exp, None, docs,
                                          gold_per_doc, gold_stratum_map, doc_ids,
                                          by_doc[cheap], by_doc[exp])
                sc = score_predictions(final, gold_per_doc, gold_stratum_map, doc_ids)
                cpd = method_cost("oracle", cheap, exp, esc, doc_ids, cost)
                ds_out["oracle"][pair] = {
                    "f1": sc["f1"], "p": sc["p"], "r": sc["r"], "stp": sc["stp"],
                    "esc_rate": len(esc) / len(doc_ids), "n_esc": len(esc),
                    "cost_per_doc": cpd, "by_stratum": sc["by_stratum"]}
                print(f"  {pair:16s} F1={sc['f1']:.3f} STP={sc['stp']} esc={len(esc)/len(doc_ids):.2f} ${cpd:.5f}/doc")

        # ---- Pareto frontier over all computed points (cost, F1)
        points = []
        for m, b in ds_out["baselines"].items():
            points.append((f"always-{m}", b["cost_per_doc"], b["f1"]))
        for pair, rows in ds_out["cascade_doc"].items():
            for T, r in rows.items():
                points.append((f"cascade {pair} T={T}", r["cost_per_doc"], r["f1"]))
        for pair, rows in ds_out["cascade_field"].items():
            for T, r in rows.items():
                points.append((f"cascade-field {pair} T={T}", r["cost_per_doc"], r["f1"]))
        for t, r in ds_out["crosscheck"].items():
            points.append((f"crosscheck {t}", r["cost_per_doc"], r["f1"]))
        for t, r in ds_out["oracle"].items():
            points.append((f"oracle {t}", r["cost_per_doc"], r["f1"]))
        pareto = []
        for name, c, f in points:
            dominated = any((c2 <= c and f2 >= f and (c2 < c or f2 > f)) for _, c2, f2 in points)
            if not dominated:
                pareto.append({"method": name, "cost_per_doc": c, "f1": f})
        pareto.sort(key=lambda x: x["cost_per_doc"])
        ds_out["pareto"] = pareto
        print("--- Pareto frontier ---")
        for p in pareto:
            print(f"  {p['method']:38s} ${p['cost_per_doc']:.5f}/doc  F1={p['f1']:.3f}")

        # ---- Bootstrap CIs for headline deltas (best cascade vs cheap / vs expensive)
        if not args.no_bootstrap:
            print("--- bootstrap 95% CI (1000 resamples, seed 42) ---")
            ds_out["bootstrap"] = {}
            for cheap in CHEAP:
                if cheap not in DATASET_MODELS[dataset]:
                    continue
                # best cascade-doc point for this cheap (max F1 across pairs/T)
                best = None
                for pair, rows in ds_out["cascade_doc"].items():
                    if not pair.startswith(cheap + "->"):
                        continue
                    for T, r in rows.items():
                        if best is None or r["f1"] > best[0]:
                            best = (r["f1"], pair, int(T))
                if best is None:
                    continue
                _, pair, T = best
                exp = pair.split("->")[1]
                final_c, _ = apply_method("cascade-doc", cheap, exp, T, docs, gold_per_doc,
                                          gold_stratum_map, doc_ids,
                                          by_doc[cheap], by_doc[exp])
                lo, hi = bootstrap_f1_delta(final_c, pred_by_model[cheap], gold_per_doc,
                                            gold_stratum_map, doc_ids)
                lo2, hi2 = bootstrap_f1_delta(final_c, pred_by_model[exp], gold_per_doc,
                                              gold_stratum_map, doc_ids)
                ds_out["bootstrap"][f"best-{pair}-T{T}"] = {
                    "vs_cheap": [lo, hi], "vs_expensive": [lo2, hi2]}
                print(f"  best {pair} T={T}: dF1 vs cheap [{lo:+.3f}, {hi:+.3f}], vs expensive [{lo2:+.3f}, {hi2:+.3f}]")

    out_json = os.path.join(args.out_dir, "rq3_routing_2026-12-10.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(all_results, fh, indent=1)
    print(f"\nwrote {out_json}")
    return all_results


if __name__ == "__main__":
    main()
