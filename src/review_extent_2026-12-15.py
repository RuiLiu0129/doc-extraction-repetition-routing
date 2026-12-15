#!/usr/bin/env python3
"""Extent/granularity review round, offline only ($0, no API).

1. Character coverage vs union of annotated spans (clean367 multi vs
   label-standardised single), containment under exact-match norm().
2. Abstention: attempted share + exact precision/recall, multi vs
   label-standardised single.
3. Enumerate-then-select single-pass comparator per model on clean41
   (main 10-label schema/full-text runs).
4. Length-bin standardised gap with document-bootstrap CI (multi
   restricted to bins with single support, n=361).
5. ExtractBench held-out pre-router (flash->sonnet, flash->gemini;
   RF/LR/TFIDF; 20 splits, 30 calibration docs, same protocol as
   review_latest_routing_2026-12-15.py).

Writes results/review_extent_2026-12-15.json.
Run: .venv/bin/python src/review_extent_2026-12-15.py
"""
import glob, importlib.util, json, os, random, statistics, sys
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE); sys.path.insert(0, os.path.join(BASE, "src"))
spec = importlib.util.spec_from_file_location("ab", "src/run_legAB_2026-12-15.py")
ab = importlib.util.module_from_spec(spec); spec.loader.exec_module(ab)
from step1_multipage_smoke import norm, stratum, count_occurrences

def r4(x): return round(float(x), 4)

docs = ab.load_all(); gold = {}; strat = {}; allans = {}
for d in docs:
    for lab, val in d["gold"]:
        k = (d["doc_id"], lab); gold[k] = val
        allans[k] = d["all_answers"].get(lab, [val])
        strat[k] = stratum(count_occurrences(val, d["text"]),
                           len({norm(v) for v in allans[k]}), len(allans[k]))

def load(path):
    rows = {}
    for fn in sorted(glob.glob(path.replace(".jsonl", "*.jsonl"))):
        for line in open(fn):
            if line.strip():
                r = json.loads(line); rows.setdefault((r["doc"], r["key"]), r)
    return rows

CHEAP = ["qwen", "mini", "flash", "haiku"]
predA = {m: load(f"results/legA_fulllabel_{m}.jsonl") for m in CHEAP}
MAIN_FILES = {"qwen": "openrouter_qwen_qwen3-235b-a22b-2507",
              "mini": "openrouter_openai_gpt-5-mini",
              "flash": "openrouter_google_gemini-3-flash-preview",
              "haiku": "openrouter_anthropic_claude-haiku-4.5",
              "sonnet": "openrouter_anthropic_claude-sonnet-4.5"}
predMain = {}
for m, pre in MAIN_FILES.items():
    rows = {}
    for line in open(f"results/{pre}_test102_fulltext_schema.jsonl"):
        if line.strip():
            r = json.loads(line); rows.setdefault((r["doc"], r["key"]), r)
    predMain[m] = rows

def pred_of(pred, k):
    r = pred.get(k)
    if r is None or not str(r.get("pred", "")).strip(): return None
    return str(r["pred"])

allk = list(gold)
multi = [k for k in allk if strat[k] == "repeated-conflicting"
         and k[1] not in ("Parties", "Effective Date")]
single_all = [k for k in allk if strat[k] == "single"]
clean_labels = sorted({k[1] for k in multi})
multi_by_lab = {lab: [k for k in multi if k[1] == lab] for lab in clean_labels}
single_by_lab = {lab: [k for k in single_all if k[1] == lab] for lab in clean_labels}
both_labels = [lab for lab in clean_labels if single_by_lab[lab]]
multi_both = [k for lab in both_labels for k in multi_by_lab[lab]]
single_both = [k for lab in both_labels for k in single_by_lab[lab]]
legB_keys = [k for k in allk if strat[k] == "repeated-conflicting" and k[1] in
             ("Notice Period To Terminate Renewal", "Expiration Date",
              "Minimum Commitment", "Governing Law", "Termination For Convenience")]
assert len(multi) == 367 and len(multi_both) == 366 and len(legB_keys) == 41
assert len(single_both) == 507, len(single_both)

def counts(pred, keys):
    tp = att = 0
    for k in keys:
        p = pred_of(pred, k)
        if p is None: continue
        att += 1; tp += any(norm(p) == norm(c) for c in allans[k])
    return tp, att, len(keys)

out = {"meta": {"date": "2026-12-15", "api_calls": 0,
                "sizes": {"multi_clean367": 367, "multi_both_labels": 366,
                          "single_both_labels": len(single_both),
                          "both_labels": len(both_labels),
                          "excluded_label": [l for l in clean_labels
                                             if l not in both_labels],
                          "clean41": 41}}}

# ---------- 1. character coverage vs union of annotated spans ----------
def distinct_norm_spans(k):
    seen, out_ = set(), []
    for v in allans[k]:
        nv = norm(v)
        if nv and nv not in seen: seen.add(nv); out_.append(nv)
    return out_

def union_len(spans):
    # drop spans contained in another distinct span (fragment annotation);
    # remaining spans summed (partial overlaps, if any, double-counted --
    # conservative for recall denominator)
    keep = [s for s in spans if not any(s != t and s in t for t in spans)]
    return sum(len(s) for s in keep), keep

def coverage_field(pred, k):
    """(pred_chars, covered_pred_chars, union_gold_chars, covered_gold_chars)
    under norm(); attempted only. Covered pred chars = union of occurrence
    intervals in pred of annotated spans fully contained in pred; if pred
    sits inside an annotated span, all pred chars count covered and
    len(pred) gold chars count covered (capped at union length)."""
    p = pred_of(pred, k)
    if p is None: return None
    np_ = norm(p); spans = distinct_norm_spans(k)
    ulen, _ = union_len(spans)
    intervals = []
    covered_gold = 0
    for s in spans:
        i = np_.find(s)
        if i >= 0:
            intervals.append((i, i + len(s))); covered_gold += len(s)
    # spans contained in other spans were counted in covered_gold only via
    # their own length; cap at union length to avoid fragment double count
    covered_gold = min(covered_gold, ulen)
    if not intervals and any(np_ and np_ in s for s in spans):
        intervals = [(0, len(np_))]
        covered_gold = max(covered_gold, min(len(np_), ulen))
    intervals.sort(); covered_pred = 0; cur_s = cur_e = None
    for s, e in intervals:
        if cur_e is None or s > cur_e:
            if cur_e is not None: covered_pred += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None: covered_pred += cur_e - cur_s
    return len(np_), covered_pred, ulen, covered_gold

def coverage_agg(pred, keys):
    pc = cp = ug = cg = att = 0
    ug_all = 0
    for k in keys:
        ulen, _ = union_len(distinct_norm_spans(k)); ug_all += ulen
        c = coverage_field(pred, k)
        if c is None: continue
        att += 1; pc += c[0]; cp += c[1]; ug += c[2]; cg += c[3]
    return {"attempted": att, "n_gold": len(keys),
            "pred_chars": pc, "covered_pred_chars": cp,
            "union_gold_chars_attempted": ug, "union_gold_chars_all": ug_all,
            "covered_gold_chars": cg,
            "char_precision": r4(cp / pc) if pc else 0,
            "char_recall_attempted": r4(cg / ug) if ug else 0,
            "char_recall_all_gold": r4(cg / ug_all) if ug_all else 0}

cov = {"definition": "Character coverage under exact-match norm() (lowercase; "
       "$, commas, whitespace normalised). Gold denominator = union length of "
       "distinct annotated spans (spans contained in another distinct span "
       "dropped as fragments; partial overlaps summed). Covered gold chars = "
       "annotated spans fully contained in the prediction (capped at union "
       "length), or prediction length when prediction sits inside an "
       "annotated span. Covered pred chars = union of occurrence intervals "
       "of contained annotated spans in the prediction. Partial-overlap "
       "credit beyond containment: none (conservative). Single comparator "
       "label-standardised to multi label distribution (pseudo-counts).",
       "models": {}}
for m in CHEAP:
    entry = {"multi_clean367": coverage_agg(predA[m], multi),
             "multi_both366": coverage_agg(predA[m], multi_both),
             "single_both507": coverage_agg(predA[m], single_both)}
    # label-standardised single: scale per-label char sums by W_l/gold_l
    pc = cp = ug = cg = att = 0.0
    for lab in both_labels:
        a = coverage_agg(predA[m], single_by_lab[lab])
        w = len(multi_by_lab[lab]) / len(single_by_lab[lab])
        pc += w * a["pred_chars"]; cp += w * a["covered_pred_chars"]
        ug += w * a["union_gold_chars_all"]; cg += w * a["covered_gold_chars"]
        att += w * a["attempted"]
    entry["single_label_standardised"] = {
        "attempted_pseudo": r4(att), "gold_pseudo": 366,
        "char_precision": r4(cp / pc) if pc else 0,
        "char_recall_all_gold": r4(cg / ug) if ug else 0}
    cov["models"][m] = entry
    print("coverage", m, "multi P/R", entry["multi_clean367"]["char_precision"],
          entry["multi_clean367"]["char_recall_all_gold"],
          "| std-single P/R", entry["single_label_standardised"]["char_precision"],
          entry["single_label_standardised"]["char_recall_all_gold"])
out["coverage"] = cov

# ---------- 2. abstention + precision/recall ----------
W = {lab: len(multi_by_lab[lab]) for lab in both_labels}
abs_out = {"definition": "Attempted = non-empty prediction returned for the "
           "field. Exact set-valued precision = TP/attempted, recall = "
           "TP/gold. Standardised single pseudo-counts scaled per label to "
           "the multi label distribution (gold pseudo = 366).", "models": {}}
for m in CHEAP:
    def pr(tp, att, g):
        return {"tp": tp, "attempted": att, "n_gold": g,
                "attempted_share": r4(att / g) if g else 0,
                "precision": r4(tp / att) if att else 0,
                "recall": r4(tp / g) if g else 0,
                "f1": r4(2 * tp / (att + g)) if att + g else 0}
    tp_s = att_s = 0.0
    for lab in both_labels:
        tp, att, g = counts(predA[m], single_by_lab[lab])
        tp_s += W[lab] * tp / g; att_s += W[lab] * att / g
    entry = {"multi_clean367": pr(*counts(predA[m], multi)),
             "multi_both366": pr(*counts(predA[m], multi_both)),
             "single_both507": pr(*counts(predA[m], single_both)),
             "single_label_standardised": {
                 "tp_pseudo": r4(tp_s), "attempted_pseudo": r4(att_s),
                 "gold_pseudo": 366, "attempted_share": r4(att_s / 366),
                 "precision": r4(tp_s / att_s) if att_s else 0,
                 "recall": r4(tp_s / 366),
                 "f1": r4(2 * tp_s / (att_s + 366))}}
    abs_out["models"][m] = entry
    print("abstention", m, "multi att/P/R",
          entry["multi_clean367"]["attempted_share"],
          entry["multi_clean367"]["precision"], entry["multi_clean367"]["recall"],
          "| std-single", entry["single_label_standardised"]["attempted_share"],
          entry["single_label_standardised"]["precision"],
          entry["single_label_standardised"]["recall"])
pooled_att = sum(abs_out["models"][m]["multi_clean367"]["attempted"] for m in CHEAP)
abs_out["pooled_multi_attempted"] = f"{pooled_att}/{4*367}"
out["abstention"] = abs_out

# ---------- 3. enumerate single-pass comparator on clean41 ----------
enum_out = {"definition": "Single-pass = main 10-label schema/full-text run, "
            "set-valued exact on the same clean41 fields as leg B. "
            "Enumerate-then-select from review_latest_offline W3b.",
            "models": {}}
ref = json.load(open("results/review_latest_offline_2026-12-15.json"))
for m in CHEAP + ["sonnet"]:
    tp, att, g = counts(predMain[m], legB_keys)
    e = ref["W3b_legB_setvalued"]["models"][m]
    enum_out["models"][m] = {
        "single_pass": {"tp": tp, "attempted": att, "n_gold": g,
                        "f1": r4(2 * tp / (att + g))},
        "enumerate_then_select": {"tp": e["set_exact"]["tp"],
                                  "attempted": e["attempted"], "n_gold": g,
                                  "f1": e["set_exact"]["f1"]}}
    print("enum41", m, "single-pass", tp, att, enum_out["models"][m]["single_pass"]["f1"],
          "| enum", e["set_exact"]["tp"], e["attempted"], e["set_exact"]["f1"])
out["enumerate_clean41"] = enum_out

# ---------- 4. length-bin gap with CI ----------
BINS = [(0, 30), (31, 100), (101, 250), (251, 10**9)]
def bin_of(k):
    n = len(str(gold[k]))
    return next(f"{lo}-{hi if hi < 10**9 else '+'}" for lo, hi in BINS if lo <= n <= hi)
bin_names = [f"{lo}-{hi if hi < 10**9 else '+'}" for lo, hi in BINS]
multi_bin = {b: [k for k in multi_both if bin_of(k) == b] for b in bin_names}
single_bin = {b: [k for k in single_both if bin_of(k) == b] for b in bin_names}
supported = [b for b in bin_names if single_bin[b] and multi_bin[b]]
multi_sup = [k for b in supported for k in multi_bin[b]]
binW = {b: len(multi_bin[b]) for b in supported}
lb = {"definition": "Gold length = first annotated span chars. Single "
      "bin-standardised to multi bin distribution over bins with single "
      "support; multi restricted to same bins. Paired document bootstrap, "
      "10000 reps, seed 20261215 per model, percentile CI.",
      "bin_n_multi": {b: len(multi_bin[b]) for b in bin_names},
      "bin_n_single": {b: len(single_bin[b]) for b in bin_names},
      "supported_bins": supported, "multi_supported_n": len(multi_sup),
      "models": {}}
for m in CHEAP:
    def bin_std(per_bin):
        labs = [b for b in supported if per_bin[b][2] > 0]
        wsum = sum(binW[b] for b in labs); tot = sum(binW.values())
        tp = sum(binW[b] * per_bin[b][0] / per_bin[b][2] for b in labs)
        att = sum(binW[b] * per_bin[b][1] / per_bin[b][2] for b in labs)
        return tp * tot / wsum, att * tot / wsum, float(tot)
    per_bin_s = {b: counts(predA[m], single_bin[b]) for b in supported}
    tp_s, att_s, g_s = bin_std(per_bin_s)
    tp_m, att_m, g_m = counts(predA[m], multi_sup)
    f1_s = 2 * tp_s / (att_s + g_s); f1_m = 2 * tp_m / (att_m + g_m)
    keys_by_doc = defaultdict(lambda: {"multi": [], "single": []})
    for k in multi_sup: keys_by_doc[k[0]]["multi"].append(k)
    for b in supported:
        for k in single_bin[b]: keys_by_doc[k[0]]["single"].append(k)
    doclist = sorted(keys_by_doc)
    doc_single, doc_multi = {}, {}
    for d in doclist:
        by = defaultdict(lambda: [0, 0, 0])
        for k in keys_by_doc[d]["single"]:
            by[bin_of(k)][2] += 1
            p = pred_of(predA[m], k)
            if p is not None:
                by[bin_of(k)][1] += 1
                by[bin_of(k)][0] += any(norm(p) == norm(c) for c in allans[k])
        doc_single[d] = dict(by)
        doc_multi[d] = counts(predA[m], keys_by_doc[d]["multi"])
    rng = random.Random(20261215); gaps = []
    for _ in range(10000):
        agg = {b: [0, 0, 0] for b in supported}; mtp = matt = mg = 0
        for _ in doclist:
            d = doclist[rng.randrange(len(doclist))]
            t, a, g = doc_multi[d]; mtp += t; matt += a; mg += g
            for b, (t, a, g) in doc_single[d].items():
                agg[b][0] += t; agg[b][1] += a; agg[b][2] += g
        stp, satt, sg = bin_std({b: tuple(v) for b, v in agg.items()})
        gaps.append(2 * stp / (satt + sg) - (2 * mtp / (matt + mg) if matt + mg else 0))
    gaps.sort()
    lb["models"][m] = {"bin_standardised_single_f1": r4(f1_s),
                       "multi_supported_f1": r4(f1_m),
                       "gap": r4(f1_s - f1_m),
                       "gap_ci95": [r4(gaps[250]), r4(gaps[9750])]}
    print("lenbin", m, lb["models"][m])
out["length_bins"] = lb

json.dump(out, open("results/review_extent_2026-12-15.json", "w"), indent=1)
print("wrote results/review_extent_2026-12-15.json (EB pre-router separate)")
