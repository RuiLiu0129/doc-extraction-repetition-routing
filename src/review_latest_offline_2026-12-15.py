#!/usr/bin/env python3
"""Latest-review offline analyses (2026-12-15). $0, no API, no tex edits.

W1 label-standardised single-vs-multi (clean367) gap + length bins + error
taxonomy; W2 audit367 programmatic classification + deterministic 60-field
manual spot read (single annotator = this AI agent, NOT human, no second
annotator/agreement); W3b Leg B enumerate-then-select set-valued rescore
(clean41, 5 models); W3c prompt-rule vs gold-length audit (all test labels);
W3e approximate snapping recovery (clean367 cheap-4).

Conventions copied from analyze_legA_setvalued_2026-12-15.py /
analyze_legAB_2026-12-15.py / reviewW_offline_2026-12-15.py:
gold/strata via run_legAB.load_all + step1 stratum/count_occurrences;
pred loading = sorted glob legX_{model}*.jsonl, first row per (doc,key)
wins (merges _s1/_s2/_s3 supplements); norm from step1_multipage_smoke;
norm2 verbatim from reviewW; micro F1 = 2TP/(attempted+gold);
attempted = non-empty pred; missing docs count in gold, not attempted.
Sanity gate vs legA_setvalued + legAB JSONs aborts before writing.

Writes results/review_latest_offline_2026-12-15.json and
results/audit367_labels_2026-12-15.json."""
import glob, importlib.util, json, os, random, re, statistics, sys, unicodedata
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE); sys.path.insert(0, os.path.join(BASE, "src"))
spec = importlib.util.spec_from_file_location("ab", "src/run_legAB_2026-12-15.py")
ab = importlib.util.module_from_spec(spec); spec.loader.exec_module(ab)
from step1_multipage_smoke import norm, stratum, count_occurrences
from schema_prompt import CUAD_SCHEMA

def norm2(s):  # verbatim from reviewW_offline_2026-12-15.py
    t = unicodedata.normalize("NFKC", str(s)).lower()
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = re.sub(r"^\s*(section|article|clause|§)?\s*\d+(\.\d+)*[.):\-]?\s+", "", t)
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()

def toks(s): return re.findall(r"[a-z0-9]+", str(s).lower())
def tokset(s): return set(toks(s))
def jac(a, b):
    A, B = tokset(a), tokset(b); return len(A & B) / len(A | B) if A and B else 0.0
def token_f1(a, b):
    A, B = Counter(toks(a)), Counter(toks(b))
    if not A or not B: return 0.0
    i = sum((A & B).values()); p, r = i / sum(A.values()), i / sum(B.values())
    return 2 * p * r / (p + r) if p + r else 0.0
def r4(x): return round(x, 4)

docs = ab.load_all(); gold = {}; strat = {}; allans = {}; doctext = {}
for d in docs:
    doctext[d["doc_id"]] = d["text"]
    for lab, val in d["gold"]:
        k = (d["doc_id"], lab); gold[k] = val
        allans[k] = d["all_answers"].get(lab, [val])
        strat[k] = stratum(count_occurrences(val, d["text"]),
                           len({norm(v) for v in allans[k]}), len(allans[k]))

def load(path):
    rows, files = {}, sorted(glob.glob(path.replace(".jsonl", "*.jsonl")))
    for fn in files:
        for line in open(fn):
            if line.strip():
                r = json.loads(line); rows.setdefault((r["doc"], r["key"]), r)
    return rows, files

CHEAP = ["qwen", "mini", "flash", "haiku"]
predA, filesA = {}, {}
for m in CHEAP: predA[m], filesA[m] = load(f"results/legA_fulllabel_{m}.jsonl")
predB, filesB = {}, {}
for m in CHEAP + ["sonnet"]: predB[m], filesB[m] = load(f"results/legB_enumselect_{m}.jsonl")

def pred_of(pred, k):
    r = pred.get(k)
    if r is None or not str(r.get("pred", "")).strip(): return None
    return str(r["pred"])

def counts(pred, keys):
    """(set_exact_tp, attempted, gold)"""
    tp = att = 0
    for k in keys:
        p = pred_of(pred, k)
        if p is None: continue
        att += 1; tp += any(norm(p) == norm(c) for c in allans[k])
    return tp, att, len(keys)

def prf(tp, att, g):
    return {"tp": tp, "attempted": att, "n_gold": g,
            "exact_rate_per_gold": r4(tp / g) if g else 0.0,
            "precision": r4(tp / att) if att else 0.0,
            "f1": r4(2 * tp / (att + g)) if att + g else 0.0}

allk = list(gold)
multi = [k for k in allk if strat[k] == "repeated-conflicting"
         and k[1] not in ("Parties", "Effective Date")]          # clean367
single_all = [k for k in allk if strat[k] == "single"]
clean_labels = sorted({k[1] for k in multi})
single_same = [k for k in single_all if k[1] in clean_labels]
legB_keys = [k for k in allk if strat[k] == "repeated-conflicting" and k[1] in
             ("Notice Period To Terminate Renewal", "Expiration Date",
              "Minimum Commitment", "Governing Law", "Termination For Convenience")]

# ---------------- sanity gate vs existing JSONs ----------------
refS = json.load(open("results/legA_setvalued_2026-12-15.json"))
refAB = json.load(open("results/legAB_analyses_2026-12-15.json"))
refW = json.load(open("results/reviewW_offline_2026-12-15.json"))
problems = []
if len(multi) != 367 or len(single_same) != 507 or len(legB_keys) != 41:
    problems.append(f"sizes multi={len(multi)} single_same={len(single_same)} legB={len(legB_keys)}")
for m in CHEAP:
    for name, keys in (("conflicting_clean_excl_parties_effdate", multi),
                       ("single_same_clean_labels", single_same)):
        tp, att, g = counts(predA[m], keys)
        want = refS["models"][m]["subsets"][name]
        if att != want["attempted"] or tp != want["set_exact"]["tp"] \
           or abs(2 * tp / (att + g) - want["set_exact"]["f1"]) > 5e-5:
            problems.append(f"legA {m}/{name} tp={tp} att={att} vs setvalued {want['set_exact']} att={want['attempted']}")
for m in CHEAP + ["sonnet"]:
    tp_first = tp_ov = att = cand_first = 0
    for k in legB_keys:
        r = predB[m].get(k)
        cands = (r or {}).get("candidates", [])
        cand_first += any(norm(c) == norm(gold[k]) for c in cands)
        p = pred_of(predB[m], k)
        if p is None: continue
        att += 1; tp_first += norm(p) == norm(gold[k])
        tp_ov += any(jac(p, c) >= 0.5 for c in allans[k])
    want = refAB["legB"]["models"][m]
    if att != want["attempted"] or tp_first != want["exact_tp"] or tp_ov != want["overlap_tp"] \
       or cand_first != want["candidate_exact_gold"]:
        problems.append(f"legB {m} att={att} first={tp_first} ov={tp_ov} candfirst={cand_first} vs legAB {want}")
if problems:
    print("SANITY CHECK FAILED:"); [print(" -", p) for p in problems]; raise SystemExit(1)
print("sanity OK: sizes 367/507/41; legA set-exact tp/att/F1 reproduce legA_setvalued; "
      "legB att/first/overlap/candidate-first reproduce legAB")

out = {"meta": {"date": "2026-12-15", "api_calls": 0,
                "files_legA": filesA, "files_legB": filesB,
                "sanity": "subset sizes + legA clean367/single-same set-exact TP/att/F1 vs "
                          "legA_setvalued_2026-12-15.json; legB att/first-exact/overlap/"
                          "candidate-first-gold vs legAB_analyses_2026-12-15.json; all exact"}}

# ================= W1 label-standardised gap =================
# Labels present in BOTH multi (clean367) and single. Source Code Escrow has
# multi n=1, single n=0 -> excluded from standardisation; multi comparator is
# restricted to the same intersection labels (n=366) for like-for-like, with
# full clean367 also reported.
multi_by_lab = {lab: [k for k in multi if k[1] == lab] for lab in clean_labels}
single_by_lab = {lab: [k for k in single_all if k[1] == lab] for lab in clean_labels}
both_labels = [lab for lab in clean_labels if single_by_lab[lab]]
excluded_labels = [lab for lab in clean_labels if not single_by_lab[lab]]
multi_both = [k for lab in both_labels for k in multi_by_lab[lab]]
W = {lab: len(multi_by_lab[lab]) for lab in both_labels}   # target weights (multi label counts)
N_W = sum(W.values())

def standardised_single(per_lab_counts):
    """per_lab_counts: lab -> (tp, att, gold) for single. Pseudo-counts scaled
    to multi total: TP* = sum_l W_l * tp_l/gold_l, att* likewise, gold* = N_W.
    Labels with gold_l=0 (bootstrap only) dropped, weights renormalised."""
    labs = [lab for lab in both_labels if per_lab_counts[lab][2] > 0]
    wsum = sum(W[lab] for lab in labs)
    tp = sum(W[lab] * per_lab_counts[lab][0] / per_lab_counts[lab][2] for lab in labs)
    att = sum(W[lab] * per_lab_counts[lab][1] / per_lab_counts[lab][2] for lab in labs)
    scale = N_W / wsum
    return tp * scale, att * scale, float(N_W), len(labs)

w1 = {"definition": "Direct standardisation of the single stratum to the clean367(multi) "
        "label distribution over labels present in both groups. Per label l, single "
        "set-exact TP/attempted scaled by W_l/gold_single_l with W_l = multi count of l; "
        "pseudo-gold = sum W_l. F1* = 2TP*/(att*+gold*); exact rate = TP*/gold*. "
        "Multi comparator restricted to same labels. Bootstrap: paired document resample "
        "(docs containing multi-both or single-both-label keys), 10000 reps, fresh "
        "random.Random(20261215) per model, percentile CI sorted idx 250/9750; target "
        "weights W fixed at original multi counts; single labels absent in a resample "
        "dropped with weights renormalised (count of such reps reported).",
      "labels_both_n": len(both_labels), "labels_excluded_no_single": excluded_labels,
      "multi_both_n": len(multi_both), "multi_full_n": len(multi),
      "per_label_n": {lab: {"multi": len(multi_by_lab[lab]),
                            "single": len(single_by_lab[lab])} for lab in clean_labels},
      "models": {}}
for m in CHEAP:
    per_lab_s = {lab: counts(predA[m], single_by_lab[lab]) for lab in both_labels}
    per_lab_m = {lab: counts(predA[m], multi_by_lab[lab]) for lab in both_labels}
    tp_s, att_s, g_s, _ = standardised_single(per_lab_s)
    tp_m, att_m, g_m = counts(predA[m], multi_both)
    tp_mf, att_mf, g_mf = counts(predA[m], multi)
    tp_u, att_u, g_u = counts(predA[m], single_same)
    std = {"tp_pseudo": r4(tp_s), "att_pseudo": r4(att_s), "gold_pseudo": g_s,
           "exact_rate_per_gold": r4(tp_s / g_s), "f1": r4(2 * tp_s / (att_s + g_s))}
    mult = prf(tp_m, att_m, g_m)
    # paired doc bootstrap
    keys_by_doc = defaultdict(lambda: {"multi": [], "single": []})
    for k in multi_both: keys_by_doc[k[0]]["multi"].append(k)
    for lab in both_labels:
        for k in single_by_lab[lab]: keys_by_doc[k[0]]["single"].append(k)
    doclist = sorted(keys_by_doc)
    # precompute per-doc per-label single counts and per-doc multi counts
    doc_single = {}; doc_multi = {}
    for d in doclist:
        by = defaultdict(lambda: [0, 0, 0])
        for k in keys_by_doc[d]["single"]:
            by[k[1]][2] += 1
            p = pred_of(predA[m], k)
            if p is not None:
                by[k[1]][1] += 1; by[k[1]][0] += any(norm(p) == norm(c) for c in allans[k])
        doc_single[d] = dict(by)
        doc_multi[d] = counts(predA[m], keys_by_doc[d]["multi"])
    rng = random.Random(20261215); gap_f1 = []; gap_rate = []; dropped_reps = 0
    for _ in range(10000):
        sample = [doclist[rng.randrange(len(doclist))] for _ in doclist]
        agg = {lab: [0, 0, 0] for lab in both_labels}
        mtp = matt = mg = 0
        for d in sample:
            t, a, g = doc_multi[d]; mtp += t; matt += a; mg += g
            for lab, (t, a, g) in doc_single[d].items():
                agg[lab][0] += t; agg[lab][1] += a; agg[lab][2] += g
        stp, satt, sg, nlabs = standardised_single({lab: tuple(v) for lab, v in agg.items()})
        if nlabs < len(both_labels): dropped_reps += 1
        gap_f1.append(2 * stp / (satt + sg) - (2 * mtp / (matt + mg) if matt + mg else 0))
        gap_rate.append(stp / sg - (mtp / mg if mg else 0))
    gap_f1.sort(); gap_rate.sort()
    w1["models"][m] = {
        "standardised_single": std,
        "multi_both_labels": mult,
        "multi_full_clean367": prf(tp_mf, att_mf, g_mf),
        "unstandardised_single_same_labels": prf(tp_u, att_u, g_u),
        "gap_std_single_minus_multi_f1": r4(std["f1"] - mult["f1"]),
        "gap_f1_ci95": [r4(gap_f1[250]), r4(gap_f1[9750])],
        "gap_exact_rate": r4(std["exact_rate_per_gold"] - mult["exact_rate_per_gold"]),
        "gap_exact_rate_ci95": [r4(gap_rate[250]), r4(gap_rate[9750])],
        "bootstrap_docs": len(doclist), "bootstrap_reps_with_dropped_label": dropped_reps,
        "per_label": {lab: {"multi": prf(*per_lab_m[lab]),
                            "single": prf(*per_lab_s[lab])} for lab in both_labels}}
    print("W1", m, "std-single F1", std["f1"], "rate", std["exact_rate_per_gold"],
          "| multi F1", mult["f1"], "rate", mult["exact_rate_per_gold"],
          "| gapF1", w1["models"][m]["gap_std_single_minus_multi_f1"], w1["models"][m]["gap_f1_ci95"],
          "| unstd single F1", w1["models"][m]["unstandardised_single_same_labels"]["f1"])
out["W1_label_standardised"] = w1

# ---- W1 length-bin matched (first-gold char length, reviewW bins) ----
BINS = [(0, 30), (31, 100), (101, 250), (251, 10**9)]
def bin_of(k):
    n = len(str(gold[k]))
    return next(f"{lo}-{hi if hi < 10**9 else '+'}" for lo, hi in BINS if lo <= n <= hi)
lb = {"definition": "Gold length = chars of first annotated span; bins as reviewW "
        "(0-30/31-100/101-250/251+). Both groups restricted to both-labels set "
        "(multi n=366, single same labels). Bin-standardised single: same direct "
        "standardisation as W1 with multi bin counts as weights (point estimate).",
      "bin_n": {}, "models": {}}
for grp, keys in (("multi", multi_both), ("single", [k for lab in both_labels for k in single_by_lab[lab]])):
    lb["bin_n"][grp] = dict(Counter(bin_of(k) for k in keys))
binW = {b: lb["bin_n"]["multi"].get(b, 0) for b in
        [f"{lo}-{hi if hi < 10**9 else '+'}" for lo, hi in BINS]}
for m in CHEAP:
    entry = {"multi": {}, "single": {}}
    per_bin_s = {}
    for grp, keys in (("multi", multi_both),
                      ("single", [k for lab in both_labels for k in single_by_lab[lab]])):
        for b in binW:
            ks = [k for k in keys if bin_of(k) == b]
            entry[grp][b] = prf(*counts(predA[m], ks)) if ks else None
            if grp == "single": per_bin_s[b] = counts(predA[m], ks)
    labs = [b for b in binW if per_bin_s[b][2] > 0 and binW[b] > 0]
    tp = sum(binW[b] * per_bin_s[b][0] / per_bin_s[b][2] for b in labs)
    att = sum(binW[b] * per_bin_s[b][1] / per_bin_s[b][2] for b in labs)
    g = sum(binW[b] for b in labs)
    entry["bin_standardised_single"] = {"tp_pseudo": r4(tp), "att_pseudo": r4(att),
        "gold_pseudo": g, "exact_rate_per_gold": r4(tp / g), "f1": r4(2 * tp / (att + g))}
    entry["gap_bin_std_single_minus_multi_f1"] = r4(
        entry["bin_standardised_single"]["f1"] - w1["models"][m]["multi_both_labels"]["f1"])
    lb["models"][m] = entry
    print("W1-lenbin", m, {b: (entry["multi"][b]["f1"] if entry["multi"][b] else None,
                               entry["single"][b]["f1"] if entry["single"][b] else None) for b in binW},
          "bin-std single F1", entry["bin_standardised_single"]["f1"])
out["W1_length_bins"] = lb

# ---- W1 multi error taxonomy (attempted preds, clean367) ----
def taxonomy(pred, keys):
    cats = Counter()
    for k in keys:
        p = pred_of(pred, k)
        if p is None: continue
        np_ = norm(p)
        distinct = []
        seen = set()
        for c in allans[k]:
            if norm(c) not in seen: seen.add(norm(c)); distinct.append(c)
        nd = [norm(c) for c in distinct]
        if np_ in nd: cats["exact_set"] += 1
        elif sum(1 for c in nd if c and c in np_) >= 2: cats["contains_ge2_annotated"] += 1
        elif sum(1 for c in nd if c and c in np_) == 1: cats["contains_1_annotated"] += 1
        elif any(np_ and np_ in c for c in nd): cats["inside_one_annotated"] += 1
        elif any(jac(p, c) >= 0.5 for c in distinct): cats["overlap_only_jac_ge_0.5"] += 1
        else: cats["other"] += 1
    att = sum(cats.values())
    order = ["exact_set", "contains_ge2_annotated", "contains_1_annotated",
             "inside_one_annotated", "overlap_only_jac_ge_0.5", "other"]
    return {"attempted": att,
            "counts": {c: cats.get(c, 0) for c in order},
            "pct_of_attempted": {c: r4(100 * cats.get(c, 0) / att) if att else 0 for c in order}}
tax = {"definition": "Mutually exclusive, in hierarchy order, on attempted clean367 preds; "
         "substring relations on norm() text vs distinct annotated spans; "
         "overlap_only = token-set Jaccard>=0.5 vs any annotated span and none of the above. "
         "Caveat: contains_* counts fragment annotated spans inside a long copied clause.",
       "per_model": {}, "pooled_cheap4": None}
pooled = Counter(); pooled_att = 0
for m in CHEAP:
    tax["per_model"][m] = taxonomy(predA[m], multi)
    pooled.update(tax["per_model"][m]["counts"]); pooled_att += tax["per_model"][m]["attempted"]
tax["pooled_cheap4"] = {"attempted": pooled_att, "counts": dict(pooled),
    "pct_of_attempted": {c: r4(100 * n / pooled_att) for c, n in pooled.items()}}
print("W1-taxonomy pooled", tax["pooled_cheap4"])
for m in CHEAP: print("  ", m, tax["per_model"][m]["counts"], tax["per_model"][m]["attempted"])
out["W1_multi_error_taxonomy"] = tax

# ================= W2 audit367 =================
# Programmatic heuristic (defined, not ground truth):
#  alias_only: all distinct norm spans collapse to one norm2 value.
#  distinct_value_candidates: not alias AND label == Governing Law (the one
#    clean367 label whose field is a single jurisdiction value; mirrors
#    reviewW, where Effective Date was the other such label and is excluded
#    here). All other clean367 labels are CUAD clause-span labels.
#  distinct_clauses: everything else.
#  Subflags: value_bearing_clause (embedded date/duration/amount could in
#    principle conflict: Expiration Date, Renewal Term, Warranty Duration,
#    Notice Period To Terminate Renewal, Minimum Commitment);
#    near_duplicate_pair (some pair token-Jaccard>=0.8 or norm2 containment).
VALUE_BEARING = {"Expiration Date", "Renewal Term", "Warranty Duration",
                 "Notice Period To Terminate Renewal", "Minimum Commitment"}
def classify_programmatic(k):
    distinct, seen = [], set()
    for v in allans[k]:
        if norm(v) not in seen: seen.add(norm(v)); distinct.append(v)
    if len({norm2(v) for v in distinct}) <= 1: cls = "alias_only"
    elif k[1] == "Governing Law": cls = "distinct_value_candidates"
    else: cls = "distinct_clauses"
    near = any(jac(a, b) >= 0.8 or (norm2(a) and norm2(a) in norm2(b))
               or (norm2(b) and norm2(b) in norm2(a))
               for i, a in enumerate(distinct) for b in distinct[i + 1:])
    return {"doc": k[0], "label": k[1], "class": cls,
            "n_annotated": len(allans[k]), "n_distinct_norm": len(distinct),
            "n_distinct_norm2": len({norm2(v) for v in distinct}),
            "value_bearing_clause": k[1] in VALUE_BEARING,
            "near_duplicate_pair": near,
            "median_distinct_span_chars": statistics.median(len(v) for v in distinct)}
audit367 = [classify_programmatic(k) for k in sorted(multi)]
prog_summary = {
    "by_class": dict(Counter(a["class"] for a in audit367)),
    "by_label_class": {f"{lab}|{cls}": n for (lab, cls), n in
                       Counter((a["label"], a["class"]) for a in audit367).items()},
    "value_bearing_clause_fields": sum(a["value_bearing_clause"] for a in audit367),
    "near_duplicate_pair_fields": sum(a["near_duplicate_pair"] for a in audit367),
    "near_duplicate_by_class": dict(Counter(a["class"] for a in audit367 if a["near_duplicate_pair"])),
    "n_distinct_norm_dist": dict(Counter(a["n_distinct_norm"] for a in audit367))}
print("W2 programmatic", prog_summary["by_class"],
      "value_bearing", prog_summary["value_bearing_clause_fields"],
      "near_dup", prog_summary["near_duplicate_pair_fields"])

# Manual spot read: deterministic seeded sample; labels assigned by this AI
# agent reading the distinct annotated spans (300-char truncation per span in
# the reading dump). Classes: true_conflict = two spans assert incompatible
# values for the same scope; alias_only = same content, format/boundary only;
# equally_valid_multi_span = distinct clauses/fragments, no same-scope
# incompatibility (incl. complementary party/scope/exception pairs).
MANUAL = {
"cuad-test-15|Exclusivity": ("equally_valid_multi_span", "exclusive-sponsor grant, no-competing-arrangements and no-competing-ads clauses; complementary"),
"cuad-test-16|License Grant": ("equally_valid_multi_span", "mark licence, transition inventory licence, use restriction; different scopes"),
"cuad-test-17|Post-Termination Services": ("equally_valid_multi_span", "service-beyond-term, termination right, pipeline title transfer; distinct provisions"),
"cuad-test-17|Revenue/Profit Sharing": ("equally_valid_multi_span", "7% royalty other properties vs 17% Property water; different source scope"),
"cuad-test-18|Insurance": ("equally_valid_multi_span", "certificates, coverage types/limits, general liability, insurer requirements; distinct clauses"),
"cuad-test-18|Rofr/Rofo/Rofn": ("equally_valid_multi_span", "license-option grant/exercise/expiry and notice clauses; one option regime, no rival values"),
"cuad-test-2|Audit Rights": ("equally_valid_multi_span", "reciprocal audit rights for each party plus cost/interview clauses"),
"cuad-test-2|Revenue/Profit Sharing": ("equally_valid_multi_span", "promotion-fee formula and two adjustment clauses; complementary"),
"cuad-test-20|Covenant Not To Sue": ("equally_valid_multi_span", "trademark/copyright ownership acknowledgements; distinct rights"),
"cuad-test-20|Post-Termination Services": ("equally_valid_multi_span", "records retention vs payment recognition after termination"),
"cuad-test-21|Volume Restriction": ("equally_valid_multi_span", "12% daily cap plus Contracted Capacity definition; one definitional"),
"cuad-test-24|Rofr/Rofo/Rofn": ("equally_valid_multi_span", "ROFR grant, notice, negotiation and fiduciary-out clauses"),
"cuad-test-25|Anti-Assignment": ("equally_valid_multi_span", "KI may assign with notice vs Diplomat may not without consent; party-specific"),
"cuad-test-28|Post-Termination Services": ("equally_valid_multi_span", "complete contracts, stock buyback, 3-month supply, records, cease-use; distinct"),
"cuad-test-3|Cap On Liability": ("equally_valid_multi_span", "general cap, exception, and each party's cap; complementary"),
"cuad-test-30|Exclusivity": ("equally_valid_multi_span", "reciprocal exclusive licences for different IP assets/groups"),
"cuad-test-31|Insurance": ("equally_valid_multi_span", "each party's coverage and certificate obligations; party-specific"),
"cuad-test-32|Rofr/Rofo/Rofn": ("equally_valid_multi_span", "right-of-first-offer grant, notice, exercise, decline clauses"),
"cuad-test-36|Anti-Assignment": ("equally_valid_multi_span", "customer-side and manufacturer-side assignment bans plus consequence clause"),
"cuad-test-39|Exclusivity": ("equally_valid_multi_span", "exclusive licence grant, non-assignment, no-prior-grant undertaking"),
"cuad-test-40|Audit Rights": ("equally_valid_multi_span", "JV auditor, books access, reporting and party audit clauses"),
"cuad-test-40|License Grant": ("equally_valid_multi_span", "improvements licence (to be agreed) vs technology licence; different subject matter"),
"cuad-test-42|Non-Disparagement": ("equally_valid_multi_span", "non-disparagement duty plus reputation-based termination right"),
"cuad-test-46|Audit Rights": ("equally_valid_multi_span", "audit right, frequency limit, report finality, sublicensee reports"),
"cuad-test-46|Exclusivity": ("equally_valid_multi_span", "no-prior-rights, exclusive-even-as-to-grantor, grant clauses"),
"cuad-test-51|Anti-Assignment": ("equally_valid_multi_span", "options non-assignable/void-attempt clauses; near-duplicates but added scope, not format-only"),
"cuad-test-51|Volume Restriction": ("equally_valid_multi_span", "caps on ads/shows/clinics/options; different activities"),
"cuad-test-57|Uncapped Liability": ("equally_valid_multi_span", "two near-identical carve-out clauses differing in party/section wording; not norm2-alias"),
"cuad-test-58|Minimum Commitment": ("equally_valid_multi_span", "minimum order quantity, sales-force days, training hours; different commitments"),
"cuad-test-61|Minimum Commitment": ("equally_valid_multi_span", "development quota, advertising spend, purchase minimums, default consequences"),
"cuad-test-62|Revenue/Profit Sharing": ("equally_valid_multi_span", "royalties by product type and direction of payment; different scopes"),
"cuad-test-65|Anti-Assignment": ("equally_valid_multi_span", "non-assignment rule plus null-and-void consequence"),
"cuad-test-66|Change Of Control": ("equally_valid_multi_span", "general assignment ban vs change-of-control exception; complementary"),
"cuad-test-66|License Grant": ("equally_valid_multi_span", "multiple name/appearance/trademark licence grants for different uses"),
"cuad-test-66|Non-Compete": ("equally_valid_multi_span", "endorsement ban, 1-year post-term duty, same duty plus material-breach exception"),
"cuad-test-68|Cap On Liability": ("equally_valid_multi_span", "consequential-damages exclusion vs aggregate cap at amounts paid"),
"cuad-test-69|Revenue/Profit Sharing": ("equally_valid_multi_span", "33%/25% royalties and stock terms for different products/options; no same-scope rival rate shown"),
"cuad-test-7|Competitive Restriction Exception": ("equally_valid_multi_span", "editorial-links exception vs two-agreement limit with proviso"),
"cuad-test-70|Change Of Control": ("equally_valid_multi_span", "two defined regimes (Change in Circumstances 25% / Change of Control 50%) plus notice/termination clauses"),
"cuad-test-73|Cap On Liability": ("equally_valid_multi_span", "no-profitability-guarantee acknowledgements per party plus damages exclusion"),
"cuad-test-75|Warranty Duration": ("equally_valid_multi_span", "warranty period (redacted), remedies, conformity, repaired-products term; distinct clauses"),
"cuad-test-76|Audit Rights": ("equally_valid_multi_span", "annual third-party review plus report-copy duty"),
"cuad-test-76|Cap On Liability": ("equally_valid_multi_span", "ACH liability limit, damages exclusion, 3-month cap, direct-damages definition"),
"cuad-test-76|Liquidated Damages": ("equally_valid_multi_span", "convenience fee, liquidated-damages acknowledgement, cause fee"),
"cuad-test-76|Post-Termination Services": ("equally_valid_multi_span", "transition assistance, plan, 6-month continuation option"),
"cuad-test-78|Competitive Restriction Exception": ("equally_valid_multi_span", "each party's noncompete covenant plus Mexico lawn/garden exception"),
"cuad-test-78|Covenant Not To Sue": ("equally_valid_multi_span", "non-challenge clauses for Canada Marks vs Additional Roundup trademarks"),
"cuad-test-78|License Grant": ("equally_valid_multi_span", "licences for different marks/data, conversion on termination, fragment span"),
"cuad-test-78|Non-Transferable License": ("equally_valid_multi_span", "non-transferable licence grants plus change-of-control assignment exceptions"),
"cuad-test-79|Anti-Assignment": ("equally_valid_multi_span", "assignment-as-default clauses plus non-assignment rule"),
"cuad-test-79|Change Of Control": ("equally_valid_multi_span", "transfer definition, franchisor approval, default clauses"),
"cuad-test-79|Non-Compete": ("equally_valid_multi_span", "in-term and post-term noncompetes plus Competitive Business definition"),
"cuad-test-89|Exclusivity": ("equally_valid_multi_span", "exclusive provider status plus sole-hosting clause"),
"cuad-test-91|Cap On Liability": ("equally_valid_multi_span", "damages waiver, licence-failure disclaimer, Maryland/Illinois claim periods (3 vs three years pair inside set)"),
"cuad-test-91|Ip Ownership Assignment": ("equally_valid_multi_span", "ideas licence, data ownership, works-made-for-hire, fragment span"),
"cuad-test-91|License Grant": ("equally_valid_multi_span", "retained mark rights, ideas licence, data licence-back"),
"cuad-test-92|License Grant": ("equally_valid_multi_span", "marks licence vs Titles licence for share consideration"),
"cuad-test-98|Affiliate License-Licensor": ("equally_valid_multi_span", "reciprocal Parent/SpinCo group licences plus IP-use fragment"),
"cuad-test-98|Non-Transferable License": ("equally_valid_multi_span", "transfer restrictions and permitted-transfer clauses for each direction"),
"cuad-test-99|Renewal Term": ("equally_valid_multi_span", "renewal window (within 2 years) vs subsequent 5-year renewal term; complementary"),
}
sample60 = sorted(random.Random(20261215).sample(sorted(multi), 60))
assert {f"{d}|{l}" for d, l in sample60} == set(MANUAL), "manual labels != seeded sample"
prog_by_key = {(a["doc"], a["label"]): a for a in audit367}
manual_rows = []
for k in sample60:
    cls, reason = MANUAL[f"{k[0]}|{k[1]}"]
    distinct, seen = [], set()
    for v in allans[k]:
        if norm(v) not in seen: seen.add(norm(v)); distinct.append(v)
    manual_rows.append({"doc": k[0], "label": k[1], "manual_class": cls,
                        "reasoning": reason,
                        "programmatic_class": prog_by_key[k]["class"],
                        "n_distinct_norm": len(distinct),
                        "distinct_spans": distinct})
manual_summary = dict(Counter(r["manual_class"] for r in manual_rows))
print("W2 manual60", manual_summary,
      "labels", dict(Counter(r["label"] for r in manual_rows)))
audit55_manual = refW["audit55_manual_read"]
out["W2_audit367"] = {
    "programmatic_definition": "alias_only = all distinct norm spans collapse to one norm2; "
        "distinct_value_candidates = non-alias Governing Law only (single-jurisdiction field, "
        "mirrors reviewW; Effective Date excluded from clean367); distinct_clauses = rest "
        "(CUAD clause-span labels). Subflags value_bearing_clause / near_duplicate_pair as coded.",
    "programmatic": prog_summary,
    "manual_spot_sample": {
        "method": "Deterministic sample: random.Random(20261215).sample(sorted(clean367),60), "
                  "sorted. Single annotator: this AI agent read the distinct annotated spans "
                  "(300-char truncation per span) and classified true_conflict / alias_only / "
                  "equally_valid_multi_span with reasoning. NOT a human annotator; no second "
                  "annotator, no inter-annotator agreement. Sample contains no Governing Law / "
                  "Expiration Date fields (5/367 each in population).",
        "n": 60, "by_class": manual_summary,
        "by_label": dict(Counter(r["label"] for r in manual_rows)),
        "file": "results/audit367_labels_2026-12-15.json"},
    "original_55_reviewW": {
        "audit55_manual_read": audit55_manual,
        "exact_count": "1 true-conflict candidate of 55 (cuad-test-70 Governing Law "
                       "Texas/Singapore/Belgium per reviewW note); 2 alias-only; rest "
                       "equally-valid multi-span",
        "programmatic_audit55_by_class": refW["audit55"]["by_class"]}}
json.dump({"meta": {"date": "2026-12-15", "api_calls": 0,
                    "programmatic_definition": out["W2_audit367"]["programmatic_definition"],
                    "manual_method": out["W2_audit367"]["manual_spot_sample"]["method"]},
           "programmatic_all_367": audit367,
           "manual_sample_60": manual_rows},
          open("results/audit367_labels_2026-12-15.json", "w"), indent=1)

# ================= W3b Leg B set-valued rescore =================
w3b = {"definition": "Final stage-2 pred rescored set-valued on clean41; enumeration = "
         "stage-1 candidates list from same merged row. contains_annotated_verbatim = any "
         "candidate norm-equal to any annotated span; contains_first_gold_verbatim = norm-equal "
         "to first annotated span (sanity vs legAB candidate_exact_gold).",
       "n_gold": len(legB_keys), "models": {}}
for m in CHEAP + ["sonnet"]:
    att = tp_first = tp_set = tp_norm2 = tp_ov = 0
    enum_any = enum_first = enum_norm2 = 0
    set_given_enum = n_enum_att = set_given_noenum = n_noenum_att = 0
    cand_counts = []
    for k in legB_keys:
        cands = [str(c) for c in (predB[m].get(k) or {}).get("candidates", [])]
        cand_counts.append(len(cands))
        e_any = any(norm(c) == norm(a) for c in cands for a in allans[k])
        enum_any += e_any
        enum_first += any(norm(c) == norm(gold[k]) for c in cands)
        enum_norm2 += any(norm2(c) == norm2(a) for c in cands for a in allans[k])
        p = pred_of(predB[m], k)
        if p is None: continue
        att += 1
        s = any(norm(p) == norm(c) for c in allans[k])
        tp_first += norm(p) == norm(gold[k]); tp_set += s
        tp_norm2 += any(norm2(p) == norm2(c) for c in allans[k])
        tp_ov += any(jac(p, c) >= 0.5 for c in allans[k])
        if e_any: n_enum_att += 1; set_given_enum += s
        else: n_noenum_att += 1; set_given_noenum += s
    g = len(legB_keys)
    w3b["models"][m] = {
        "attempted": att,
        "first_exact": prf(tp_first, att, g), "set_exact": prf(tp_set, att, g),
        "set_norm2": prf(tp_norm2, att, g), "overlap": prf(tp_ov, att, g),
        "enumeration_contains_annotated_verbatim": enum_any,
        "enumeration_contains_first_gold_verbatim": enum_first,
        "enumeration_contains_annotated_norm2": enum_norm2,
        "mean_candidates": r4(statistics.mean(cand_counts)),
        "median_candidates": statistics.median(cand_counts),
        "fields_with_zero_candidates": sum(1 for c in cand_counts if c == 0),
        "final_set_exact_given_enum_contains": f"{set_given_enum}/{n_enum_att}",
        "final_set_exact_given_enum_misses": f"{set_given_noenum}/{n_noenum_att}"}
    print("W3b", m, "att", att, "first", tp_first, "set", tp_set, w3b["models"][m]["set_exact"]["f1"],
          "norm2", tp_norm2, "ov", tp_ov, "enum_any", enum_any, "enum_first", enum_first,
          "given_enum", w3b["models"][m]["final_set_exact_given_enum_contains"])
out["W3b_legB_setvalued"] = w3b

# ================= W3c prompt rules vs gold length =================
# run_legAB.rule: SHORT_RULES for Document Name/Parties/Agreement Date/
# Effective Date (short date); Minimum Commitment = CLAUSE + not-just-amount;
# every other label (incl. Governing Law) = generic full-clause rule.
# schema_prompt.CUAD_SCHEMA covers 10 labels and disagrees on Effective Date
# (full clause there vs just-the-date in run_legAB).
labels_all = sorted({k[1] for k in gold})
w3c_rows = {}
for lab in labels_all:
    lens = [len(str(gold[k])) for k in gold if k[1] == lab]
    lens_sorted = sorted(lens)
    def pct(q): return lens_sorted[min(len(lens) - 1, int(q * len(lens)))]
    rule_text = ab.rule(lab)
    is_clause_rule = "full clause" in rule_text
    med = statistics.median(lens)
    flags = []
    pct_le100 = 100 * sum(1 for x in lens if x <= 100) / len(lens)
    if is_clause_rule and med <= 100: flags.append("full_clause_rule_but_median_gold_le_100_chars")
    if is_clause_rule and med <= 30: flags.append("full_clause_rule_but_median_gold_le_30_chars")
    if is_clause_rule and pct_le100 >= 15: flags.append("full_clause_rule_but_ge15pct_gold_le_100_chars")
    if not is_clause_rule and med > 100: flags.append("short_rule_but_median_gold_gt_100_chars")
    if not is_clause_rule and pct_le100 <= 90: flags.append("short_rule_but_ge10pct_gold_gt_100_chars")
    w3c_rows[lab] = {
        "n_fields_all_test": len(lens), "gold_median_chars": med,
        "gold_p25_chars": pct(0.25), "gold_p75_chars": pct(0.75),
        "pct_gold_le_30_chars": r4(100 * sum(1 for x in lens if x <= 30) / len(lens)),
        "pct_gold_le_100_chars": r4(100 * sum(1 for x in lens if x <= 100) / len(lens)),
        "run_legAB_rule": rule_text,
        "schema_prompt_rule": CUAD_SCHEMA[lab][1] if lab in CUAD_SCHEMA else None,
        "flags": flags}
flagged = {lab: r for lab, r in w3c_rows.items() if r["flags"]}
print("W3c flagged", {lab: (r["gold_median_chars"], r["flags"]) for lab, r in flagged.items()})
print("W3c Governing Law", w3c_rows["Governing Law"])
out["W3c_prompt_rules"] = {
    "definition": "Gold length = first annotated span chars, all fields in CUAD test102 "
        "(load_all). Flag thresholds: full-clause rule with median gold <=100 chars "
        "(<=30 severe); short rule with median >100. Rules from run_legAB.rule(); "
        "schema_prompt.CUAD_SCHEMA shown where present (10 labels).",
    "n_labels": len(labels_all), "per_label": w3c_rows,
    "flagged_labels": sorted(flagged),
    "governing_law_note": "Full-clause rule in both run_legAB and schema_prompt; gold is "
        "clause-length (median 180 chars, p25 126, 10.8% <=100) -- no short-gold mismatch "
        "at label level; a jurisdiction-only answer would be inside-one-span, not exact.",
    "schema_vs_runlegAB_wording_differences": [
        lab for lab in labels_all if lab in CUAD_SCHEMA
        and CUAD_SCHEMA[lab][1] != ab.rule(lab)],
    "schema_vs_runlegAB_substantive_disagreement": "Effective Date only: schema_prompt "
        "says full clause / do not extract just the date; run_legAB says just the date / "
        "do not copy the whole clause. Gold median 20.5 chars but 15.7% of first spans "
        ">100 chars (clause-annotated), so neither rule matches all gold. Other wording "
        "differences are full-clause in both."}

# ================= W3e snapping recovery (approx) =================
# Among attempted clean367 preds that are NOT set-exact:
#  containment_recovered: norm2-equal to an annotated span, OR norm pred
#    contains an annotated span, OR norm pred is contained in one
#    (snap pred to that annotated span -> exact by construction).
#  fuzzy_recovered (broader, incl. containment): max token-F1 vs annotated
#    >= 0.90 (near-boundary; snapping to nearest doc substring assumed to
#    recover it -- approximation, not an actual doc-substring search).
#  pred_verbatim_in_doc: norm pred is substring of norm doc text (feasibility
#    of verbatim snapping), reported for all attempted.
norm_doc = {d: norm(t) for d, t in doctext.items()}
def snap_stats(pred, keys):
    att = tp_set = rec_cont = rec_fuzzy = rec_strict = rec_tokcont = in_doc = 0
    for k in keys:
        p = pred_of(pred, k)
        if p is None: continue
        att += 1; np_ = norm(p)
        in_doc += bool(np_) and np_ in norm_doc[k[0]]
        if any(np_ == norm(c) for c in allans[k]): tp_set += 1; continue
        nd = [norm(c) for c in allans[k]]
        cont = any(norm2(p) == norm2(c) for c in allans[k]) \
            or any(c and c in np_ for c in nd) or any(np_ and np_ in c for c in nd)
        rec_cont += cont
        rec_fuzzy += cont or max(token_f1(p, c) for c in allans[k]) >= 0.90
        # strict: containment only counts if shorter side >=50% of longer
        # (raw containment is inflated by fragment annotated spans inside a
        # long copied clause -- snapping to a fragment is not realistic)
        strict = any(norm2(p) == norm2(c) for c in allans[k]) or any(
            (c and c in np_ and len(c) >= 0.5 * len(np_)) or
            (np_ and np_ in c and len(np_) >= 0.5 * len(c)) for c in nd)
        rec_strict += strict
        # fuzzy token containment: token multiset of one side subset of other
        P = Counter(toks(p))
        rec_tokcont += any(
            (lambda C: not (C - P) or not (P - C))(Counter(toks(c)))
            for c in allans[k] if toks(c))
    g = len(keys)
    def rate(tp): return {"tp": tp, "exact_rate_per_attempted": r4(tp / att) if att else 0,
                          "exact_rate_per_gold": r4(tp / g), "f1": r4(2 * tp / (att + g))}
    return {"attempted": att, "n_gold": g, "set_exact": rate(tp_set),
            "containment_recovered_n": rec_cont,
            "after_containment_snap": rate(tp_set + rec_cont),
            "strict_containment_recovered_n_ratio_ge_0.5": rec_strict,
            "after_strict_containment_snap": rate(tp_set + rec_strict),
            "token_multiset_containment_recovered_n": rec_tokcont,
            "after_token_containment_snap": rate(tp_set + rec_tokcont),
            "fuzzy_recovered_n_incl_containment": rec_fuzzy,
            "after_fuzzy_snap_tokenF1_ge_0.90": rate(tp_set + rec_fuzzy),
            "pred_verbatim_in_doc_norm": in_doc,
            "pred_verbatim_in_doc_pct_attempted": r4(100 * in_doc / att) if att else 0}
w3e = {"definition": "Approximate snapping on clean367 attempted preds (see script header): "
         "containment/norm2 recovery and broader token-F1>=0.90 fuzzy recovery; recovered "
         "pred counted exact, attempted/gold unchanged. Not an actual closest-doc-substring search.",
       "per_model": {}, "pooled_cheap4": None, "single_same_labels_per_model": {}}
pool = Counter()
for m in CHEAP:
    w3e["per_model"][m] = snap_stats(predA[m], multi)
    w3e["single_same_labels_per_model"][m] = snap_stats(predA[m], single_same)
    s = w3e["per_model"][m]
    pool.update({"attempted": s["attempted"], "tp_set": s["set_exact"]["tp"],
                 "rec_cont": s["containment_recovered_n"],
                 "rec_strict": s["strict_containment_recovered_n_ratio_ge_0.5"],
                 "rec_tokcont": s["token_multiset_containment_recovered_n"],
                 "rec_fuzzy": s["fuzzy_recovered_n_incl_containment"],
                 "in_doc": s["pred_verbatim_in_doc_norm"]})
    print("W3e", m, "att", s["attempted"], "set", s["set_exact"]["tp"],
          "+cont", s["containment_recovered_n"], "->", s["after_containment_snap"],
          "+strict", s["strict_containment_recovered_n_ratio_ge_0.5"], "->", s["after_strict_containment_snap"],
          "+tokcont", s["token_multiset_containment_recovered_n"],
          "+fuzzy", s["fuzzy_recovered_n_incl_containment"], "->", s["after_fuzzy_snap_tokenF1_ge_0.90"],
          "in_doc", s["pred_verbatim_in_doc_norm"])
g_pool = 4 * len(multi)
w3e["pooled_cheap4"] = {
    "attempted": pool["attempted"], "n_gold_model_fields": g_pool,
    "set_exact_tp": pool["tp_set"], "containment_recovered_n": pool["rec_cont"],
    "fuzzy_recovered_n_incl_containment": pool["rec_fuzzy"],
    "exact_rate_per_attempted_before": r4(pool["tp_set"] / pool["attempted"]),
    "after_containment_snap": r4((pool["tp_set"] + pool["rec_cont"]) / pool["attempted"]),
    "strict_containment_recovered_n": pool["rec_strict"],
    "after_strict_containment_snap": r4((pool["tp_set"] + pool["rec_strict"]) / pool["attempted"]),
    "token_multiset_containment_recovered_n": pool["rec_tokcont"],
    "after_token_containment_snap": r4((pool["tp_set"] + pool["rec_tokcont"]) / pool["attempted"]),
    "after_fuzzy_snap": r4((pool["tp_set"] + pool["rec_fuzzy"]) / pool["attempted"]),
    "pred_verbatim_in_doc_pct_attempted": r4(100 * pool["in_doc"] / pool["attempted"])}
out["W3e_snapping_recovery"] = w3e

json.dump(out, open("results/review_latest_offline_2026-12-15.json", "w"), indent=1)
print("wrote results/review_latest_offline_2026-12-15.json + results/audit367_labels_2026-12-15.json")
