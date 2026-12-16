#!/usr/bin/env python3
"""Expensive-tier label-standardised single comparison (2026-12-16). $0, offline.

Replicates EXACTLY the cheap-tier direct label standardisation in
src/review_official_2026-12-16.py section 2 (W_label_standardised_overlap):
  - gold/strata via run_legAB.load_all + step1 stratum/count_occurrences/norm
  - clean367 = repeated-conflicting excl. Parties/Effective Date (41 labels)
  - both_labels = 34 clean labels with single fields; multi_both n=366,
    single_both n=507 (same-label single)
  - direct standardisation of single stratum to multi label distribution:
    per-label tp/att scaled by multi label count, renormalised to N_W=366
  - field-level any-reference TP; F1 = 2tp/(att+gold)
  - paired document bootstrap: docs = union of multi_both/single_both docs,
    resample docs with replacement, 10000 reps, seed 20261215,
    percentile indices 250/9750; gap = std-single F1 - multi_both F1
  - matchers: paper_tok_jac05, official_tok_jac05, set_exact_ref (same three)
Prediction loading dedup-first per (doc,key) over sorted glob, as in both
review_official (legA cheap) and analyze_dec16 (dec16_cuad41 expensive).

Verification gates (abort, no output trusted, if any fail):
  A. subset sizes: clean367=367, multi_both=366, single_both=507, 34 labels
  B. cheap set_exact_ref reproduces review_official_2026-12-16.json
     W_label_standardised_overlap exactly (std single, multi366, gap, CI)
     for all 4 cheap models x all 3 matchers
  C. cheap std-single range 0.119-0.368 (rounded 3dp), gaps 0.041-0.153,
     Flash gap CI includes zero
  D. expensive clean367 + unstandardised single507 set-exact and paper-jac
     F1/tp/att reproduce results/dec16_analyses.json cuad/{sonnet,gpt5,geminipro}

Writes results/dec16_expensive_standardised_2026-12-16.json
"""
import glob, importlib.util, json, os, random, re, sys
from collections import defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE); sys.path.insert(0, os.path.join(BASE, "src"))
spec = importlib.util.spec_from_file_location("ab", "src/run_legAB_2026-12-15.py")
ab = importlib.util.module_from_spec(spec); spec.loader.exec_module(ab)
from step1_multipage_smoke import norm, stratum, count_occurrences

def r4(x): return round(float(x), 4)

# ---- gold / strata (copied from review_official_2026-12-16.py) ----
docs = ab.load_all()
gold, strat, allans = {}, {}, {}
for d in docs:
    for lab, val in d["gold"]:
        k = (d["doc_id"], lab); gold[k] = val
        allans[k] = d["all_answers"].get(lab, [val])
        strat[k] = stratum(count_occurrences(val, d["text"]),
                           len({norm(v) for v in allans[k]}), len(allans[k]))

# ---- matchers (copied verbatim) ----
def paper_tokset(s): return set(re.findall(r"[a-z0-9]+", str(s).lower()))
def paper_jac(a, b):
    A, B = paper_tokset(a), paper_tokset(b)
    return len(A & B) / len(A | B) if A and B else 0.0

def official_jac(gt, pred):
    gt, pred = str(gt), str(pred)
    for token in [".", ",", ";", ":"]:
        gt = gt.replace(token, ""); pred = pred.replace(token, "")
    gt, pred = gt.lower(), pred.lower()
    gt, pred = gt.replace("/", " "), pred.replace("/", " ")
    gt_words, pred_words = set(gt.split(" ")), set(pred.split(" "))
    return len(gt_words & pred_words) / len(gt_words | pred_words)

def official_match(ans, pred, label):
    if official_jac(ans, pred) >= 0.5: return True
    return label == "Parties" and str(ans) in str(pred)

MATCHERS = {
    "paper_tok_jac05": lambda p, k: any(paper_jac(p, a) >= 0.5 for a in allans[k]),
    "official_tok_jac05": lambda p, k: any(official_match(a, p, k[1]) for a in allans[k]),
    "set_exact_ref": lambda p, k: any(norm(p) == norm(a) for a in allans[k]),
}

# ---- predictions ----
CHEAP = ["qwen", "mini", "flash", "haiku"]
EXPENSIVE = ["sonnet", "gpt5", "geminipro"]
def load_first(paths):
    rows = {}
    for fn in paths:
        for line in open(fn):
            if line.strip():
                r = json.loads(line); rows.setdefault((r["doc"], r["key"]), r)
    return rows

pred, files = {}, {}
for m in CHEAP:
    files[m] = sorted(glob.glob(f"results/legA_fulllabel_{m}*.jsonl"))
    pred[m] = load_first(files[m])
for m in EXPENSIVE:
    files[m] = sorted(glob.glob(f"results/dec16_cuad41_{m}*.jsonl"))
    pred[m] = load_first(files[m])

def pred_of(p, k):
    r = p.get(k)
    if r is None or not str(r.get("pred", "")).strip(): return None
    return str(r["pred"])

# ---- subsets (copied) ----
allk = list(gold)
clean367 = [k for k in allk if strat[k] == "repeated-conflicting"
            and k[1] not in ("Parties", "Effective Date")]
clean_labels = sorted({k[1] for k in clean367})
single_same = [k for k in allk if strat[k] == "single" and k[1] in clean_labels]
multi_by_lab = {lab: [k for k in clean367 if k[1] == lab] for lab in clean_labels}
single_by_lab = {lab: [k for k in allk if strat[k] == "single" and k[1] == lab]
                 for lab in clean_labels}
both_labels = [lab for lab in clean_labels if single_by_lab[lab]]
multi_both = [k for lab in both_labels for k in multi_by_lab[lab]]
single_both = [k for lab in both_labels for k in single_by_lab[lab]]

def field_counts(p, keys, matcher):
    tp = att = 0
    for k in keys:
        pr = pred_of(p, k)
        if pr is None: continue
        att += 1; tp += matcher(pr, k)
    return tp, att, len(keys)

# ---- standardisation (copied verbatim) ----
W = {lab: len(multi_by_lab[lab]) for lab in both_labels}; N_W = sum(W.values())
def standardised(per_lab):
    labs = [l for l in both_labels if per_lab[l][2] > 0]
    wsum = sum(W[l] for l in labs)
    tp = sum(W[l] * per_lab[l][0] / per_lab[l][2] for l in labs) * N_W / wsum
    att = sum(W[l] * per_lab[l][1] / per_lab[l][2] for l in labs) * N_W / wsum
    return tp, att, float(N_W), len(labs)

def analyse(m):
    entry = {}
    for name, matcher in MATCHERS.items():
        per_lab_s = {l: field_counts(pred[m], single_by_lab[l], matcher) for l in both_labels}
        tp_s, att_s, g_s, _ = standardised(per_lab_s)
        tp_m, att_m, g_m = field_counts(pred[m], multi_both, matcher)
        tp_mf, att_mf, g_mf = field_counts(pred[m], clean367, matcher)
        tp_u, att_u, g_u = field_counts(pred[m], single_both, matcher)
        keys_by_doc = defaultdict(lambda: {"multi": [], "single": []})
        for k in multi_both: keys_by_doc[k[0]]["multi"].append(k)
        for k in single_both: keys_by_doc[k[0]]["single"].append(k)
        doclist = sorted(keys_by_doc)
        doc_single, doc_multi = {}, {}
        for d in doclist:
            by = defaultdict(lambda: [0, 0, 0])
            for k in keys_by_doc[d]["single"]:
                by[k[1]][2] += 1
                pr = pred_of(pred[m], k)
                if pr is not None:
                    by[k[1]][1] += 1; by[k[1]][0] += matcher(pr, k)
            doc_single[d] = dict(by)
            doc_multi[d] = field_counts(pred[m], keys_by_doc[d]["multi"], matcher)
        rng = random.Random(20261215); gaps = []; dropped = 0
        for _ in range(10000):
            sample = [doclist[rng.randrange(len(doclist))] for _ in doclist]
            agg = {l: [0, 0, 0] for l in both_labels}; mtp = matt = mg = 0
            for d in sample:
                t, a, g = doc_multi[d]; mtp += t; matt += a; mg += g
                for l, (t, a, g) in doc_single[d].items():
                    agg[l][0] += t; agg[l][1] += a; agg[l][2] += g
            stp, satt, sg, nl = standardised({l: tuple(v) for l, v in agg.items()})
            if nl < len(both_labels): dropped += 1
            gaps.append(2 * stp / (satt + sg) - (2 * mtp / (matt + mg) if matt + mg else 0))
        gaps.sort()
        def prf(tp, att, g):
            return {"tp": r4(tp), "attempted": r4(att), "n_gold": g,
                    "precision": r4(tp / att) if att else 0.0,
                    "recall": r4(tp / g) if g else 0.0,
                    "f1": r4(2 * tp / (att + g)) if att + g else 0.0}
        entry[name] = {"standardised_single": prf(tp_s, att_s, g_s),
                       "multi_both366": prf(tp_m, att_m, g_m),
                       "multi_full_clean367": prf(tp_mf, att_mf, g_mf),
                       "unstandardised_single507": prf(tp_u, att_u, g_u),
                       "gap_std_single_minus_multi_f1": r4(2 * tp_s / (att_s + g_s) - 2 * tp_m / (att_m + g_m)),
                       "gap_ci95": [r4(gaps[250]), r4(gaps[9750])],
                       "bootstrap_docs": len(doclist),
                       "bootstrap_reps_dropped_label": dropped}
    return entry

results = {m: analyse(m) for m in CHEAP + EXPENSIVE}
for m in CHEAP + EXPENSIVE:
    for name in MATCHERS:
        e = results[m][name]
        print(m, name, "multi366", e["multi_both366"]["f1"],
              "multi367", e["multi_full_clean367"]["f1"],
              "stdSingle", e["standardised_single"]["f1"],
              "unstdSingle507", e["unstandardised_single507"]["f1"],
              "gap", e["gap_std_single_minus_multi_f1"], e["gap_ci95"],
              "att_m", e["multi_both366"]["attempted"],
              "att_std", e["standardised_single"]["attempted"])

# ---- verification gates ----
problems = []
# A
for n, got, want in [("clean367", len(clean367), 367), ("multi_both", len(multi_both), 366),
                     ("single_both", len(single_both), 507), ("single_same", len(single_same), 507),
                     ("both_labels", len(both_labels), 34), ("allk", len(allk), 1244)]:
    if got != want: problems.append(f"A {n} {got}!={want}")
# B: exact reproduction of review_official cheap section
ref = json.load(open("results/review_official_2026-12-16.json"))["W_label_standardised_overlap"]["models"]
for m in CHEAP:
    for name in MATCHERS:
        if results[m][name] != ref[m][name]:
            problems.append(f"B {m}/{name} differs from review_official JSON:\n  got {results[m][name]}\n  ref {ref[m][name]}")
# C: headline cheap ranges
stds = [results[m]["set_exact_ref"]["standardised_single"]["f1"] for m in CHEAP]
gaps_c = [results[m]["set_exact_ref"]["gap_std_single_minus_multi_f1"] for m in CHEAP]
from decimal import Decimal, ROUND_HALF_UP
def r3hu(x): return float(Decimal(str(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))
# r4 values are 0.1185-0.3677 / gaps 0.0407-0.1534; tex 0.119-0.368 / 0.041-0.153 (half-up)
if (r3hu(min(stds)), r3hu(max(stds))) != (0.119, 0.368):
    problems.append(f"C cheap std range {min(stds)}-{max(stds)} != 0.119-0.368")
if (r3hu(min(gaps_c)), r3hu(max(gaps_c))) != (0.041, 0.153):
    problems.append(f"C cheap gap range {min(gaps_c)}-{max(gaps_c)} != 0.041-0.153")
flo, fhi = results["flash"]["set_exact_ref"]["gap_ci95"]
if not (flo <= 0 <= fhi):
    problems.append(f"C Flash gap CI [{flo},{fhi}] does not include zero")
# D: expensive reproduces dec16_analyses (set-exact + paper-jac, clean367 + single507)
dec = json.load(open("results/dec16_analyses.json"))["cuad"]
for m in EXPENSIVE:
    for subset, key in [("clean_multi367", "multi_full_clean367"),
                        ("single_same_labels", "single_same_labels")]:
        want = dec[m][subset]
        got_set = results[m]["set_exact_ref"]["multi_full_clean367" if subset == "clean_multi367"
                                           else "unstandardised_single507"]
        got_jac = results[m]["paper_tok_jac05"]["multi_full_clean367" if subset == "clean_multi367"
                                             else "unstandardised_single507"]
        for label, got, wtp, wf1 in [("set", got_set, want["set_exact_tp"], want["set_exact_f1"]),
                                     ("jac", got_jac, want["official_jaccard_tp"], want["official_jaccard_f1"])]:
            if got["tp"] != wtp or got["attempted"] != want["attempted"] or got["f1"] != wf1:
                problems.append(f"D {m}/{subset}/{label} tp/att/f1 {got['tp']}/{got['attempted']}/{got['f1']} "
                                f"vs dec16_analyses {wtp}/{want['attempted']}/{wf1}")

if problems:
    print("\nVERIFICATION FAILED — do not trust expensive numbers:")
    for p in problems: print(" -", p)
    raise SystemExit(1)
print("\nVERIFICATION OK: A subset sizes; B cheap 4 models x 3 matchers reproduce "
      "review_official_2026-12-16.json exactly (incl. bootstrap CIs); "
      "C cheap std-single 0.119-0.368, gaps 0.041-0.153, Flash CI includes zero; "
      "D expensive clean367/single507 set-exact+paper-jac reproduce dec16_analyses.json")

out = {"meta": {"date": "2026-12-16", "api_calls": 0, "cost_usd": 0,
        "method": "Identical to review_official_2026-12-16.py sec.2: direct standardisation "
                  "of single stratum to clean-multi label distribution (34 both-labels, "
                  "multi_both n=366, single n=507), field-level any-reference TP, "
                  "F1=2tp/(att+gold), paired document bootstrap 10000 reps seed 20261215, "
                  "percentile 250/9750, gap = std-single F1 - multi_both366 F1.",
        "files": files,
        "subset_sizes": {"all41": len(allk), "clean367": len(clean367),
                         "multi_both366": len(multi_both), "single_both507": len(single_both),
                         "both_labels": len(both_labels)},
        "both_labels": both_labels,
        "multi_label_weights": W,
        "verification": "A-D gates in script docstring all passed (see script)"},
       "cheap_verification": {m: results[m] for m in CHEAP},
       "expensive": {m: results[m] for m in EXPENSIVE}}
json.dump(out, open("results/dec16_expensive_standardised_2026-12-16.json", "w"), indent=1)
print("wrote results/dec16_expensive_standardised_2026-12-16.json")
