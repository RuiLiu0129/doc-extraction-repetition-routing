#!/usr/bin/env python3
"""Review W1-W3 offline verification (2026-12-16). $0, no API, no tex edits.

1. Official CUAD scorer rescoring (span-level, as in Atticus evaluate.py /
   HF evaluate-metric/cuad compute_score.py) of stored single-value outputs:
   10-label main run (7 models) and 41-label cheap-tier run (clean367 vs
   same-label single). Plus a field-level any-reference bridge using the
   official tokenisation, to compare with the paper's overlap F1.
2. Label-standardised single-field overlap (Jaccard>=0.5, paper and official
   tokenisation) for the clean367 comparison, paired document bootstrap.
3. Pure localisation (any token overlap / containment / best token-F1) for
   multi vs single strata.
4. Provision-level merged-gold rescore: distinct annotated fragments whose
   character intervals are within X chars (overlap/containment = gap<=0)
   merged into one provision span (document substring); sensitivity over X.
5. Parties containment scoring.
6. Mixed-effects logistic correct ~ stratum + log gold length + label +
   model + (1|doc), Laplace approximation implemented with scipy
   (statsmodels not installed); doc-cluster-robust plain logistic cross-check.

Official scorer definition (verified 2026-12-16):
  - get_jaccard: remove '.', ',', ';', ':'; lowercase; '/'->' ';
    word SETS via split(' ') (literal space; empty-string token possible);
    J = |intersection|/|union|; match iff J >= 0.5 (IOU_THRESH).
  - Parties exception: substr_ok = 'Parties' in qa_id; match also iff the
    RAW gold string is a substring of the RAW prediction (case-sensitive).
  - Span-level counting: TP = # gold answers matched by >=1 prediction;
    FN = # gold answers matched by none; FP = # predictions matching no
    gold answer. Micro P/R over all questions (original evaluate.py then
    scans confidence thresholds for AUPR / P@80R / P@90R; the HF wrapper
    instead macro-averages per-question F1). Empty predictions excluded.
  - Sources:
    https://github.com/TheAtticusProject/cuad/blob/67faa0e6/evaluate.py
    https://huggingface.co/spaces/evaluate-metric/cuad/blob/main/compute_score.py
    https://ar5iv.labs.arxiv.org/html/2103.06268  (paper: J>=0.5 match)
  Our outputs are ONE prediction per field (oracle labels, gold fields
  only), so we report the official span-level micro P/R/F1 at the single
  operating point (all predictions in). AUPR is not comparable (official
  systems emit many candidate spans per label with probabilities, incl.
  for absent labels; we emit <=1 per gold field). Matching 1 of k gold
  spans therefore gives span recall 1/k, unlike field-level any-reference.

Conventions copied from prior scripts: gold/strata via run_legAB.load_all +
step1 stratum/count_occurrences/norm; pred loading dedup-first per
(doc,key) (legA sorted-glob merge of _s* supplements); attempted =
non-empty pred; missing = in gold denominator, not attempted.
Sanity gate vs reviewW / legA_setvalued JSONs aborts before writing.

Writes results/review_official_2026-12-16.json
"""
import glob, importlib.util, json, math, os, random, re, statistics, sys
from collections import Counter, defaultdict

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE); sys.path.insert(0, os.path.join(BASE, "src"))
spec = importlib.util.spec_from_file_location("ab", "src/run_legAB_2026-12-15.py")
ab = importlib.util.module_from_spec(spec); spec.loader.exec_module(ab)
from step1_multipage_smoke import norm, stratum, count_occurrences, CUAD_SHORT_LABELS

def r4(x): return round(float(x), 4)

# ---------------- gold / strata / spans with positions ----------------
docs = ab.load_all()
gold, strat, allans, doctext = {}, {}, {}, {}
for d in docs:
    doctext[d["doc_id"]] = d["text"]
    for lab, val in d["gold"]:
        k = (d["doc_id"], lab); gold[k] = val
        allans[k] = d["all_answers"].get(lab, [val])
        strat[k] = stratum(count_occurrences(val, d["text"]),
                           len({norm(v) for v in allans[k]}), len(allans[k]))

# answer_start from raw test.json (1 paragraph/doc; starts validated)
raw = json.load(open("data/test.json"))
spans_pos = {}   # k -> list of (start, text) as annotated
for i, entry in enumerate(raw["data"]):
    assert len(entry["paragraphs"]) == 1
    ctx = entry["paragraphs"][0]["context"]
    assert ctx == doctext[f"cuad-test-{i}"]
    for qa in entry["paragraphs"][0]["qas"]:
        m = re.search(r'related to "([^"]+)"', qa["question"])
        if not m or not qa.get("answers"): continue
        k = (f"cuad-test-{i}", m.group(1))
        lst = []
        for a in qa["answers"]:
            s = a["answer_start"]
            assert ctx[s:s + len(a["text"])] == a["text"]
            lst.append((s, a["text"]))
        spans_pos[k] = lst
assert set(spans_pos) == set(gold), (len(spans_pos), len(gold))
assert all([t for _, t in spans_pos[k]] == allans[k] for k in gold)

def distinct_spans(k):
    """Distinct by norm(), earliest start kept, sorted by start."""
    best = {}
    for s, t in spans_pos[k]:
        n = norm(t)
        if n not in best or s < best[n][0]: best[n] = (s, t)
    return sorted(best.values())

# ---------------- tokenisations / matchers ----------------
def paper_tokset(s): return set(re.findall(r"[a-z0-9]+", str(s).lower()))
def paper_jac(a, b):
    A, B = paper_tokset(a), paper_tokset(b)
    return len(A & B) / len(A | B) if A and B else 0.0

def official_jac(gt, pred):
    """Verbatim port of Atticus evaluate.py get_jaccard(gt, pred)."""
    gt, pred = str(gt), str(pred)
    for token in [".", ",", ";", ":"]:
        gt = gt.replace(token, ""); pred = pred.replace(token, "")
    gt, pred = gt.lower(), pred.lower()
    gt, pred = gt.replace("/", " "), pred.replace("/", " ")
    gt_words, pred_words = set(gt.split(" ")), set(pred.split(" "))
    return len(gt_words & pred_words) / len(gt_words | pred_words)

def official_match(ans, pred, label):
    if official_jac(ans, pred) >= 0.5: return True
    return label == "Parties" and str(ans) in str(pred)  # raw substring

def norm2(s):
    import unicodedata
    t = unicodedata.normalize("NFKC", str(s)).lower()
    t = t.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    t = re.sub(r"^\s*(section|article|clause|\u00a7)?\s*\d+(\.\d+)*[.):\-]?\s+", "", t)
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()

# ---------------- predictions ----------------
MODELS10 = {"mini": "openrouter_openai_gpt-5-mini",
            "qwen": "openrouter_qwen_qwen3-235b-a22b-2507",
            "flash": "openrouter_google_gemini-3-flash-preview",
            "haiku": "openrouter_anthropic_claude-haiku-4.5",
            "sonnet": "openrouter_anthropic_claude-sonnet-4.5",
            "gpt5": "openrouter_openai_gpt-5",
            "gemini": "openrouter_google_gemini-3.1-pro-preview"}
CHEAP = ["qwen", "mini", "flash", "haiku"]

def load_first(paths):
    rows = {}
    for fn in paths:
        for line in open(fn):
            if line.strip():
                r = json.loads(line); rows.setdefault((r["doc"], r["key"]), r)
    return rows

pred10, files10 = {}, {}
for m, stem in MODELS10.items():
    fn = f"results/{stem}_test102_fulltext_schema.jsonl"
    files10[m] = [fn]; pred10[m] = load_first([fn])
predA, filesA = {}, {}
for m in CHEAP:
    filesA[m] = sorted(glob.glob(f"results/legA_fulllabel_{m}*.jsonl"))
    predA[m] = load_first(filesA[m])

def pred_of(pred, k):
    r = pred.get(k)
    if r is None or not str(r.get("pred", "")).strip(): return None
    return str(r["pred"])

# ---------------- subsets ----------------
allk = list(gold)
k10 = [k for k in allk if k[1] in CUAD_SHORT_LABELS]
def sub10(s): return [k for k in k10 if strat[k] == s]
multi10, single10, ident10 = sub10("repeated-conflicting"), sub10("single"), sub10("repeated-identical")
multi10_nonp = [k for k in multi10 if k[1] != "Parties"]
clean41 = [k for k in multi10_nonp if k[1] != "Effective Date"]
parties10 = [k for k in k10 if k[1] == "Parties"]
parties_multi = [k for k in parties10 if strat[k] == "repeated-conflicting"]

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

SUB10 = {"overall_10label": k10, "single": single10, "identical": ident10,
         "multi_all156": multi10, "multi_excl_parties55": multi10_nonp,
         "clean41": clean41, "parties_all": parties10, "parties_multi": parties_multi}
SUB41 = {"overall_41label": allk,
         "single_all": [k for k in allk if strat[k] == "single"],
         "identical": [k for k in allk if strat[k] == "repeated-identical"],
         "multi_as_annotated482": [k for k in allk if strat[k] == "repeated-conflicting"],
         "multi_excl_parties381": [k for k in allk if strat[k] == "repeated-conflicting" and k[1] != "Parties"],
         "clean367": clean367, "multi_both366": multi_both,
         "single_same507": single_same, "parties_all": parties10,
         "parties_multi": parties_multi}

# ---------------- sanity gate ----------------
problems = []
exp = {"k10": (len(k10), 605), "single10": (len(single10), 339),
       "ident10": (len(ident10), 110), "multi10": (len(multi10), 156),
       "multi10_nonp": (len(multi10_nonp), 55), "clean41": (len(clean41), 41),
       "parties_multi": (len(parties_multi), 101), "allk": (len(allk), 1244),
       "clean367": (len(clean367), 367), "single_same": (len(single_same), 507),
       "multi_both": (len(multi_both), 366)}
for n, (got, want) in exp.items():
    if got != want: problems.append(f"{n} {got}!={want}")

def field_counts(pred, keys, matcher):
    tp = att = 0
    for k in keys:
        p = pred_of(pred, k)
        if p is None: continue
        att += 1; tp += matcher(p, k)
    return tp, att, len(keys)

refW = json.load(open("results/reviewW_offline_2026-12-15.json"))
for m in MODELS10:
    tp, att, g = field_counts(pred10[m], k10, lambda p, k: any(paper_jac(p, c) >= 0.5 for c in allans[k]))
    want = refW["cuad_overall"][m]
    if att != want["att"] or tp != want["overlap_tp"]:
        problems.append(f"10label {m} overlap tp/att {tp}/{att} vs reviewW {want['overlap_tp']}/{want['att']}")
    tp1, _, _ = field_counts(pred10[m], k10, lambda p, k: norm(p) == norm(gold[k]))
    if tp1 != want["exact_first_tp"]:
        problems.append(f"10label {m} exact-first tp {tp1} vs {want['exact_first_tp']}")
refS = json.load(open("results/legA_setvalued_2026-12-15.json"))
for m in CHEAP:
    for name, keys in (("conflicting_clean_excl_parties_effdate", clean367),
                       ("single_same_clean_labels", single_same)):
        tp, att, g = field_counts(predA[m], keys,
                                  lambda p, k: any(norm(p) == norm(c) for c in allans[k]))
        want = refS["models"][m]["subsets"][name]
        if att != want["attempted"] or tp != want["set_exact"]["tp"]:
            problems.append(f"legA {m}/{name} set tp/att {tp}/{att} vs {want['set_exact']['tp']}/{want['attempted']}")
if problems:
    print("SANITY CHECK FAILED:"); [print(" -", p) for p in problems]; raise SystemExit(1)
print("sanity OK: subset sizes; 10-label exact-first+paper-overlap TP/att reproduce "
      "reviewW cuad_overall (7 models); legA clean367/single-same set-exact reproduce legA_setvalued")

out = {"meta": {"date": "2026-12-16", "api_calls": 0,
    "official_scorer": {
        "sources": ["https://github.com/TheAtticusProject/cuad/blob/67faa0e6/evaluate.py",
                    "https://huggingface.co/spaces/evaluate-metric/cuad/blob/main/compute_score.py",
                    "https://ar5iv.labs.arxiv.org/html/2103.06268"],
        "jaccard": "remove . , ; : ; lowercase; /->space; word sets split(' ') literal; match J>=0.5",
        "parties": "substr_ok='Parties' in qa_id; also match iff raw gold substring of raw pred (case-sensitive)",
        "counting": "span-level: TP=#gold answers matched by >=1 pred; FN=#gold matched by none; "
                    "FP=#preds matching no gold; micro P/R (original then AUPR over confidence thresholds; "
                    "HF wrapper macro-averages per-question F1)",
        "adaptation_here": "one stored pred per gold field (oracle labels); official span-level micro "
                           "P/R/F1 at single operating point; AUPR not comparable (no candidate lists / "
                           "absent-label preds). Field-level any-reference bridge also reported."},
    "files_10label": files10, "files_41label_legA": filesA,
    "subset_sizes_10label": {n: len(v) for n, v in SUB10.items()},
    "subset_sizes_41label": {n: len(v) for n, v in SUB41.items()},
    "gold_spans": {n: sum(len(allans[k]) for k in v) for n, v in
                   {**{f"10:{n}": v for n, v in SUB10.items()},
                    **{f"41:{n}": v for n, v in SUB41.items()}}.items()},
    "sanity": "see script docstring; exact reproduction of reviewW/legA_setvalued counts"}}

# ---------------- 1. official scorer ----------------
def official_score(pred, keys):
    """Span-level official + field-level bridges, one pred per field."""
    tp = fp = fn = att = 0
    f_tp_off = f_tp_paper = f_tp_setexact = 0
    for k in keys:
        ans = allans[k]; p = pred_of(pred, k)
        if p is None:
            fn += len(ans); continue
        att += 1
        matched = [official_match(a, p, k[1]) for a in ans]
        tp += sum(matched); fn += len(ans) - sum(matched)
        fp += 0 if any(matched) else 1
        f_tp_off += any(matched)
        f_tp_paper += any(paper_jac(p, a) >= 0.5 for a in ans)
        f_tp_setexact += any(norm(p) == norm(a) for a in ans)
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    def field(tp_):
        return {"tp": tp_, "attempted": att, "n_fields": len(keys),
                "precision": r4(tp_ / att) if att else 0.0,
                "recall": r4(tp_ / len(keys)) if keys else 0.0,
                "f1": r4(2 * tp_ / (att + len(keys))) if att + len(keys) else 0.0}
    return {"n_fields": len(keys), "n_gold_spans": sum(len(allans[k]) for k in keys),
            "attempted": att,
            "official_span": {"tp": tp, "fp": fp, "fn": fn,
                              "precision": r4(P), "recall": r4(R),
                              "f1": r4(2 * P * R / (P + R)) if P + R else 0.0},
            "field_anyref_official_tok": field(f_tp_off),
            "field_anyref_paper_tok": field(f_tp_paper),
            "field_set_exact": field(f_tp_setexact)}

out["meta"]["extra_nonempty_pred_keys_not_in_gold"] = {
    "ten_label": {m: sum(1 for k, r in pred10[m].items()
                         if k not in set(k10) and str(r.get("pred", "")).strip())
                  for m in MODELS10},
    "fortyone_legA": {m: sum(1 for k, r in predA[m].items()
                             if k not in set(allk) and str(r.get("pred", "")).strip())
                      for m in CHEAP},
    "note": "would be extra FPs under official scoring over all 41x102 questions; "
            "counts are 0-4 per model, excluded from subset scores (oracle labels)"}
sec1 = {"definition": "official_span = Atticus span-level micro P/R/F1 (see meta); "
                      "field_anyref_* = 1 TP per field if pred matches any annotated span "
                      "(official vs paper [a-z0-9]+ tokenisation); field_set_exact = paper headline",
        "ten_label_7models": {}, "fortyone_label_cheap4": {}}
for m in MODELS10:
    sec1["ten_label_7models"][m] = {n: official_score(pred10[m], ks) for n, ks in SUB10.items()}
for m in CHEAP:
    sec1["fortyone_label_cheap4"][m] = {n: official_score(predA[m], ks) for n, ks in SUB41.items()}
out["W_official_scorer"] = sec1
for m in MODELS10:
    e = sec1["ten_label_7models"][m]
    print("OFF10", m, {n: (e[n]["official_span"]["f1"], e[n]["field_anyref_official_tok"]["f1"],
                           e[n]["field_anyref_paper_tok"]["f1"])
                       for n in ("overall_10label", "single", "multi_all156", "multi_excl_parties55")})
for m in CHEAP:
    e = sec1["fortyone_label_cheap4"][m]
    print("OFF41", m, {n: (e[n]["official_span"]["f1"], e[n]["official_span"]["precision"],
                           e[n]["official_span"]["recall"], e[n]["field_anyref_official_tok"]["f1"],
                           e[n]["field_set_exact"]["f1"])
                       for n in ("overall_41label", "clean367", "single_same507")})

# ---------------- 2. label-standardised single overlap ----------------
W = {lab: len(multi_by_lab[lab]) for lab in both_labels}; N_W = sum(W.values())
MATCHERS = {
    "paper_tok_jac05": lambda p, k: any(paper_jac(p, a) >= 0.5 for a in allans[k]),
    "official_tok_jac05": lambda p, k: any(official_match(a, p, k[1]) for a in allans[k]),
    "set_exact_ref": lambda p, k: any(norm(p) == norm(a) for a in allans[k]),
}
def standardised(per_lab):
    labs = [l for l in both_labels if per_lab[l][2] > 0]
    wsum = sum(W[l] for l in labs)
    tp = sum(W[l] * per_lab[l][0] / per_lab[l][2] for l in labs) * N_W / wsum
    att = sum(W[l] * per_lab[l][1] / per_lab[l][2] for l in labs) * N_W / wsum
    return tp, att, float(N_W), len(labs)

sec2 = {"definition": "Direct standardisation of single stratum to clean-multi label "
                      "distribution (34 both-labels; multi n=366, single n=507), identical "
                      "method to review_latest W1. Field-level any-reference TP. Paired "
                      "document bootstrap 10000 reps, seed 20261215, percentile 250/9750.",
        "models": {}}
for m in CHEAP:
    entry = {}
    for name, matcher in MATCHERS.items():
        per_lab_s = {l: field_counts(predA[m], single_by_lab[l], matcher) for l in both_labels}
        tp_s, att_s, g_s, _ = standardised(per_lab_s)
        tp_m, att_m, g_m = field_counts(predA[m], multi_both, matcher)
        tp_mf, att_mf, g_mf = field_counts(predA[m], clean367, matcher)
        tp_u, att_u, g_u = field_counts(predA[m], single_both, matcher)
        # paired doc bootstrap
        keys_by_doc = defaultdict(lambda: {"multi": [], "single": []})
        for k in multi_both: keys_by_doc[k[0]]["multi"].append(k)
        for k in single_both: keys_by_doc[k[0]]["single"].append(k)
        doclist = sorted(keys_by_doc)
        doc_single, doc_multi = {}, {}
        for d in doclist:
            by = defaultdict(lambda: [0, 0, 0])
            for k in keys_by_doc[d]["single"]:
                by[k[1]][2] += 1
                p = pred_of(predA[m], k)
                if p is not None:
                    by[k[1]][1] += 1; by[k[1]][0] += matcher(p, k)
            doc_single[d] = dict(by)
            doc_multi[d] = field_counts(predA[m], keys_by_doc[d]["multi"], matcher)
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
    sec2["models"][m] = entry
    print("STD-OVERLAP", m, {n: (entry[n]["multi_both366"]["f1"],
                                 entry[n]["standardised_single"]["f1"],
                                 entry[n]["gap_std_single_minus_multi_f1"], entry[n]["gap_ci95"])
                             for n in MATCHERS})
out["W_label_standardised_overlap"] = sec2

# ---------------- 3. pure localisation ----------------
STOP = set("the a an and or of to in for on by with as at from is are was were be been "
           "shall will this that such any each other party parties agreement".split())
def token_f1(a, b):
    A, B = Counter(re.findall(r"[a-z0-9]+", str(a).lower())), \
           Counter(re.findall(r"[a-z0-9]+", str(b).lower()))
    if not A or not B: return 0.0
    i = sum((A & B).values()); p, r = i / sum(A.values()), i / sum(B.values())
    return 2 * p * r / (p + r) if p + r else 0.0

def localisation(pred, keys):
    att = any_tok = any_content = contain_either = gold_in_pred = pred_in_gold = 0
    jac05 = exact = 0; best_tf1, best_jac = [], []
    for k in keys:
        p = pred_of(pred, k)
        if p is None: continue
        att += 1
        pt = paper_tokset(p)
        gold_toks = [paper_tokset(a) for a in allans[k]]
        any_tok += any(pt & gt for gt in gold_toks)
        any_content += any((pt - STOP) & (gt - STOP) for gt in gold_toks)
        np_, ngs = norm2(p), [norm2(a) for a in allans[k]]
        gi = any(ng and ng in np_ for ng in ngs)
        pi = any(np_ and np_ in ng for ng in ngs)
        gold_in_pred += gi; pred_in_gold += pi; contain_either += (gi or pi)
        jac05 += any(paper_jac(p, a) >= 0.5 for a in allans[k])
        exact += any(norm(p) == norm(a) for a in allans[k])
        best_tf1.append(max(token_f1(p, a) for a in allans[k]))
        best_jac.append(max(paper_jac(p, a) for a in allans[k]))
    def rate(x): return {"count": x, "per_attempted": r4(x / att) if att else 0.0,
                         "per_gold_field": r4(x / len(keys)) if keys else 0.0}
    return {"n_fields": len(keys), "attempted": att,
            "attempt_rate": r4(att / len(keys)) if keys else 0.0,
            "any_token_overlap": rate(any_tok),
            "any_content_token_overlap": rate(any_content),
            "containment_either_norm2": rate(contain_either),
            "gold_inside_pred_norm2": rate(gold_in_pred),
            "pred_inside_gold_norm2": rate(pred_in_gold),
            "jac05_any": rate(jac05), "set_exact": rate(exact),
            "mean_best_token_f1_attempted": r4(statistics.mean(best_tf1)) if best_tf1 else 0.0,
            "mean_best_jac_attempted": r4(statistics.mean(best_jac)) if best_jac else 0.0,
            "median_best_jac_attempted": r4(statistics.median(best_jac)) if best_jac else 0.0}

sec3 = {"definition": "Attempted preds only for rates per_attempted. any_token_overlap = >=1 "
                      "shared [a-z0-9]+ token with any annotated span (trivially easy: stopwords); "
                      "any_content_token_overlap removes a small stopword list incl. 'party/parties/"
                      "agreement'; containment on norm2 substrings vs any annotated span.",
        "stopwords_removed": sorted(STOP),
        "fortyone_cheap4": {}, "ten_label_7models": {}}
for m in CHEAP:
    sec3["fortyone_cheap4"][m] = {n: localisation(predA[m], SUB41[n]) for n in
                                  ("clean367", "multi_both366", "single_same507")}
    e = sec3["fortyone_cheap4"][m]
    print("LOC41", m, {n: (e[n]["any_content_token_overlap"]["per_attempted"],
                           e[n]["containment_either_norm2"]["per_attempted"],
                           e[n]["jac05_any"]["per_attempted"], e[n]["set_exact"]["per_attempted"],
                           e[n]["mean_best_token_f1_attempted"])
                       for n in ("clean367", "single_same507")})
for m in MODELS10:
    sec3["ten_label_7models"][m] = {n: localisation(pred10[m], SUB10[n]) for n in
                                    ("multi_excl_parties55", "clean41", "single", "identical")}
out["W_localisation"] = sec3

# ---------------- 4. provision-level merged gold ----------------
def merged_provisions(k, X):
    """Merge distinct fragments with interval gap <= X chars.
    Returns list of provision texts (doc substrings). X=inf merges all."""
    frags = [(s, s + len(t)) for s, t in distinct_spans(k)]
    frags.sort()
    merged = []
    for s, e in frags:
        if merged and s - merged[-1][1] <= X:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    ctx = doctext[k[0]]
    return [ctx[s:e] for s, e in merged]

def merged_score(pred, keys, X):
    att = tp_exact = tp_jac = tp_off_field = 0
    span_tp = span_fp = span_fn = 0; n_prov = 0; collapsed1 = 0; prov_lens = []
    for k in keys:
        provs = merged_provisions(k, X)
        n_prov += len(provs); collapsed1 += len(provs) == 1
        prov_lens += [len(p) for p in provs]
        p = pred_of(pred, k)
        if p is None:
            span_fn += len(provs); continue
        att += 1
        tp_exact += any(norm(p) == norm(v) for v in provs)
        tp_jac += any(paper_jac(p, v) >= 0.5 for v in provs)
        matched = [official_match(v, p, k[1]) for v in provs]
        tp_off_field += any(matched)
        span_tp += sum(matched); span_fn += len(provs) - sum(matched)
        span_fp += 0 if any(matched) else 1
    P = span_tp / (span_tp + span_fp) if span_tp + span_fp else 0.0
    R = span_tp / (span_tp + span_fn) if span_tp + span_fn else 0.0
    def field(tp):
        return {"tp": tp, "f1": r4(2 * tp / (att + len(keys))) if att + len(keys) else 0.0,
                "recall": r4(tp / len(keys)) if keys else 0.0}
    return {"n_fields": len(keys), "attempted": att, "n_provisions": n_prov,
            "provisions_per_field": r4(n_prov / len(keys)) if keys else 0.0,
            "pct_fields_collapsed_to_1": r4(100 * collapsed1 / len(keys)) if keys else 0.0,
            "median_provision_chars": statistics.median(prov_lens) if prov_lens else 0,
            "field_exact_vs_merged": field(tp_exact),
            "field_paper_jac05_vs_merged": field(tp_jac),
            "field_official_anyref_vs_merged": field(tp_off_field),
            "official_span_vs_merged": {"tp": span_tp, "fp": span_fp, "fn": span_fn,
                "precision": r4(P), "recall": r4(R),
                "f1": r4(2 * P * R / (P + R)) if P + R else 0.0}}

XS = [0, 50, 200, 500, 1000, 2000, math.inf]
sec4 = {"definition": "Distinct (norm) annotated fragments per field, intervals "
                      "[answer_start, +len); merged when next.start - current.end <= X chars "
                      "(X=0: overlap/containment/touching only; X=inf: all fragments one "
                      "provision). Provision gold = document substring spanning merged "
                      "fragments (includes intervening text). Rescored field-exact / paper "
                      "J>=0.5 / official any-ref / official span-level vs provisions. "
                      "Parties excluded (names scattered doc-wide). Single-field reference "
                      "is unchanged by merging (1 fragment) and given in W_official_scorer.",
        "clean367_cheap4": {}, "clean41_7models": {}, "multi_excl_parties55_7models": {}}
for m in CHEAP:
    sec4["clean367_cheap4"][m] = {str(X): merged_score(predA[m], clean367, X) for X in XS}
    print("MERGE367", m, {str(X): (sec4["clean367_cheap4"][m][str(X)]["n_provisions"],
                                   sec4["clean367_cheap4"][m][str(X)]["field_exact_vs_merged"]["f1"],
                                   sec4["clean367_cheap4"][m][str(X)]["field_paper_jac05_vs_merged"]["f1"],
                                   sec4["clean367_cheap4"][m][str(X)]["official_span_vs_merged"]["f1"])
                          for X in XS})
for m in MODELS10:
    sec4["clean41_7models"][m] = {str(X): merged_score(pred10[m], clean41, X) for X in XS}
    sec4["multi_excl_parties55_7models"][m] = {str(X): merged_score(pred10[m], multi10_nonp, X) for X in XS}
# fragment gap distribution on clean367 (distinct spans)
gaps = []
for k in clean367:
    fr = sorted((s, s + len(t)) for s, t in distinct_spans(k))
    cur_end = fr[0][1]
    for s, e in fr[1:]:
        gaps.append(s - cur_end); cur_end = max(cur_end, e)
gaps_sorted = sorted(gaps)
sec4["clean367_fragment_gaps_chars"] = {
    "n_adjacent_pairs": len(gaps),
    "pct_gap_le_0": r4(100 * sum(g <= 0 for g in gaps) / len(gaps)),
    "pct_gap_le_200": r4(100 * sum(g <= 200 for g in gaps) / len(gaps)),
    "pct_gap_le_1000": r4(100 * sum(g <= 1000 for g in gaps) / len(gaps)),
    "median": statistics.median(gaps),
    "p75": gaps_sorted[int(0.75 * len(gaps))], "p90": gaps_sorted[int(0.90 * len(gaps))]}
print("MERGE gaps", sec4["clean367_fragment_gaps_chars"])
out["W_merged_provision"] = sec4

# ---------------- 5. Parties containment ----------------
def parties_score(pred, keys):
    att = first_exact = set_exact = jac_any = raw_contain = norm_contain = contain_ge2 = 0
    span_tp = span_fp = span_fn = 0
    contained_distinct, total_distinct, fracs = 0, 0, []
    for k in keys:
        distinct = [t for _, t in distinct_spans(k)]
        total_distinct += len(distinct)
        p = pred_of(pred, k)
        if p is None:
            span_fn += len(allans[k]); fracs.append(0.0); continue
        att += 1
        first_exact += norm(p) == norm(gold[k])
        set_exact += any(norm(p) == norm(a) for a in allans[k])
        jac_any += any(official_jac(a, p) >= 0.5 for a in allans[k])
        raw_contain += any(a in p for a in allans[k])
        np_ = norm(p)
        nc = sum(1 for a in distinct if norm(a) and norm(a) in np_)
        norm_contain += nc >= 1; contain_ge2 += nc >= 2
        contained_distinct += nc; fracs.append(nc / len(distinct) if distinct else 0.0)
        matched = [official_match(a, p, "Parties") for a in allans[k]]
        span_tp += sum(matched); span_fn += len(allans[k]) - sum(matched)
        span_fp += 0 if any(matched) else 1
    P = span_tp / (span_tp + span_fp) if span_tp + span_fp else 0.0
    R = span_tp / (span_tp + span_fn) if span_tp + span_fn else 0.0
    def field(tp):
        return {"tp": tp, "per_attempted": r4(tp / att) if att else 0.0,
                "f1_field": r4(2 * tp / (att + len(keys))) if att + len(keys) else 0.0}
    return {"n_fields": len(keys), "attempted": att,
            "distinct_parties_total": total_distinct,
            "distinct_parties_per_field": r4(total_distinct / len(keys)) if keys else 0.0,
            "first_span_exact": field(first_exact), "set_exact_any": field(set_exact),
            "official_jac05_any": field(jac_any),
            "raw_containment_any_official_rule": field(raw_contain),
            "norm_containment_any": field(norm_contain),
            "norm_containment_ge2_parties": field(contain_ge2),
            "distinct_party_containment_recall": r4(contained_distinct / total_distinct) if total_distinct else 0.0,
            "mean_frac_distinct_parties_contained_per_field": r4(statistics.mean(fracs)) if fracs else 0.0,
            "official_span": {"tp": span_tp, "fp": span_fp, "fn": span_fn,
                              "precision": r4(P), "recall": r4(R),
                              "f1": r4(2 * P * R / (P + R)) if P + R else 0.0}}

sec5 = {"definition": "Parties fields; containment = gold party string inside prediction "
                      "(raw = official rule, case-sensitive; norm = paper norm()). "
                      "distinct_party_containment_recall = distinct parties contained / "
                      "all distinct parties.",
        "ten_label_7models": {}, "fortyone_cheap4": {}}
for m in MODELS10:
    sec5["ten_label_7models"][m] = {"parties_all102": parties_score(pred10[m], parties10),
                                    "parties_multi101": parties_score(pred10[m], parties_multi)}
    e = sec5["ten_label_7models"][m]["parties_multi101"]
    print("PARTIES10", m, e["first_span_exact"]["tp"], e["set_exact_any"]["tp"],
          e["official_jac05_any"]["tp"], e["raw_containment_any_official_rule"]["tp"],
          e["norm_containment_ge2_parties"]["tp"], e["distinct_party_containment_recall"],
          e["official_span"]["f1"])
for m in CHEAP:
    sec5["fortyone_cheap4"][m] = {"parties_all102": parties_score(predA[m], parties10),
                                  "parties_multi101": parties_score(predA[m], parties_multi)}
out["W_parties_containment"] = sec5

# ---------------- 6. mixed-effects logistic ----------------
def build_rows(outcome_matcher, models, attempted_only=False):
    rows = []
    for m in models:
        for k in multi_both + single_both:
            p = pred_of(predA[m], k)
            if attempted_only and p is None: continue
            lens = [len(t) for _, t in distinct_spans(k)]
            rows.append({"y": int(p is not None and outcome_matcher(p, k)),
                         "multi": int(k in set(multi_both)),
                         "loglen": math.log1p(statistics.median(lens)),
                         "label": k[1], "model": m, "doc": k[0]})
    return rows

def design(rows, models):
    labels = sorted({r["label"] for r in rows})
    ref_lab = max(labels, key=lambda l: sum(r["label"] == l for r in rows))
    lab_cols = [l for l in labels if l != ref_lab]
    mod_cols = [m for m in models[1:]]
    names = ["intercept", "multi", "loglen_c"] + [f"model:{m}" for m in mod_cols] + \
            [f"label:{l}" for l in lab_cols]
    mean_ll = statistics.mean(r["loglen"] for r in rows)
    X = np.array([[1.0, r["multi"], r["loglen"] - mean_ll] +
                  [1.0 if r["model"] == m else 0.0 for m in mod_cols] +
                  [1.0 if r["label"] == l else 0.0 for l in lab_cols] for r in rows])
    docs_sorted = sorted({r["doc"] for r in rows})
    didx = {d: i for i, d in enumerate(docs_sorted)}
    Z = np.zeros((len(rows), len(docs_sorted)))
    for i, r in enumerate(rows): Z[i, didx[r["doc"]]] = 1.0
    y = np.array([r["y"] for r in rows], dtype=float)
    return X, Z, y, names, ref_lab, mean_ll, len(docs_sorted)

def fit_glmm(rows, models, prior_sd=None):
    X, Z, y, names, ref_lab, mean_ll, ndoc = design(rows, models)
    A = np.hstack([X, Z]); p_dim, q = X.shape[1], Z.shape[1]
    def solve_theta(sigma, theta0):
        theta = theta0.copy()
        pen_beta = np.zeros(p_dim)
        if prior_sd: pen_beta[3:] = 1.0 / prior_sd**2  # label+model coefs only
        pen = np.concatenate([pen_beta, np.full(q, 1.0 / sigma**2)])
        def pll(th):
            eta = A @ th
            return float(np.sum(y * eta - np.logaddexp(0, eta)) - 0.5 * np.sum(pen * th**2))
        cur = pll(theta)
        for _ in range(60):
            mu = expit(A @ theta); w = np.maximum(mu * (1 - mu), 1e-10)
            grad = A.T @ (y - mu) - pen * theta
            H = (A.T * w) @ A + np.diag(pen)   # -Hessian of pll
            try: step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError: step = np.linalg.lstsq(H, grad, rcond=None)[0]
            t = 1.0
            while t > 1e-6 and pll(theta + t * step) < cur - 1e-10: t /= 2
            theta = theta + t * step; new = pll(theta)
            if abs(new - cur) < 1e-9: cur = new; break
            cur = new
        mu = expit(A @ theta); w = np.maximum(mu * (1 - mu), 1e-10)
        H = (A.T * w) @ A + np.diag(pen)
        return theta, cur, H
    theta_cache = {"theta": np.zeros(A.shape[1])}
    def neg_marginal(log_sigma):
        sigma = math.exp(log_sigma)
        theta, pll, H = solve_theta(sigma, theta_cache["theta"])
        theta_cache["theta"] = theta
        sign, logdet = np.linalg.slogdet(H)
        if sign <= 0: return 1e18
        # Laplace: pll - (q/2)log(2pi sigma^2) + (dim/2)log(2pi) - .5 logdet(H)
        marg = pll - 0.5 * q * math.log(2 * math.pi * sigma**2) \
               - (0.5 * max(p_dim - 3, 0) * math.log(2 * math.pi * prior_sd**2) if prior_sd else 0) \
               + 0.5 * A.shape[1] * math.log(2 * math.pi) - 0.5 * logdet
        return -marg
    res = minimize_scalar(neg_marginal, bounds=(-3, 1.5), method="bounded",
                          options={"xatol": 0.01})
    sigma = math.exp(res.x)
    theta, pll, H = solve_theta(sigma, theta_cache["theta"])
    cov = np.linalg.inv(H); se = np.sqrt(np.maximum(np.diag(cov), 0))
    beta = theta[:p_dim]; bse = se[:p_dim]
    from scipy.stats import norm as normdist
    coefs = {}
    for n, b, s in zip(names, beta, bse):
        coefs[n] = {"coef": r4(b), "se": r4(s),
                    "or": r4(math.exp(b)) if abs(b) < 20 else None,
                    "ci95_coef": [r4(b - 1.96 * s), r4(b + 1.96 * s)],
                    "p": float(2 * normdist.sf(abs(b / s))) if s > 0 else None}
    return {"n_rows": len(rows), "n_docs": ndoc, "n_correct": int(y.sum()),
            "prior_sd_label_model": prior_sd,
            "ref_label": ref_lab, "ref_model": models[0],
            "loglen_centred_at": r4(mean_ll),
            "sigma_doc": r4(sigma), "laplace_neg_marginal": r4(res.fun),
            "max_abs_beta": r4(np.max(np.abs(beta))),
            "coefficients": {n: coefs[n] for n in names if not n.startswith("label:")},
            "label_coefficients": {n: coefs[n] for n in names if n.startswith("label:")}}

def fit_logistic_cluster(rows, models):
    X, Z, y, names, ref_lab, mean_ll, ndoc = design(rows, models)
    beta = np.zeros(X.shape[1])
    for _ in range(60):
        mu = expit(X @ beta); w = np.maximum(mu * (1 - mu), 1e-10)
        H = (X.T * w) @ X
        step = np.linalg.solve(H + 1e-8 * np.eye(len(beta)), X.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-10: break
    mu = expit(X @ beta); w = np.maximum(mu * (1 - mu), 1e-10)
    bread = np.linalg.inv((X.T * w) @ X)
    doc_ids = [r["doc"] for r in rows]; meat = np.zeros_like(bread)
    for d in set(doc_ids):
        idx = [i for i, dd in enumerate(doc_ids) if dd == d]
        s = X[idx].T @ (y[idx] - mu[idx]); meat += np.outer(s, s)
    cov = bread @ meat @ bread; se = np.sqrt(np.maximum(np.diag(cov), 0))
    from scipy.stats import norm as normdist
    return {"n_rows": len(rows), "n_docs": ndoc,
            "coefficients": {n: {"coef": r4(b), "se_cluster_doc": r4(s),
                                 "or": r4(math.exp(b)),
                                 "ci95_coef": [r4(b - 1.96 * s), r4(b + 1.96 * s)],
                                 "p": float(2 * normdist.sf(abs(b / s)))}
                             for n, b, s in zip(names, beta, se)
                             if not n.startswith("label:")}}

sec6 = {"definition": "Rows = cheap-4 models x (multi_both366 + single_both507) fields; "
                      "correct per gold field (missing/abstain = 0 primary). loglen = "
                      "log1p(median distinct annotated span chars), centred. Label + model "
                      "fixed effects, doc random intercept, Laplace approx (scipy; "
                      "statsmodels not installed). Attempted-only and official-overlap "
                      "outcome as sensitivities; per-model GLMMs (no model FE).",
        "primary_set_exact_all_gold": None, "attempted_only": None,
        "official_overlap_outcome": None, "per_model": {},
        "cluster_robust_logistic_crosscheck": None}
rows = build_rows(MATCHERS["set_exact_ref"], CHEAP)
sec6["primary_set_exact_all_gold"] = fit_glmm(rows, CHEAP)
sec6["cluster_robust_logistic_crosscheck"] = fit_logistic_cluster(rows, CHEAP)
rows_att = build_rows(MATCHERS["set_exact_ref"], CHEAP, attempted_only=True)
sec6["attempted_only"] = fit_glmm(rows_att, CHEAP)
rows_ov = build_rows(MATCHERS["official_tok_jac05"], CHEAP)
sec6["official_overlap_outcome"] = fit_glmm(rows_ov, CHEAP)
for m in CHEAP:
    try:
        sec6["per_model"][m] = fit_glmm(build_rows(MATCHERS["set_exact_ref"], [m]), [m])
    except Exception as e:
        sec6["per_model"][m] = {"error": f"{type(e).__name__}: {e}"}
sec6["primary_prior_sd2.5"] = fit_glmm(rows, CHEAP, prior_sd=2.5)
sec6["per_model_prior_sd2.5"] = {}
for m in CHEAP:
    try:
        sec6["per_model_prior_sd2.5"][m] = fit_glmm(
            build_rows(MATCHERS["set_exact_ref"], [m]), [m], prior_sd=2.5)
    except Exception as e:
        sec6["per_model_prior_sd2.5"][m] = {"error": f"{type(e).__name__}: {e}"}
lab_tot = Counter(r["label"] for r in rows); lab_ok = Counter(r["label"] for r in rows if r["y"])
sec6["label_correct_pooled"] = {l: {"correct": lab_ok[l], "n": lab_tot[l]}
                                for l in sorted(lab_tot)}
sec6["separated_labels_pooled"] = [l for l in sorted(lab_tot)
                                   if lab_ok[l] == 0 or lab_ok[l] == lab_tot[l]]
print("GLMM prior2.5 pooled multi", sec6["primary_prior_sd2.5"]["coefficients"]["multi"],
      "sigma", sec6["primary_prior_sd2.5"]["sigma_doc"],
      "max|beta|", sec6["primary_prior_sd2.5"]["max_abs_beta"])
print("GLMM separated labels pooled", sec6["separated_labels_pooled"])
for m in CHEAP:
    e = sec6["per_model_prior_sd2.5"][m]
    if "error" not in e:
        c = e["coefficients"]["multi"]
        print("GLMM per-model prior2.5", m, "multi coef", c["coef"], "OR", c["or"],
              c["ci95_coef"], "p", c["p"], "sigma", e["sigma_doc"])
for name in ("primary_set_exact_all_gold", "attempted_only", "official_overlap_outcome"):
    e = sec6[name]; c = e["coefficients"]
    print("GLMM", name, "n", e["n_rows"], "sigma_doc", e["sigma_doc"],
          "multi coef", c["multi"]["coef"], "OR", c["multi"]["or"], c["multi"]["ci95_coef"],
          "p", c["multi"]["p"], "| loglen", c["loglen_c"]["coef"], c["loglen_c"]["ci95_coef"])
print("GLMM cluster-robust multi", sec6["cluster_robust_logistic_crosscheck"]["coefficients"]["multi"])
for m in CHEAP:
    e = sec6["per_model"][m]
    if "error" in e: print("GLMM per-model", m, e)
    else:
        c = e["coefficients"]["multi"]
        print("GLMM per-model", m, "sigma", e["sigma_doc"], "multi coef", c["coef"],
              "OR", c["or"], c["ci95_coef"], "p", c["p"], "max|beta|", e["max_abs_beta"])
out["W_mixed_effects_logistic"] = sec6

json.dump(out, open("results/review_official_2026-12-16.json", "w"), indent=1)
print("wrote results/review_official_2026-12-16.json")
