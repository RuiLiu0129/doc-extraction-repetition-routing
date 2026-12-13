#!/usr/bin/env python3
"""Paper 3 — RQ3 pre-routing (simplified Rajendran replication), OFFLINE.

Head-to-head vs the already-computed post-confidence cascade
(results/rq3_routing_2026-12-10.json), on multi-page data.

Method (Rajendran 2026, arXiv:2608.06607, Sec III–V):
  * Pre-inference router: document features -> P(doc needs the expensive
    model), where "needs expensive" = expensive doc-F1 exceeds cheap doc-F1
    by > tau (tau = 0.02, Rajendran's tolerance). Labels come from the
    STORED model outputs (per-field correct flags); no new model runs.
  * Routers: random forest (primary, as in Rajendran) + logistic regression
    baseline + TF-IDF/LSA text router (Rajendran Sec V-I analog).
  * Honest protocol (Rajendran Sec V-F no-peek): fit on ONE dataset, test on
    ANOTHER (cross-dataset transfer — the Rajendran null is CORD->SROIE
    AUC ~0.55). Thresholds are selected on OUT-OF-FOLD train predictions
    only and applied unchanged to test. Within-dataset CV AUC is reported
    as a reference ONLY, never as the headline.
  * Same-signal cascade (Rajendran Sec V-E(i)): the RF router's own signal
    used as a cascade trigger (cheap paid on every doc + expensive on
    escalated docs), to test Rajendran's "pre-routing is strictly cheaper
    than a same-signal cascade" claim on our data.

Features: computed from the DOCUMENT TEXT ONLY (the same 12,000-char
truncation the model runs saw). Never from gold labels, never from model
outputs. Every feature is listed with its source in the output.

No API calls. Costs reuse the RQ3 reconstruction (src/rq3_routing.py):
same list prices / token reconstruction, same lower-bound caveat.

Usage (from the repo root):
    .venv/bin/python src/rq3_prerouting.py [--out-dir results]
"""
import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rq3_routing as R

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(BASE, "results")

TAU = 0.02          # Rajendran's oracle/tolerance threshold
MAX_CHARS = 12000
SEED = 42

PAIRS = [(c, e) for c in R.CHEAP for e in R.EXPENSIVE]
DATASETS = ["cuad", "kleister", "extractbench"]

# ---------------------------------------------------------------------------
# Features — DOCUMENT TEXT ONLY. Each entry: (name, source/description).
# ---------------------------------------------------------------------------
_MONEY_RE = R._MONEY_RE
_DATE_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
    r"|\b\d{1,2}-\d{1,2}-\d{2,4}\b"
    r"|\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?"
    r"|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?"
    r"|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b",
    re.IGNORECASE)
_NUM_RE = re.compile(r"\b\d[\d,]*(\.\d+)?\b")


def _repeat_stats(matches, norm_fn):
    """(n_mentions, n_distinct, repeat_ratio) for a list of matched strings."""
    n = len(matches)
    if n == 0:
        return 0, 0, 0.0
    distinct = {norm_fn(m) for m in matches}
    d = len(distinct)
    return n, d, 1.0 - d / n


def _norm_date(s):
    return re.sub(r"\s+", " ", s.lower().replace(",", "")).strip()


def _norm_num(s):
    return s.replace(",", "")


FEATURES = [
    ("n_chars", "truncated text length (chars, max 12000)"),
    ("n_words", "whitespace-split tokens in truncated text"),
    ("n_lines", "newline count + 1 in truncated text"),
    ("mean_line_len", "chars per line"),
    ("frac_short_lines", "fraction of lines <= 10 chars (layout proxy)"),
    ("n_money", "money-regex mentions in text"),
    ("n_distinct_money", "distinct normalised money values in text"),
    ("money_repeat", "1 - distinct/mentions for money values (repetition proxy)"),
    ("n_dates", "date-regex mentions in text"),
    ("n_distinct_dates", "distinct normalised dates in text"),
    ("date_repeat", "1 - distinct/mentions for dates (repetition proxy)"),
    ("n_numbers", "generic number mentions in text"),
    ("n_distinct_numbers", "distinct numbers in text"),
    ("num_repeat", "1 - distinct/mentions for numbers (repetition proxy)"),
    ("max_money_per_line", "max distinct money values on any single line (same-line conflict proxy)"),
    ("n_lines_2plus_money", "lines with >= 2 distinct money values"),
    ("n_lines_2plus_dates", "lines with >= 2 distinct dates"),
    ("frac_lines_with_money", "fraction of lines containing a money amount"),
    ("frac_repeated_lines", "fraction of lines (>= 20 chars, normalised) occurring 2+ times"),
]
FEATURE_NAMES = [f[0] for f in FEATURES]


def extract_features(text):
    t = text[:MAX_CHARS]
    lines = t.split("\n")
    n_lines = max(1, len(lines))
    money = _MONEY_RE.findall(t)
    dates = _DATE_RE.findall(t)
    nums = _NUM_RE.findall(t)
    n_m, d_m, r_m = _repeat_stats(money, R.norm)
    n_dt, d_dt, r_dt = _repeat_stats(dates, _norm_date)
    n_n, d_n, r_n = _repeat_stats(nums, _norm_num)
    per_line_money, per_line_dates = [], []
    lines_with_money = 0
    for ln in lines:
        lm = {R.norm(m) for m in _MONEY_RE.findall(ln)}
        ld = {_norm_date(m) for m in _DATE_RE.findall(ln)}
        per_line_money.append(len(lm))
        per_line_dates.append(len(ld))
        if lm:
            lines_with_money += 1
    norm_lines = [re.sub(r"\s+", " ", ln.lower()).strip() for ln in lines]
    cnt = Counter(x for x in norm_lines if len(x) >= 20)
    repeated = sum(1 for x in norm_lines if len(x) >= 20 and cnt[x] >= 2)
    short = sum(1 for ln in lines if len(ln) <= 10)
    return [
        len(t),
        len(t.split()),
        n_lines,
        len(t) / n_lines,
        short / n_lines,
        n_m, d_m, r_m,
        n_dt, d_dt, r_dt,
        n_n, d_n, r_n,
        max(per_line_money) if per_line_money else 0,
        sum(1 for x in per_line_money if x >= 2),
        sum(1 for x in per_line_dates if x >= 2),
        lines_with_money / n_lines,
        repeated / n_lines,
    ]


# ---------------------------------------------------------------------------
# Labels + per-doc F1 from stored (deduped) rows
# ---------------------------------------------------------------------------
def doc_f1s(by_doc_model, gold_per_doc, doc_ids):
    out = {}
    for d in doc_ids:
        rows = by_doc_model.get(d, {})
        att = len(rows)
        corr = sum(1 for r in rows.values() if r["correct"])
        p = corr / att if att else 0.0
        rc = corr / gold_per_doc[d] if gold_per_doc[d] else 0.0
        out[d] = 2 * p * rc / (p + rc) if (p + rc) else 0.0
    return out


def eval_routing(routed, cheap, exp, by_doc, cost, gold_per_doc,
                 gold_stratum_map, doc_ids, pay_cheap_always):
    """routed: set of doc ids sent to the expensive model.
    pay_cheap_always=True: cascade cost model (cheap on every doc).
    False: pre-routing cost model (exactly one model per doc)."""
    final = {}
    for d in doc_ids:
        src = by_doc[exp].get(d, {}) if d in routed else by_doc[cheap].get(d, {})
        for k, r in src.items():
            final[(d, k)] = r
    sc = R.score_predictions(final, gold_per_doc, gold_stratum_map, doc_ids)
    tot = 0.0
    for d in doc_ids:
        if pay_cheap_always:
            tot += cost[cheap][d]
            if d in routed:
                tot += cost[exp][d]
        else:
            tot += cost[exp][d] if d in routed else cost[cheap][d]
    return sc, tot / len(doc_ids)


def pareto(points):
    """points: list of dicts with cost_per_doc, f1. Keep non-dominated."""
    out = []
    for p in points:
        if any((q["cost_per_doc"] <= p["cost_per_doc"] and q["f1"] >= p["f1"]
                and (q["cost_per_doc"] < p["cost_per_doc"] or q["f1"] > p["f1"]))
               for q in points):
            continue
        out.append(p)
    out.sort(key=lambda x: x["cost_per_doc"])
    # dedupe identical costs keeping max f1
    ded = []
    for p in out:
        if ded and abs(ded[-1]["cost_per_doc"] - p["cost_per_doc"]) < 1e-12:
            if p["f1"] > ded[-1]["f1"]:
                ded[-1] = p
        else:
            ded.append(p)
    return ded


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(BASE, "results"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD

    # ---- Load cascade reference (do not recompute cascade numbers) ----
    with open(os.path.join(RESULTS, "rq3_routing_2026-12-10.json"), encoding="utf-8") as fh:
        cascade_ref = json.load(fh)

    # ---- Load all datasets once: docs, gold, rows, by_doc, costs ----
    data = {}
    for ds in DATASETS:
        docs = R.LOADERS[ds]()
        doc_ids = [d["doc_id"] for d in docs]
        gold_per_doc = {d["doc_id"]: len(d["gold"]) for d in docs}
        gold_stratum_map = {}
        for d in docs:
            for k, v in d["gold"]:
                gold_stratum_map[(d["doc_id"], k)] = R.gold_stratum(d, k, v)
        rows_by_model = {m: R.load_rows(ds, m) for m in R.DATASET_MODELS[ds]}
        pred_by_model = {m: R.dedupe_first(rows_by_model[m]) for m in R.DATASET_MODELS[ds]}
        by_doc = {}
        for m in R.DATASET_MODELS[ds]:
            dd = defaultdict(dict)
            for (doc, key), r in pred_by_model[m].items():
                dd[doc][key] = r
            by_doc[m] = dict(dd)
        cost, cost_diag = R.estimate_costs(ds, docs, rows_by_model)
        feats = {d["doc_id"]: extract_features(d["text"]) for d in docs}
        texts = {d["doc_id"]: d["text"][:MAX_CHARS] for d in docs}
        data[ds] = {"docs": docs, "doc_ids": doc_ids, "gold_per_doc": gold_per_doc,
                    "gold_stratum_map": gold_stratum_map, "by_doc": by_doc,
                    "cost": cost, "cost_diag": cost_diag, "feats": feats,
                    "texts": texts}
        print(f"loaded {ds}: {len(docs)} docs, gold={sum(gold_per_doc.values())}")

    # ---- Validation gate 1: reproduce one cascade point (CUAD qwen->gempro T=50) ----
    print("\n--- validation gate 1: reproduce cascade point CUAD qwen->gempro T=50 ---")
    d = data["cuad"]
    final, esc = R.apply_method("cascade-doc", "qwen", "gempro", 50, d["docs"],
                                d["gold_per_doc"], d["gold_stratum_map"], d["doc_ids"],
                                d["by_doc"]["qwen"], d["by_doc"]["gempro"])
    sc = R.score_predictions(final, d["gold_per_doc"], d["gold_stratum_map"], d["doc_ids"])
    ref = cascade_ref["datasets"]["cuad"]["cascade_doc"]["qwen->gempro"]["50"]["f1"]
    print(f"  recomputed F1={sc['f1']:.3f}  reference F1={ref:.3f}  "
          f"{'OK' if round(sc['f1'], 3) == round(ref, 3) else 'MISMATCH'}")
    assert round(sc["f1"], 3) == round(ref, 3), "cascade reproduction failed"
    assert abs(sc["f1"] - 0.379) < 0.001

    # ---- Validation gate 2: deduped baselines match the RQ3 JSON ----
    print("--- validation gate 2: deduped baselines vs RQ3 JSON ---")
    for ds in DATASETS:
        d = data[ds]
        for m in R.DATASET_MODELS[ds]:
            pred_m = {(doc, k): r for doc in d["doc_ids"] for k, r in d["by_doc"][m].get(doc, {}).items()}
            sc = R.score_predictions(pred_m, d["gold_per_doc"], d["gold_stratum_map"], d["doc_ids"])
            ref_f1 = cascade_ref["datasets"][ds]["baselines"][m]["f1"]
            ok = round(sc["f1"], 3) == round(ref_f1, 3)
            print(f"  {ds:13s} {m:7s} F1={sc['f1']:.3f} ref={ref_f1:.3f} {'OK' if ok else 'MISMATCH'}")
            assert ok, f"baseline mismatch {ds} {m}"

    # ---- Feature audit: no NaN/inf; print the feature contract ----
    print("--- feature audit: 19 features, all from truncated document text only ---")
    for ds in DATASETS:
        X = np.array([data[ds]["feats"][i] for i in data[ds]["doc_ids"]], dtype=float)
        assert np.isfinite(X).all(), f"non-finite features in {ds}"
    print("  finite everywhere; no gold labels, no model outputs used as features.")

    def make_router(kind):
        if kind == "rf":
            return RandomForestClassifier(n_estimators=300, random_state=SEED,
                                          n_jobs=-1, class_weight="balanced_subsample")
        if kind == "lr":
            return Pipeline([("sc", StandardScaler()),
                             ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                                        random_state=SEED))])
        if kind == "tfidf":
            return Pipeline([("tf", TfidfVectorizer(max_features=3000, sublinear_tf=True, min_df=2)),
                             ("svd", TruncatedSVD(n_components=50, random_state=SEED)),
                             ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                                        random_state=SEED))])
        raise ValueError(kind)

    def oof_probs(router, X, y):
        """Out-of-fold predicted P(y=1). Falls back to fewer folds if needed."""
        n_pos = int(sum(y))
        n_neg = len(y) - n_pos
        n_splits = min(5, n_pos, n_neg)
        if n_splits < 2:
            return None, n_splits
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        return cross_val_predict(router, X, y, cv=cv, method="predict_proba")[:, 1], n_splits

    def choose_threshold(oof_p, y, train_pack, cheap, exp):
        """Min-cost threshold on TRAIN OOF s.t. train F1 >= exp_F1 - TAU.
        Returns (t, train F1 at t, train cost/doc, tolerance_met)."""
        d = train_pack
        exp_f1 = d["train_exp_f1"]
        target = exp_f1 - TAU
        cands = sorted(set(float(x) for x in oof_p), reverse=True)
        best = None
        for t in [0.0] + cands + [1.0]:
            routed = {doc for doc, p in zip(d["doc_ids"], oof_p) if p >= t}
            sc, cpd = eval_routing(routed, cheap, exp, d["by_doc"], d["cost"],
                                   d["gold_per_doc"], d["gold_stratum_map"],
                                   d["doc_ids"], pay_cheap_always=False)
            if sc["f1"] >= target:
                if best is None or cpd < best[2]:
                    best = (t, sc["f1"], cpd)
        if best is None:
            routed = set(d["doc_ids"])
            sc, cpd = eval_routing(routed, cheap, exp, d["by_doc"], d["cost"],
                                   d["gold_per_doc"], d["gold_stratum_map"],
                                   d["doc_ids"], pay_cheap_always=False)
            return 0.0, sc["f1"], cpd, False
        return best[0], best[1], best[2], True

    def cv_auc(router, X, y):
        n_pos, n_neg = int(sum(y)), len(y) - int(sum(y))
        n_splits = min(5, n_pos, n_neg)
        if n_splits < 2:
            return None
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        try:
            p = cross_val_predict(router, X, y, cv=cv, method="predict_proba")[:, 1]
            return float(roc_auc_score(y, p))
        except Exception:
            return None

    results = {"meta": {
        "tau": TAU, "max_chars": MAX_CHARS, "seed": SEED,
        "protocol": ("fit on ONE dataset, test on ANOTHER; thresholds selected on "
                     "out-of-fold TRAIN predictions only (Rajendran Sec V-F no-peek); "
                     "within-dataset CV AUC is a reference only"),
        "features": [{"name": n, "source": s} for n, s in FEATURES],
        "routers": ["rf (RandomForest, 300 trees, balanced_subsample)",
                    "lr (StandardScaler + LogisticRegression, balanced)",
                    "tfidf (TF-IDF max 3000 + SVD 50 + LogisticRegression, balanced)"],
        "pairs": [f"{c}->{e}" for c, e in PAIRS],
        "cascade_reference": "results/rq3_routing_2026-12-10.json (cascade numbers read, not recomputed, except validation gate 1)",
        "cost_model": "same token-reconstruction lower bounds as src/rq3_routing.py (GPT-5 legs underestimate most, ~9x on ExtractBench)",
    }, "directions": {}}

    for train_ds in DATASETS:
        for test_ds in DATASETS:
            if train_ds == test_ds:
                continue
            direction = f"{train_ds}->{test_ds}"
            print(f"\n===== {direction} =====")
            tr, te = data[train_ds], data[test_ds]
            Xtr = np.array([tr["feats"][i] for i in tr["doc_ids"]], dtype=float)
            Xte = np.array([te["feats"][i] for i in te["doc_ids"]], dtype=float)
            Ttr = [tr["texts"][i] for i in tr["doc_ids"]]
            Tte = [te["texts"][i] for i in te["doc_ids"]]
            dir_out = {"pairs": {}}
            results["directions"][direction] = dir_out

            for cheap, exp in PAIRS:
                if cheap not in R.DATASET_MODELS[train_ds] or exp not in R.DATASET_MODELS[train_ds]:
                    continue
                if cheap not in R.DATASET_MODELS[test_ds] or exp not in R.DATASET_MODELS[test_ds]:
                    continue
                pair = f"{cheap}->{exp}"
                # labels from stored outputs (deduped rows)
                f1c_tr = doc_f1s(tr["by_doc"][cheap], tr["gold_per_doc"], tr["doc_ids"])
                f1e_tr = doc_f1s(tr["by_doc"][exp], tr["gold_per_doc"], tr["doc_ids"])
                f1c_te = doc_f1s(te["by_doc"][cheap], te["gold_per_doc"], te["doc_ids"])
                f1e_te = doc_f1s(te["by_doc"][exp], te["gold_per_doc"], te["doc_ids"])
                ytr = np.array([1 if f1e_tr[i] - f1c_tr[i] > TAU else 0 for i in tr["doc_ids"]], dtype=int)
                yte = np.array([1 if f1e_te[i] - f1c_te[i] > TAU else 0 for i in te["doc_ids"]], dtype=int)
                # always-expensive micro F1 on train (deduped) for the tolerance target
                sc_exp_tr = R.score_predictions(
                    {(doc, k): r for doc in tr["doc_ids"] for k, r in tr["by_doc"][exp].get(doc, {}).items()},
                    tr["gold_per_doc"], tr["gold_stratum_map"], tr["doc_ids"])
                train_pack = {"doc_ids": tr["doc_ids"], "by_doc": tr["by_doc"],
                              "cost": tr["cost"], "gold_per_doc": tr["gold_per_doc"],
                              "gold_stratum_map": tr["gold_stratum_map"],
                              "train_exp_f1": sc_exp_tr["f1"]}
                # test baselines (deduped) for the comparison
                exp_f1_te = cascade_ref["datasets"][test_ds]["baselines"][exp]["f1"]
                cheap_f1_te = cascade_ref["datasets"][test_ds]["baselines"][cheap]["f1"]
                exp_cost_te = cascade_ref["datasets"][test_ds]["baselines"][exp]["cost_per_doc"]
                cheap_cost_te = cascade_ref["datasets"][test_ds]["baselines"][cheap]["cost_per_doc"]
                target_te = exp_f1_te - TAU

                pair_out = {"train_pos_rate": float(ytr.mean()), "test_pos_rate": float(yte.mean()),
                            "cheap_f1_test": cheap_f1_te, "exp_f1_test": exp_f1_te,
                            "target_f1_test": target_te,
                            "cheap_cost_test": cheap_cost_te, "exp_cost_test": exp_cost_te,
                            "routers": {}}
                dir_out["pairs"][pair] = pair_out

                # cascade reference points for this pair on the test dataset
                casc = cascade_ref["datasets"][test_ds]["cascade_doc"].get(pair, {})
                casc_pts = [(r["cost_per_doc"], r["f1"]) for r in casc.values()]
                casc_min_cost = None
                for c, f in casc_pts:
                    if f >= target_te and (casc_min_cost is None or c < casc_min_cost):
                        casc_min_cost = c
                casc_sorted = sorted(casc_pts)
                pair_out["cascade_reference"] = {
                    "min_cost_to_target": casc_min_cost,
                    "max_f1": max([f for _, f in casc_pts], default=None),
                    "points": [{"cost_per_doc": c, "f1": f} for c, f in casc_sorted]}

                for kind in ("rf", "lr", "tfidf"):
                    router = make_router(kind)
                    Xtr_k = Ttr if kind == "tfidf" else Xtr
                    Xte_k = Tte if kind == "tfidf" else Xte
                    # within-dataset CV AUC on TRAIN (reference only)
                    auc_cv = cv_auc(make_router(kind), Xtr_k, ytr)
                    # OOF probs on train -> no-peek threshold
                    oof_p, n_splits = oof_probs(make_router(kind), Xtr_k, ytr)
                    r_out = {"cv_auc_train_reference": auc_cv}
                    if oof_p is None:
                        r_out["error"] = f"cannot fit OOF: minority class < 2 (n_splits={n_splits})"
                        pair_out["routers"][kind] = r_out
                        continue
                    t_star, tr_f1, tr_cost, tol_met = choose_threshold(oof_p, ytr, train_pack, cheap, exp)
                    # fit on all of train, predict test
                    router.fit(Xtr_k, ytr)
                    p_te = router.predict_proba(Xte_k)[:, 1]
                    auc_te = None
                    if len(set(yte.tolist())) == 2:
                        auc_te = float(roc_auc_score(yte, p_te))
                    r_out.update({"auc_test": auc_te, "threshold_nopeek": t_star,
                                  "tolerance_met_on_train_oof": tol_met,
                                  "train_oof_f1_at_t": tr_f1, "train_oof_cost_at_t": tr_cost})
                    # no-peek operating point on test
                    routed = {doc for doc, p in zip(te["doc_ids"], p_te) if p >= t_star}
                    sc, cpd = eval_routing(routed, cheap, exp, te["by_doc"], te["cost"],
                                           te["gold_per_doc"], te["gold_stratum_map"],
                                           te["doc_ids"], pay_cheap_always=False)
                    saving = 1.0 - cpd / exp_cost_te if exp_cost_te else None
                    r_out["nopeek"] = {"esc_rate": len(routed) / len(te["doc_ids"]),
                                       "n_esc": len(routed), "f1": sc["f1"], "p": sc["p"],
                                       "r": sc["r"], "stp": sc["stp"], "cost_per_doc": cpd,
                                       "saving_vs_expensive": saving,
                                       "meets_target": sc["f1"] >= target_te,
                                       "by_stratum": sc["by_stratum"]}
                    # cascade F1 at the no-peek point's cost (interpolated on cascade frontier)
                    f_at_cost = cheap_f1_te
                    for c, f in casc_sorted:
                        if c <= cpd + 1e-12:
                            f_at_cost = max(f_at_cost, f)
                    r_out["nopeek"]["cascade_f1_at_same_cost"] = f_at_cost
                    # frontier sweep on test (achievable frontier; thresholds read from test)
                    pts = []
                    for t in [0.0] + sorted(set(float(x) for x in p_te), reverse=True) + [1.0]:
                        rt = {doc for doc, p in zip(te["doc_ids"], p_te) if p >= t}
                        sc_t, cpd_t = eval_routing(rt, cheap, exp, te["by_doc"], te["cost"],
                                                   te["gold_per_doc"], te["gold_stratum_map"],
                                                   te["doc_ids"], pay_cheap_always=False)
                        pts.append({"threshold": t, "cost_per_doc": cpd_t, "f1": sc_t["f1"],
                                    "esc_rate": len(rt) / len(te["doc_ids"])})
                    fr = pareto(pts)
                    r_out["frontier"] = fr
                    # frontier min cost to reach target
                    fr_min = None
                    for p in fr:
                        if p["f1"] >= target_te and (fr_min is None or p["cost_per_doc"] < fr_min["cost_per_doc"]):
                            fr_min = p
                    r_out["frontier_min_cost_to_target"] = fr_min
                    # same-signal cascade frontier (RF signal as cascade trigger; only for rf)
                    if kind == "rf":
                        cpts = []
                        for t in [0.0] + sorted(set(float(x) for x in p_te), reverse=True) + [1.0]:
                            rt = {doc for doc, p in zip(te["doc_ids"], p_te) if p >= t}
                            sc_t, cpd_t = eval_routing(rt, cheap, exp, te["by_doc"], te["cost"],
                                                       te["gold_per_doc"], te["gold_stratum_map"],
                                                       te["doc_ids"], pay_cheap_always=True)
                            cpts.append({"threshold": t, "cost_per_doc": cpd_t, "f1": sc_t["f1"],
                                        "esc_rate": len(rt) / len(te["doc_ids"])})
                        r_out["rf_cascade_frontier"] = pareto(cpts)
                        cfr_min = None
                        for p in r_out["rf_cascade_frontier"]:
                            if p["f1"] >= target_te and (cfr_min is None or p["cost_per_doc"] < cfr_min["cost_per_doc"]):
                                cfr_min = p
                        r_out["rf_cascade_min_cost_to_target"] = cfr_min
                    pair_out["routers"][kind] = r_out
                print(f"  {pair:16s} train_pos={ytr.mean():.2f} test_pos={yte.mean():.2f} "
                      f"rf_auc={pair_out['routers'].get('rf', {}).get('auc_test')}")

    out_json = os.path.join(args.out_dir, "rq3_prerouting_2026-12-10.json")
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1)
    print(f"\nwrote {out_json}")
    return results


if __name__ == "__main__":
    main()
