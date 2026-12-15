#!/usr/bin/env python3
"""ExtractBench held-out pre-router, offline ($0). Same protocol as
review_latest_routing_2026-12-15.py: 20 splits seeds 20261214..33,
30 calibration docs, threshold from calibration OOF predictions, paper
rule (min cost s.t. calib F1 >= expensive-solo-calib - 0.02) and
max-F1 cost-tie. Pairs flash->sonnet, flash->gemini; RF/LR/TFIDF.
Merges into results/review_extent_2026-12-15.json under eb_prerouter_heldout.
Run: .venv/bin/python src/review_extent_eb_prerouter_2026-12-15.py
"""
import importlib.util, json, os, random, statistics, sys
from collections import defaultdict

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src")); os.chdir(BASE)
spec = importlib.util.spec_from_file_location(
    "off", os.path.join(BASE, "src", "offline_analyses_schema_2026-12-13.py"))
off = importlib.util.module_from_spec(spec); spec.loader.exec_module(off)
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

oj = json.load(open("results/offline_analyses_schema_2026-12-13.json"))
CPD = {m: oj["cost_latency"][f"extractbench/{m}"]["cost_per_doc"]
       for m in off.MODELS}
SEEDS = list(range(20261214, 20261234))

class FastDS:
    def __init__(self, name):
        self.docs = off.load_docs(name)
        self.doc_ids = [d["doc_id"] for d in self.docs]
        self.gold_per_doc = {d["doc_id"]: len(d["gold"]) for d in self.docs}
        self.pred, self.by_doc = {}, {}
        for m in off.MODELS:
            self.pred[m] = off.dedupe_first(off.load_rows(name, m))
            dd = defaultdict(dict)
            for (doc, key), r in self.pred[m].items():
                dd[doc][key] = r
            self.by_doc[m] = dict(dd)

ds = FastDS("extractbench")
print("loaded EB", len(ds.doc_ids), sum(ds.gold_per_doc.values()), flush=True)

def f1_of(tp, att, gold): return off.f1(tp, att, gold)[2]
def doc_f1(model, d):
    rows = ds.by_doc[model].get(d, {})
    return f1_of(sum(1 for r in rows.values() if r["correct"]),
                 len(rows), ds.gold_per_doc[d])
def solo_f1(model, docs):
    s = set(docs)
    pred = [r for (d, k), r in ds.pred[model].items() if d in s]
    return f1_of(sum(1 for r in pred if r["correct"]), len(pred),
                 sum(ds.gold_per_doc[d] for d in docs))

def make_router(kind, n_train):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=300, random_state=42,
                                      n_jobs=-1,
                                      class_weight="balanced_subsample")
    if kind == "lr":
        return Pipeline([("sc", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=1000,
                                                    class_weight="balanced",
                                                    random_state=42))])
    return Pipeline([("tf", TfidfVectorizer(max_features=3000,
                                            sublinear_tf=True, min_df=2)),
                     ("svd", TruncatedSVD(n_components=min(20, max(2, n_train - 1)),
                                          random_state=42)),
                     ("clf", LogisticRegression(max_iter=1000,
                                                class_weight="balanced",
                                                random_state=42))])

def routed_eval(cheap, exp, docs, routed):
    tp = att = 0
    for d in docs:
        rows = ds.by_doc[exp if d in routed else cheap].get(d, {})
        tp += sum(1 for r in rows.values() if r["correct"]); att += len(rows)
    esc = len(routed) / len(docs)
    cost = (1 - esc) * CPD[cheap] + esc * CPD[exp]
    return {"f1": f1_of(tp, att, sum(ds.gold_per_doc[d] for d in docs)),
            "esc_rate": esc, "cost_per_doc": cost,
            "cost_frac_exp_solo": cost / CPD[exp],
            "cost_frac_sonnet_solo": cost / CPD["sonnet"]}

def pick_threshold(cheap, exp, docs, probs, rule, target_f1):
    cands = []
    for t in [0.0] + sorted(set(float(p) for p in probs), reverse=True) + [1.0001]:
        routed = {d for d, p in zip(docs, probs) if p >= t}
        cands.append((t, routed_eval(cheap, exp, docs, routed)))
    if rule == "max_f1_costtie":
        return sorted(cands, key=lambda x: (-x[1]["f1"], x[1]["cost_per_doc"]))[0][0]
    ok = [(t, r) for t, r in cands if r["f1"] >= target_f1]
    return min(ok, key=lambda x: x[1]["cost_per_doc"])[0] if ok else 0.0

feats = {d["doc_id"]: off.extract_features(d["text"]) for d in ds.docs}
texts = {d["doc_id"]: d["text"] for d in ds.docs}
pre_held = {}
for cheap, exp in (("flash", "sonnet"), ("flash", "gemini")):
    key = f"extractbench {cheap}->{exp}"; pre_held[key] = {}
    y_all = {d: 1 if doc_f1(exp, d) > doc_f1(cheap, d) + 0.02 else 0
             for d in ds.doc_ids}
    for kind in ("rf", "lr", "tfidf"):
        split_rows = {rule: [] for rule in ("oof_paper_target", "oof_maxf1")}
        for seed in SEEDS:
            calib = random.Random(seed).sample(ds.doc_ids, 30)
            ev = [d for d in ds.doc_ids if d not in set(calib)]
            X = lambda docs: ([texts[d] for d in docs] if kind == "tfidf"
                              else np.array([feats[d] for d in docs], float))
            ytr = np.array([y_all[d] for d in calib])
            target = solo_f1(exp, calib) - 0.02
            if len(set(ytr.tolist())) < 2:
                oof = np.ones(len(calib)); p_ev = np.ones(len(ev))
            else:
                nsp = min(5, int(ytr.sum()), int((1 - ytr).sum()))
                cv = (StratifiedKFold(nsp, shuffle=True, random_state=42)
                      if nsp >= 2 else KFold(5, shuffle=True, random_state=42))
                oof = cross_val_predict(make_router(kind, len(calib)),
                                        X(calib), ytr, cv=cv,
                                        method="predict_proba")[:, 1]
                router = make_router(kind, len(calib)); router.fit(X(calib), ytr)
                p_ev = router.predict_proba(X(ev))[:, 1]
            y_ev = [y_all[d] for d in ev]
            auc_ev = (float(roc_auc_score(y_ev, p_ev))
                      if len(set(y_ev)) == 2 else None)
            for rule, pick in (("oof_paper_target", "paper_target"),
                               ("oof_maxf1", "max_f1_costtie")):
                t_star = pick_threshold(cheap, exp, calib, oof, pick, target)
                routed = {d for d, p in zip(ev, p_ev) if p >= t_star}
                r = routed_eval(cheap, exp, ev, routed)
                split_rows[rule].append({
                    "seed": seed, "threshold": float(t_star), **r,
                    "auc_eval": auc_ev,
                    "cheap_solo_eval_f1": solo_f1(cheap, ev),
                    "exp_solo_eval_f1": solo_f1(exp, ev),
                    "sonnet_solo_eval_f1": solo_f1("sonnet", ev)})
        for rule, rows in split_rows.items():
            agg = {"eval_f1_mean": statistics.mean(r["f1"] for r in rows),
                   "eval_f1_sd": statistics.pstdev([r["f1"] for r in rows]),
                   "cost_frac_exp_solo_mean": statistics.mean(
                       r["cost_frac_exp_solo"] for r in rows),
                   "cost_frac_sonnet_solo_mean": statistics.mean(
                       r["cost_frac_sonnet_solo"] for r in rows),
                   "esc_mean": statistics.mean(r["esc_rate"] for r in rows),
                   "auc_eval_mean": statistics.mean(
                       r["auc_eval"] for r in rows if r["auc_eval"] is not None),
                   "cheap_solo_eval_mean": statistics.mean(
                       r["cheap_solo_eval_f1"] for r in rows),
                   "exp_solo_eval_mean": statistics.mean(
                       r["exp_solo_eval_f1"] for r in rows),
                   "n_splits_deployable": sum(
                       r["f1"] >= r["exp_solo_eval_f1"] - 0.02
                       and r["cost_frac_exp_solo"] < 1 for r in rows),
                   "rows": rows}
            pre_held[key][f"{kind}/{rule}"] = agg
            print("EB pre-held", key, kind, rule, "F1", round(agg["eval_f1_mean"], 4),
                  "cheap", round(agg["cheap_solo_eval_mean"], 4),
                  "exp", round(agg["exp_solo_eval_mean"], 4),
                  "costfracExp", round(agg["cost_frac_exp_solo_mean"], 3),
                  "esc", round(agg["esc_mean"], 3),
                  "AUCev", round(agg["auc_eval_mean"], 3),
                  "deployable", agg["n_splits_deployable"], "/20", flush=True)

out = json.load(open("results/review_extent_2026-12-15.json"))
out["eb_prerouter_heldout"] = {
    "protocol": "20 splits seeds 20261214..33, 30 calibration docs, "
                "threshold from calibration OOF; paper rule = min cost s.t. "
                "calib F1 >= expensive-solo-calib - 0.02",
    "pairs": pre_held}
json.dump(out, open("results/review_extent_2026-12-15.json", "w"), indent=1)
print("merged into results/review_extent_2026-12-15.json")
