#!/usr/bin/env python3
"""Routing-signal numbers: CUAD first-span vs set-valued labels. Offline $0.

Agreement AUC + seed label flip replicate review_routing2_2026-12-16.py;
pre-router AUC replicates offline_analyses_schema_2026-12-13.run_prerouting.
All three originally label docs by per-doc F1 from stored `correct`, which
for CUAD is exact match to answers[0] (first-span). Set-valued variant:
CUAD TP = norm(pred) matches norm(any annotated span for that label);
attempted/gold denominators, scores, features, seeds unchanged.
Kleister/ExtractBench gold is single-valued, so unchanged there.
Writes results/routing_signal_setvalued_2026-12-16.json. No tex edits.
"""
import importlib.util, itertools, json, os, statistics, sys
from collections import defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE); sys.path.insert(0, os.path.join(BASE, "src"))
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

off = load_mod("off", os.path.join(BASE, "src", "offline_analyses_schema_2026-12-13.py"))
ab = load_mod("ab", os.path.join(BASE, "src", "run_legAB_2026-12-15.py"))
from step1_multipage_smoke import norm
from sklearn.metrics import roc_auc_score

# CUAD all annotated spans per (doc,label), 10-label gold only
allans = {}
for d in ab.load_all():
    for lab, _ in d["gold"]:
        allans[(d["doc_id"], lab)] = [norm(a) for a in d["all_answers"].get(lab, [])]

def set_correct(doc, key, pred):
    return norm(pred or "") in allans.get((doc, key), [])

# ---- load datasets exactly as review_routing2 FastDS (stored correct) ----
class FastDS:
    def __init__(self, name):
        self.name = name
        self.docs = off.load_docs(name)
        self.doc_ids = [d["doc_id"] for d in self.docs]
        self.gold_per_doc = {d["doc_id"]: len(d["gold"]) for d in self.docs}
        self.gold_val = {(d["doc_id"], k): v for d in self.docs for k, v in d["gold"]}
        self.ngold = sum(self.gold_per_doc.values())
        self.pred, self.by_doc = {}, {}
        for m in off.MODELS:
            self._add(m, off.load_rows(name, m))
        if name == "kleister":
            rows = []
            for r in off.load_rows(name, "sonnet"):
                r2 = dict(r)
                if r2["key"] in off.ALIAS: r2["key"] = off.ALIAS[r2["key"]]
                gv = self.gold_val.get((r2["doc"], r2["key"]))
                r2["correct"] = bool(gv is not None and norm(r2.get("pred", "")) == norm(gv))
                rows.append(r2)
            self._add("sonnet_alias", rows)
    def _add(self, model, rows):
        self.pred[model] = off.dedupe_first(rows)
        dd = defaultdict(dict)
        for (doc, key), r in self.pred[model].items(): dd[doc][key] = r
        self.by_doc[model] = dict(dd)

data = {n: FastDS(n) for n in off.DATASETS}
cuad = data["cuad"]
# sanity: set-valued TP >= first-span TP, and gold first span in allans
assert all(norm(v) in allans[(d, k)] for (d, k), v in cuad.gold_val.items())

def doc_f1(ds, model, d, setvalued=False):
    rows = ds.by_doc[model].get(d, {})
    if setvalued and ds.name == "cuad":
        tp = sum(1 for k, r in rows.items() if set_correct(d, k, r.get("pred", "")))
    else:
        tp = sum(1 for r in rows.values() if r["correct"])
    return off.f1(tp, len(rows), ds.gold_per_doc[d])[2]

def labels(ds, cheap, exp, setvalued):
    return [1 if doc_f1(ds, exp, d, setvalued) > doc_f1(ds, cheap, d, setvalued) + 0.02 else 0
            for d in ds.doc_ids]

# ---- 1. agreement AUC (CUAD) + min-conf AUC on same labels ----
def agreement_scores(ds, cheap):
    others = [m for m in off.CHEAP if m != cheap]
    mean_agr = {}
    for d in ds.doc_ids:
        crows = ds.by_doc[cheap].get(d, {})
        if not crows: mean_agr[d] = 0.0; continue
        per_other = []
        for m in others:
            orows = ds.by_doc[m].get(d, {})
            hits = sum(1 for k, cr in crows.items()
                       if k in orows and norm(orows[k].get("pred", "")) == norm(cr.get("pred", "")))
            per_other.append(hits / len(crows))
        mean_agr[d] = statistics.mean(per_other)
    return mean_agr

agr = {}
for sv in (False, True):
    per, aucs, mcs = {}, [], []
    for cheap in off.CHEAP:
        ma = agreement_scores(cuad, cheap)
        s_dis = [1 - ma[d] for d in cuad.doc_ids]
        s_mc = [-(min((off.conf_of(r) for r in cuad.by_doc[cheap].get(d, {}).values()), default=-1))
                for d in cuad.doc_ids]
        for exp in off.EXPENSIVE:
            y = labels(cuad, cheap, exp, sv)
            e = {"auc_agreement": float(roc_auc_score(y, s_dis)),
                 "auc_neg_min_conf": float(roc_auc_score(y, s_mc)), "n_pos": sum(y)}
            per[f"{cheap}->{exp}"] = e; aucs.append(e["auc_agreement"]); mcs.append(e["auc_neg_min_conf"])
    agr["setvalued" if sv else "first_span"] = {
        "per_pair": per,
        "agreement_auc_range": [min(aucs), max(aucs)], "agreement_auc_mean": statistics.mean(aucs),
        "minconf_auc_range": [min(mcs), max(mcs)], "minconf_auc_mean": statistics.mean(mcs)}
print("AGR first", agr["first_span"]["agreement_auc_range"], agr["first_span"]["agreement_auc_mean"])
print("AGR set  ", agr["setvalued"]["agreement_auc_range"], agr["setvalued"]["agreement_auc_mean"])
print("MC  first", agr["first_span"]["minconf_auc_range"], "set", agr["setvalued"]["minconf_auc_range"])

# ---- 2. seed label flip (CUAD cheap x3, expensive run1) ----
seed_by_doc = {}
for cheap in off.CHEAP:
    runs = [cuad.by_doc[cheap]]
    for s in (2, 3):
        rows = [json.loads(l) for l in open(f"results/{off.MODELS[cheap]}_test102_fulltext_schema_seed{s}.jsonl") if l.strip()]
        dd = defaultdict(dict)
        for (doc, key), r in off.dedupe_first(rows).items(): dd[doc][key] = r
        runs.append(dict(dd))
    seed_by_doc[cheap] = runs

def run_f1(by_doc, d, sv):
    rows = by_doc.get(d, {})
    tp = (sum(1 for k, r in rows.items() if set_correct(d, k, r.get("pred", ""))) if sv
          else sum(1 for r in rows.values() if r["correct"]))
    return off.f1(tp, len(rows), cuad.gold_per_doc[d])[2]

flip = {}
for sv in (False, True):
    per, anys, pairs = {}, [], []
    for cheap in off.CHEAP:
        cheap_f1 = [[run_f1(bd, d, sv) for d in cuad.doc_ids] for bd in seed_by_doc[cheap]]
        for exp in off.EXPENSIVE:
            exp_f1 = [doc_f1(cuad, exp, d, sv) for d in cuad.doc_ids]
            labs = [[1 if exp_f1[i] > cheap_f1[s][i] + 0.02 else 0 for i in range(102)] for s in range(3)]
            any_flip = statistics.mean(1 if len({labs[s][i] for s in range(3)}) > 1 else 0 for i in range(102))
            pf = {f"seed{a+1}-seed{b+1}": statistics.mean(labs[a][i] != labs[b][i] for i in range(102))
                  for a, b in ((0, 1), (0, 2), (1, 2))}
            e = {"any_flip_rate": any_flip, "n_docs_any_flip": round(any_flip * 102),
                 "pairwise_flip_rates": pf, "mean_pairwise_flip": statistics.mean(pf.values()),
                 "pos_rate_per_seed": [statistics.mean(l) for l in labs]}
            per[f"{cheap}->{exp}"] = e; anys.append(any_flip); pairs.append(e["mean_pairwise_flip"])
    flip["setvalued" if sv else "first_span"] = {
        "per_pair": per, "any_flip_range": [min(anys), max(anys)],
        "any_flip_mean": statistics.mean(anys),
        "mean_pairwise_range": [min(pairs), max(pairs)],
        "mean_pairwise_mean": statistics.mean(pairs)}
print("FLIP first any", flip["first_span"]["any_flip_range"], flip["first_span"]["any_flip_mean"])
print("FLIP set   any", flip["setvalued"]["any_flip_range"], flip["setvalued"]["any_flip_mean"])

# ---- 3. pre-router AUC: rerun only CUAD directions, reuse kleister<->EB ----
# (copy of off.run_prerouting loop; CUAD correct := set-valued, others untouched)
full = {n: off.DS(n) for n in off.DATASETS}
for m in list(full["cuad"].pred):
    for (doc, key), r in full["cuad"].pred[m].items():
        r["correct"] = set_correct(doc, key, r.get("pred", ""))

def run_prerouting_cuad(data):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD
    feats = {name: {d["doc_id"]: off.extract_features(d["text"]) for d in data[name].docs}
             for name in off.DATASETS}
    texts = {name: {d["doc_id"]: d["text"] for d in data[name].docs} for name in off.DATASETS}
    agg = {(name, m): off.doc_aggregates(data[name], m) for name in off.DATASETS for m in off.MODELS}
    base_f1 = {(name, m): data[name].score(data[name].pred[m])["f1"]
               for name in off.DATASETS for m in off.MODELS}
    def doc_f1_map(name, model):
        ds = data[name]; out = {}
        for d in ds.doc_ids:
            tp, att = agg[(name, model)][d]
            out[d] = off.f1(tp, att, ds.gold_per_doc[d])[2]
        return out
    def make_router(kind):
        if kind == "rf":
            return RandomForestClassifier(n_estimators=300, random_state=off.SEED,
                                          n_jobs=-1, class_weight="balanced_subsample")
        if kind == "lr":
            return Pipeline([("sc", StandardScaler()),
                             ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                                        random_state=off.SEED))])
        return Pipeline([("tf", TfidfVectorizer(max_features=3000, sublinear_tf=True, min_df=2)),
                         ("svd", TruncatedSVD(n_components=50, random_state=off.SEED)),
                         ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                                    random_state=off.SEED))])
    out = {}
    for train_ds in off.DATASETS:
        for test_ds in off.DATASETS:
            if train_ds == test_ds or "cuad" not in (train_ds, test_ds): continue
            direction = f"{train_ds}->{test_ds}"
            tr, te = data[train_ds], data[test_ds]
            Xtr = np.array([feats[train_ds][i] for i in tr.doc_ids], dtype=float)
            Xte = np.array([feats[test_ds][i] for i in te.doc_ids], dtype=float)
            Ttr = [texts[train_ds][i] for i in tr.doc_ids]
            Tte = [texts[test_ds][i] for i in te.doc_ids]
            dir_out = {}; out[direction] = dir_out
            for cheap in off.CHEAP:
                for exp in off.EXPENSIVE:
                    pair = f"{cheap}->{exp}"
                    f1c_tr, f1e_tr = doc_f1_map(train_ds, cheap), doc_f1_map(train_ds, exp)
                    f1c_te, f1e_te = doc_f1_map(test_ds, cheap), doc_f1_map(test_ds, exp)
                    ytr = np.array([1 if f1e_tr[i] - f1c_tr[i] > off.TAU else 0 for i in tr.doc_ids], dtype=int)
                    yte = np.array([1 if f1e_te[i] - f1c_te[i] > off.TAU else 0 for i in te.doc_ids], dtype=int)
                    pair_out = {"train_pos_rate": float(ytr.mean()), "test_pos_rate": float(yte.mean()),
                                "cheap_f1_test": base_f1[(test_ds, cheap)],
                                "exp_f1_test": base_f1[(test_ds, exp)], "routers": {}}
                    dir_out[pair] = pair_out
                    for kind in ("rf", "lr", "tfidf"):
                        Xtr_k = Ttr if kind == "tfidf" else Xtr
                        Xte_k = Tte if kind == "tfidf" else Xte
                        n_pos, n_neg = int(ytr.sum()), len(ytr) - int(ytr.sum())
                        n_splits = min(5, n_pos, n_neg); r_out = {}
                        if n_splits < 2:
                            r_out["error"] = f"minority class too small (pos={n_pos})"
                            pair_out["routers"][kind] = r_out; continue
                        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=off.SEED)
                        oof = cross_val_predict(make_router(kind), Xtr_k, ytr, cv=cv,
                                                method="predict_proba")[:, 1]
                        r_out["cv_auc_train_reference"] = float(roc_auc_score(ytr, oof))
                        router = make_router(kind); router.fit(Xtr_k, ytr)
                        p_te = router.predict_proba(Xte_k)[:, 1]
                        r_out["auc_test"] = (float(roc_auc_score(yte, p_te))
                                             if len(set(yte.tolist())) == 2 else None)
                        pair_out["routers"][kind] = r_out
            print(f"[prerouting setvalued {direction}] done", flush=True)
    return out

oj = json.load(open("results/offline_analyses_schema_2026-12-13.json"))
set_dirs = dict(oj["prerouting"]["directions"])  # kleister<->EB unchanged
set_dirs.update(run_prerouting_cuad(full))
pre_set = {"directions": set_dirs}

def agg_pre(directions):
    out = {}
    for kind in ("rf", "lr", "tfidf"):
        cross, within = [], []
        for pairs in directions.values():
            for pv in pairs.values():
                r = pv["routers"].get(kind, {})
                if r.get("auc_test") is not None: cross.append(r["auc_test"])
                if r.get("cv_auc_train_reference") is not None: within.append(r["cv_auc_train_reference"])
        out[kind] = {"cross_dataset_mean": statistics.mean(cross), "n_cross": len(cross),
                     "within_dataset_cv_mean": statistics.mean(within),
                     "within_range": [min(within), max(within)]}
    return out

pre = {"first_span": agg_pre(oj["prerouting"]["directions"]),
       "setvalued": agg_pre(pre_set["directions"]),
       "setvalued_directions": pre_set["directions"]}
print("PRE first", {k: (round(v["cross_dataset_mean"], 3), round(v["within_dataset_cv_mean"], 3)) for k, v in pre["first_span"].items()})
print("PRE set  ", {k: (round(v["cross_dataset_mean"], 3), round(v["within_dataset_cv_mean"], 3)) for k, v in pre["setvalued"].items()})

out = {"note": "CUAD labels from per-doc F1; first_span = stored correct (answers[0]); "
               "setvalued = norm(pred) matches any annotated span, same attempted/gold. "
               "Kleister/ExtractBench single-valued gold, unchanged.",
       "agreement_auc_cuad": agr, "seed_label_flip_cuad": flip, "prerouter_auc": pre}
json.dump(out, open("results/routing_signal_setvalued_2026-12-16.json", "w"), indent=1)
print("wrote results/routing_signal_setvalued_2026-12-16.json")
