#!/usr/bin/env python3
"""Latest-review offline verification (2026-12-15). $0, no API, no tex edits.

W5 routing:
  - AUC of doc-min cheap confidence (score = -min conf) for the pre-routing
    label (expensive per-doc F1 > cheap per-doc F1 + 0.02), all cheap x
    expensive pairs per dataset (+ Kleister sonnet_alias), pooled across
    datasets. Untrained score: cross-dataset AUC = per-target-dataset AUC.
  - Pre-router held-out operating points, same splits as cascade held-out
    (review5: 20 splits, seeds 20261214..20261233, 30 calibration docs,
    eval = rest). Routers RF/LR/TFIDF (19 doc features / TF-IDF->SVD,
    SVD capped at 20 for 30-doc training). Threshold from calibration
    out-of-fold predictions, two rules: paper rule (min cost s.t. calib
    F1 >= expensive-solo-calib F1 - 0.02) and max-F1 cost-tie (cascade
    held-out comparability). Pre-router cost: cheap only on unrouted,
    expensive only on routed (one call/doc).
W6 probe: exact McNemar p (control vs identical, control vs conflicting,
  7 models) recomputed from stored rows; Holm across 14 and across the
  7 conflicting only.
W8 checks: ECE max attribution, Table 5 (cascade) Kleister %solo
  denominators, Table 6 (human) T80 routed fractions vs offline json.

Inputs: results/*_fulltext_schema.jsonl (current schema/full-text protocol;
src/rq3_routing.py + rq3_prerouting.py are the superseded Dec-10 truncated
12k protocol), results/offline_analyses_schema_2026-12-13.json (costs,
calibration, human), probe manifest + probe_*_schema_fulltext.jsonl.
Writes results/review_latest_routing_2026-12-15.json.
Run from repo root: .venv/bin/python src/review_latest_routing_2026-12-15.py
"""
import importlib.util, json, math, os, random, statistics, sys
from collections import defaultdict

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src")); os.chdir(BASE)
spec = importlib.util.spec_from_file_location(
    "off", os.path.join(BASE, "src", "offline_analyses_schema_2026-12-13.py"))
off = importlib.util.module_from_spec(spec); spec.loader.exec_module(off)
from step1_multipage_smoke import norm
import numpy as np
from sklearn.metrics import roc_auc_score

oj = json.load(open("results/offline_analyses_schema_2026-12-13.json"))
CPD = {(ds, m): oj["cost_latency"][f"{ds}/{m}"]["cost_per_doc"]
       for ds in off.DATASETS for m in off.MODELS}
SEEDS = list(range(20261214, 20261234))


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
            self.pred[m] = off.dedupe_first(off.load_rows(name, m))
            dd = defaultdict(dict)
            for (doc, key), r in self.pred[m].items():
                dd[doc][key] = r
            self.by_doc[m] = dict(dd)
        if name == "kleister":
            rows = []
            for r in off.load_rows(name, "sonnet"):
                r2 = dict(r)
                if r2["key"] in off.ALIAS:
                    r2["key"] = off.ALIAS[r2["key"]]
                gv = self.gold_val.get((r2["doc"], r2["key"]))
                r2["correct"] = bool(gv is not None
                                     and norm(r2.get("pred", "")) == norm(gv))
                rows.append(r2)
            self.pred["sonnet_alias"] = off.dedupe_first(rows)
            dd = defaultdict(dict)
            for (doc, key), r in self.pred["sonnet_alias"].items():
                dd[doc][key] = r
            self.by_doc["sonnet_alias"] = dict(dd)


data = {n: FastDS(n) for n in off.DATASETS}
print("loaded", {n: (len(data[n].doc_ids), data[n].ngold) for n in data}, flush=True)


def f1_of(tp, att, gold):
    return off.f1(tp, att, gold)[2]


def doc_f1(ds, model, d):
    rows = ds.by_doc[model].get(d, {})
    return f1_of(sum(1 for r in rows.values() if r["correct"]),
                 len(rows), ds.gold_per_doc[d])


def solo_f1(ds, model, docs):
    s = set(docs)
    pred = [r for (d, k), r in ds.pred[model].items() if d in s]
    return f1_of(sum(1 for r in pred if r["correct"]), len(pred),
                 sum(ds.gold_per_doc[d] for d in docs))


def min_conf(ds, model, d):
    rows = ds.by_doc[model].get(d, {})
    return min((off.conf_of(r) for r in rows.values()), default=-1)


# ------------------------------------------------------------------ W5 AUC
MAIN_PAIRS = {("cuad", "qwen", "sonnet"), ("cuad", "haiku", "sonnet"),
              ("extractbench", "flash", "sonnet"),
              ("extractbench", "flash", "gemini"),
              ("kleister", "flash", "sonnet_alias"),
              ("kleister", "haiku", "sonnet_alias")}
auc_out = {"label": "expensive per-doc F1 > cheap per-doc F1 + 0.02 "
                    "(deduped preds, exact tier)",
           "score": "-min cheap field confidence (no cheap rows => min=-1); "
                    "also frac of cheap fields with conf<95",
           "note": "untrained score, so cross-dataset AUC equals the "
                   "per-target-dataset AUC; pooled AUC mixes datasets with "
                   "different label base rates and is reported with that caveat",
           "per_dataset_pair": {}, "means": {}, "main_pairs": {}}
all_aucs, pooled = defaultdict(list), defaultdict(lambda: ([], []))
for ds_name in off.DATASETS:
    ds = data[ds_name]
    exps = list(off.EXPENSIVE) + (["sonnet_alias"] if ds_name == "kleister" else [])
    auc_out["per_dataset_pair"][ds_name] = {}
    for cheap in off.CHEAP:
        for exp in exps:
            y = [1 if doc_f1(ds, exp, d) > doc_f1(ds, cheap, d) + 0.02 else 0
                 for d in ds.doc_ids]
            s_min = [-min_conf(ds, cheap, d) for d in ds.doc_ids]
            s_frac = []
            for d in ds.doc_ids:
                rows = ds.by_doc[cheap].get(d, {})
                s_frac.append(sum(1 for r in rows.values()
                                  if off.conf_of(r) < 95) / len(rows) if rows else 1.0)
            entry = {"auc_neg_min_conf": float(roc_auc_score(y, s_min)),
                     "auc_frac_below95": float(roc_auc_score(y, s_frac)),
                     "pos_rate": statistics.mean(y), "n_pos": sum(y),
                     "n_docs": len(y)}
            auc_out["per_dataset_pair"][ds_name][f"{cheap}->{exp}"] = entry
            if exp != "sonnet_alias":
                all_aucs[ds_name].append(entry["auc_neg_min_conf"])
                pooled[f"{cheap}->{exp}"][0].extend(y)
                pooled[f"{cheap}->{exp}"][1].extend(s_min)
            if (ds_name, cheap, exp) in MAIN_PAIRS:
                auc_out["main_pairs"][f"{ds_name} {cheap}->{exp}"] = entry
    auc_out["means"][ds_name] = statistics.mean(all_aucs[ds_name])
auc_out["means"]["all_datasets_all_12pairs"] = statistics.mean(
    [a for v in all_aucs.values() for a in v])
auc_out["pooled_across_datasets_by_pair"] = {
    p: {"auc_neg_min_conf_pooled": float(roc_auc_score(y, s)), "n": len(y),
        "pos_rate": statistics.mean(y)} for p, (y, s) in pooled.items()}
# pre-router AUC reference from offline json
pre_auc = {}
for kind in ("rf", "lr", "tfidf"):
    cross, within = [], []
    for pairs in oj["prerouting"]["directions"].values():
        for pv in pairs.values():
            r = pv["routers"].get(kind, {})
            if r.get("auc_test") is not None:
                cross.append(r["auc_test"])
            if r.get("cv_auc_train_reference") is not None:
                within.append(r["cv_auc_train_reference"])
    pre_auc[kind] = {"cross_dataset_mean": statistics.mean(cross),
                     "n_cross": len(cross),
                     "within_dataset_cv_mean": statistics.mean(within),
                     "within_range": [min(within), max(within)]}
auc_out["prerouter_aucs_from_offline_json"] = pre_auc
print("W5 min-conf AUC means", {k: round(v, 3) for k, v in auc_out["means"].items()})
for k, v in auc_out["main_pairs"].items():
    print("  main", k, "AUC", round(v["auc_neg_min_conf"], 3),
          "frac95", round(v["auc_frac_below95"], 3),
          "pos", f"{v['n_pos']}/{v['n_docs']}")
print("W5 pooled", {p: round(v["auc_neg_min_conf_pooled"], 3)
                    for p, v in auc_out["pooled_across_datasets_by_pair"].items()})
print("W5 prerouter AUCs", {k: (round(v["cross_dataset_mean"], 3),
                                round(v["within_dataset_cv_mean"], 3))
                            for k, v in pre_auc.items()})

# ------------------------------------------------- W5 pre-router held-out
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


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


def routed_eval(ds_name, cheap, exp, docs, routed):
    ds = data[ds_name]
    tp = att = 0
    for d in docs:
        rows = ds.by_doc[exp if d in routed else cheap].get(d, {})
        tp += sum(1 for r in rows.values() if r["correct"])
        att += len(rows)
    esc = len(routed) / len(docs)
    exp_key = "sonnet" if exp == "sonnet_alias" else exp
    cost = (1 - esc) * CPD[(ds_name, cheap)] + esc * CPD[(ds_name, exp_key)]
    return {"f1": f1_of(tp, att, sum(ds.gold_per_doc[d] for d in docs)),
            "esc_rate": esc, "cost_per_doc": cost,
            "cost_frac_exp_solo": cost / CPD[(ds_name, exp_key)],
            "cost_frac_sonnet_solo": cost / CPD[(ds_name, "sonnet")]}


def pick_threshold(ds_name, cheap, exp, docs, probs, rule, target_f1):
    cands = []
    for t in [0.0] + sorted(set(float(p) for p in probs), reverse=True) + [1.0001]:
        routed = {d for d, p in zip(docs, probs) if p >= t}
        cands.append((t, routed_eval(ds_name, cheap, exp, docs, routed)))
    if rule == "max_f1_costtie":
        return sorted(cands, key=lambda x: (-x[1]["f1"],
                                            x[1]["cost_per_doc"]))[0][0]
    ok = [(t, r) for t, r in cands if r["f1"] >= target_f1]
    return min(ok, key=lambda x: x[1]["cost_per_doc"])[0] if ok else 0.0


feats = {n: {d["doc_id"]: off.extract_features(d["text"]) for d in data[n].docs}
         for n in off.DATASETS}
texts = {n: {d["doc_id"]: d["text"] for d in data[n].docs} for n in off.DATASETS}
pre_held = {}
for ds_name, cheap, exp in sorted(MAIN_PAIRS):
    ds = data[ds_name]
    key = f"{ds_name} {cheap}->{exp}"
    pre_held[key] = {}
    y_all = {d: 1 if doc_f1(ds, exp, d) > doc_f1(ds, cheap, d) + 0.02 else 0
             for d in ds.doc_ids}
    for kind in ("rf", "lr", "tfidf"):
        split_rows = {rule: [] for rule in ("oof_paper_target", "oof_maxf1")}
        for seed in SEEDS:
            calib = random.Random(seed).sample(ds.doc_ids, 30)
            ev = [d for d in ds.doc_ids if d not in set(calib)]
            X = lambda docs: ([texts[ds_name][d] for d in docs]
                              if kind == "tfidf" else
                              np.array([feats[ds_name][d] for d in docs], float))
            ytr = np.array([y_all[d] for d in calib])
            target = solo_f1(ds, exp, calib) - 0.02
            if len(set(ytr.tolist())) < 2:
                oof = np.ones(len(calib)); p_ev = np.ones(len(ev))
            else:
                nsp = min(5, int(ytr.sum()), int((1 - ytr).sum()))
                cv = (StratifiedKFold(nsp, shuffle=True, random_state=42)
                      if nsp >= 2 else KFold(5, shuffle=True, random_state=42))
                oof = cross_val_predict(make_router(kind, len(calib)),
                                        X(calib), ytr, cv=cv,
                                        method="predict_proba")[:, 1]
                router = make_router(kind, len(calib))
                router.fit(X(calib), ytr)
                p_ev = router.predict_proba(X(ev))[:, 1]
            y_ev = [y_all[d] for d in ev]
            auc_ev = (float(roc_auc_score(y_ev, p_ev))
                      if len(set(y_ev)) == 2 else None)
            for rule, pick in (("oof_paper_target", "paper_target"),
                               ("oof_maxf1", "max_f1_costtie")):
                t_star = pick_threshold(ds_name, cheap, exp, calib, oof,
                                        pick, target)
                routed = {d for d, p in zip(ev, p_ev) if p >= t_star}
                r = routed_eval(ds_name, cheap, exp, ev, routed)
                split_rows[rule].append({
                    "seed": seed, "threshold": float(t_star), **r,
                    "auc_eval": auc_ev,
                    "cheap_solo_eval_f1": solo_f1(ds, cheap, ev),
                    "exp_solo_eval_f1": solo_f1(ds, exp, ev),
                    "sonnet_solo_eval_f1": solo_f1(ds, "sonnet", ev)})
        for rule, rows in split_rows.items():
            agg = {"eval_f1_mean": statistics.mean(r["f1"] for r in rows),
                   "eval_f1_sd": statistics.pstdev([r["f1"] for r in rows]),
                   "cost_per_doc_mean": statistics.mean(
                       r["cost_per_doc"] for r in rows),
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
                   "n_splits_deployable_exp_minus0p02_below_exp_cost": sum(
                       r["f1"] >= r["exp_solo_eval_f1"] - 0.02
                       and r["cost_frac_exp_solo"] < 1 for r in rows),
                   "n_splits_cost_ge_exp_solo": sum(
                       r["cost_frac_exp_solo"] >= 1 for r in rows),
                   "rows": rows}
            pre_held[key][f"{kind}/{rule}"] = agg
            print("pre-held", key, kind, rule, "F1",
                  round(agg["eval_f1_mean"], 4), "costfracExp",
                  round(agg["cost_frac_exp_solo_mean"], 3), "esc",
                  round(agg["esc_mean"], 3), "AUCev",
                  round(agg["auc_eval_mean"], 3), "deployable",
                  agg["n_splits_deployable_exp_minus0p02_below_exp_cost"], "/20",
                  flush=True)

# ------------------------------------------------------------------ W6 probe
MODELS7 = {"mini": "openrouter_openai_gpt-5-mini",
           "haiku": "openrouter_anthropic_claude-haiku-4.5",
           "flash": "openrouter_google_gemini-3-flash-preview",
           "qwen": "openrouter_qwen_qwen3-235b-a22b-2507",
           "sonnet": "openrouter_anthropic_claude-sonnet-4.5",
           "gpt5": "openrouter_openai_gpt-5",
           "gemini": "openrouter_google_gemini-3.1-pro-preview"}


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def target_map(path, arm=None):
    outm = {}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        doc = r["doc"].replace(f"cuad-probe-{arm}-", "") if arm else r["doc"]
        key = (doc, r["key"])
        prev = outm.get(key)
        if prev is None or (r["correct"] and not prev[0]):
            outm[key] = (bool(r["correct"]), r["pred"])
    return outm


man = json.load(open("results/probe_schema_fulltext_manifest.json"))
probe, tests = {}, []
for short, prefix in MODELS7.items():
    ctrl = target_map(f"results/{prefix}_test102_fulltext_schema.jsonl")
    entry, per_doc = {}, {}
    for arm in ("control", "identical", "conflicting"):
        mp = ctrl if arm == "control" else target_map(
            f"results/{prefix}_probe_{arm}_schema_fulltext.jsonl", arm)
        ok = picks = missed = 0
        per_doc[arm] = []
        for m in man:
            got = mp.get((m["source_doc"], m["field"]))
            if got is None:
                missed += 1; per_doc[arm].append(False); continue
            correct, pred = got
            per_doc[arm].append(correct); ok += correct
            if (arm == "conflicting" and not correct
                    and norm(pred) == norm(m["injected_value"])):
                picks += 1
        entry[arm] = {"correct": ok, "n": len(man), "picks": picks,
                      "missed": missed}
    for arm in ("identical", "conflicting"):
        a, b_ = per_doc["control"], per_doc[arm]
        b = sum(1 for x, y in zip(a, b_) if x and not y)
        c = sum(1 for x, y in zip(a, b_) if y and not x)
        p = mcnemar_p(b, c)
        tests.append((short, arm, p))
        entry[arm].update({"mcnemar_b_control_only": b,
                           "mcnemar_c_arm_only": c, "mcnemar_exact_p": p})
    probe[short] = entry
    print("probe", short, {a: entry[a]["correct"] for a in entry},
          "id p", round(entry["identical"]["mcnemar_exact_p"], 4),
          "conf p", entry["conflicting"]["mcnemar_exact_p"])


def holm(test_list):
    order = sorted(test_list, key=lambda x: x[1])
    m = len(order)
    adj, running = {}, 0.0
    for i, (name, p) in enumerate(order):
        running = max(running, (m - i) * p)
        adj[name] = min(1.0, running)
    return adj


holm14 = holm([(f"{m}/{a}", p) for m, a, p in tests])
holm7 = holm([(m, p) for m, a, p in tests if a == "conflicting"])
for m, a, p in tests:
    probe[m][a]["holm_p_14tests"] = holm14[f"{m}/{a}"]
    if a == "conflicting":
        probe[m][a]["holm_p_7conflicting_only"] = holm7[m]
print("Holm14:", {k: round(v, 5) for k, v in sorted(holm14.items(),
                                                    key=lambda x: x[1])})

# ------------------------------------------------------------------ W8 checks
ece_all = [(v["ece_8bin"], ds, m) for ds, models in oj["calibration"].items()
           for m, v in models.items()]
ece_all.sort(reverse=True)
w8 = {
    "ece_max_top5": [{"ece_8bin": e, "dataset": ds, "model": m}
                     for e, ds, m in ece_all[:5]],
    "ece_cuad_sonnet": oj["calibration"]["cuad"]["sonnet"]["ece_8bin"],
    "table5_kleister": {
        "flash_cost_per_doc": CPD[("kleister", "flash")],
        "sonnet_cost_per_doc": CPD[("kleister", "sonnet")],
        "flash_alone_pct_of_sonnet_solo": 100 * CPD[("kleister", "flash")]
        / CPD[("kleister", "sonnet")],
        "haiku_sonnetT100_cost_per_doc": CPD[("kleister", "haiku")]
        + CPD[("kleister", "sonnet")],
        "haiku_sonnetT100_pct_of_sonnet_solo": 100 * (
            CPD[("kleister", "haiku")] + CPD[("kleister", "sonnet")])
        / CPD[("kleister", "sonnet")]},
    "table6_t80_human_rate": {
        f"{ds}/{m}": oj["human"][ds][m]["field"]["80"]["human_rate"]
        for ds, m in (("cuad", "qwen"), ("cuad", "sonnet"),
                      ("kleister", "flash"), ("kleister", "gemini"),
                      ("extractbench", "flash"), ("extractbench", "sonnet"))},
}
print("W8 ECE top", w8["ece_max_top5"][0], "cuad sonnet ECE",
      round(w8["ece_cuad_sonnet"], 4))
print("W8 table5 kleister", {k: round(v, 4)
                             for k, v in w8["table5_kleister"].items()})

out = {"meta": {"date": "2026-12-15", "api_calls": 0, "tex_edits": 0,
                "protocol": "schema prompt, full text, deduped preds, exact tier",
                "superseded_scripts": "src/rq3_routing.py + rq3_prerouting.py "
                "are Dec-10 truncated-12k protocol; current numbers from "
                "src/offline_analyses_schema_2026-12-13.py outputs",
                "heldout": "20 splits seeds 20261214..20261233, 30 calib docs "
                           "(same splits as cascade held-out, review5)"},
       "W5_min_conf_auc": auc_out,
       "W5_prerouter_heldout_30cal": pre_held,
       "W6_probe": {"probe": probe, "holm_14": holm14,
                    "holm_7_conflicting_only": holm7},
       "W8_checks": w8}
json.dump(out, open("results/review_latest_routing_2026-12-15.json", "w"),
          indent=1)
print("wrote results/review_latest_routing_2026-12-15.json")
