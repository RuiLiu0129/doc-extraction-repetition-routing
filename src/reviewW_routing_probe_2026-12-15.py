#!/usr/bin/env python3
"""Review-W offline verification (2026-12-15). $0, no API calls, read-only inputs.

W5 cascade cost / non-inferiority / field-count / fraction-vs-any trigger
   (held-out, 20 splits x 30 calibration docs, seeds 20261214..20261233,
   same splits/protocol as src/review5_analyses_2026-12-14.py) / latency.
W6 doc-min-cheap-confidence AUC for the pre-routing label
   (expensive doc F1 > cheap doc F1 + 0.02) within/across datasets;
   pre-router held-out operating points at 30-doc calibration.
W7 probe McNemar p-values (7 models x identical/conflicting = 14),
   Holm correction, paired-diff CIs, probe-design verification.

Writes results/reviewW_routing_probe_2026-12-15.json (new file).
Run: .venv/bin/python src/reviewW_routing_probe_2026-12-15.py
"""
import importlib.util, json, math, os, random, re, statistics, sys
from collections import Counter, defaultdict

os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src")); os.chdir(BASE)
spec = importlib.util.spec_from_file_location(
    "off", os.path.join(BASE, "src", "offline_analyses_schema_2026-12-13.py"))
off = importlib.util.module_from_spec(spec); spec.loader.exec_module(off)
from step1_multipage_smoke import norm
from probe_injected_conflict import find_sentence
import numpy as np
from sklearn.metrics import roc_auc_score

out = {"meta": {"date": "2026-12-15", "api_calls": 0,
                "inputs": ["results/*_fulltext_schema.jsonl (7 models x 3 datasets)",
                           "results/offline_analyses_schema_2026-12-13.json (costs/latency/prerouting)",
                           "results/review_fixes_2026-12-13.json (cascade bootstrap CI)",
                           "results/review5_analyses_2026-12-14.json (held-out multisplit)",
                           "results/probe_schema_fulltext_manifest.json + probe_*_schema_fulltext.jsonl",
                           "results/probe_docs_schema_fulltext.json"],
                "heldout_protocol": "20 splits, seeds 20261214..20261233, 30 calibration docs, "
                                    "eval = rest; T in {80,85,90,95,98} by max calibration micro-F1 "
                                    "(review5 protocol)"}}
class FastDS:
    """Gold counts + deduped predictions only (no strata norm-counting)."""
    def __init__(self, name):
        self.name = name
        self.docs = off.load_docs(name)
        self.doc_ids = [d["doc_id"] for d in self.docs]
        self.gold_per_doc = {d["doc_id"]: len(d["gold"]) for d in self.docs}
        self.ngold = sum(self.gold_per_doc.values())
        self.pred, self.by_doc = {}, {}
        for m in off.MODELS:
            self.pred[m] = off.dedupe_first(off.load_rows(name, m))
            dd = defaultdict(dict)
            for (doc, key), r in self.pred[m].items(): dd[doc][key] = r
            self.by_doc[m] = dict(dd)
data = {n: FastDS(n) for n in off.DATASETS}
print("loaded", {n: (len(data[n].doc_ids), data[n].ngold) for n in data}, flush=True)
oj = json.load(open("results/offline_analyses_schema_2026-12-13.json"))
CPD = {(ds, m): oj["cost_latency"][f"{ds}/{m}"]["cost_per_doc"]
       for ds in off.DATASETS for m in off.MODELS}
SEEDS = list(range(20261214, 20261234))

def f1_of(tp, att, gold): return off.f1(tp, att, gold)[2]

# ---------------------------------------------------------------- cascade core
def cascade_pred(ds, cheap, exp, T, docs, phi=0.0):
    """Field-level cascade. Trigger: fraction of cheap fields with conf<T
    strictly exceeds phi (phi=0 => any-below-T, the paper's trigger).
    Escalated: sub-T/missing fields take expensive value (paper's rule)."""
    final, n_esc = {}, 0
    for d in docs:
        crows = ds.by_doc[cheap].get(d, {}); erows = ds.by_doc[exp].get(d, {})
        if not crows:
            esc = True
        else:
            frac = sum(1 for r in crows.values() if off.conf_of(r) < T) / len(crows)
            esc = frac > phi
        n_esc += esc
        if esc:
            chosen = dict(crows)
            for k, er in erows.items():
                cr = crows.get(k)
                if cr is None or off.conf_of(cr) < T:
                    chosen[k] = er
        else:
            chosen = crows
        for k, r in chosen.items():
            final[(d, k)] = r
    return final, n_esc

def score_subset(ds, pred, docs):
    tp = sum(1 for r in pred.values() if r["correct"])
    return f1_of(tp, len(pred), sum(ds.gold_per_doc[d] for d in docs))

def solo_f1(ds, model, docs):
    s = set(docs)
    return score_subset(ds, {k: r for k, r in ds.pred[model].items() if k[0] in s}, docs)

def cascade_eval(ds_name, cheap, exp, T, docs, phi=0.0):
    ds = data[ds_name]
    pred, n_esc = cascade_pred(ds, cheap, exp, T, docs, phi)
    esc_rate = n_esc / len(docs)
    exp_key = "sonnet" if exp == "sonnet_alias" else exp
    cost = CPD[(ds_name, cheap)] + esc_rate * CPD[(ds_name, exp_key)]
    return {"f1": score_subset(ds, pred, docs), "esc_rate": esc_rate,
            "cost_per_doc": cost, "cost_frac_sonnet_solo": cost / CPD[(ds_name, "sonnet")]}

# ---------------------------------------------------------------- W5 cost
cuad = data["cuad"]
q_f1 = solo_f1(cuad, "qwen", cuad.doc_ids)
s_f1 = solo_f1(cuad, "sonnet", cuad.doc_ids)
casc95 = cascade_eval("cuad", "qwen", "sonnet", 95, cuad.doc_ids)
r5 = json.load(open("results/review5_analyses_2026-12-14.json"))["heldout_multisplit"]
held_cuad = r5["cuad qwen->sonnet"]; held_eb = r5["extractbench flash->sonnet"]
w5 = {
 "cuad_qwen_solo": {"f1_deduped": q_f1, "cost_per_doc": CPD[("cuad", "qwen")],
                    "leg_cost_total": oj["cost_latency"]["cuad/qwen"]["leg_cost_total"],
                    "frac_of_sonnet_cost": CPD[("cuad", "qwen")] / CPD[("cuad", "sonnet")]},
 "cuad_sonnet_solo": {"f1_deduped": s_f1, "cost_per_doc": CPD[("cuad", "sonnet")]},
 "cuad_cascade_T95_test_selected": {**casc95,
    "frac_of_sonnet_cost": casc95["cost_per_doc"] / CPD[("cuad", "sonnet")],
    "multiple_of_qwen_cost": casc95["cost_per_doc"] / CPD[("cuad", "qwen")],
    "f1_minus_qwen": casc95["f1"] - q_f1, "f1_minus_sonnet": casc95["f1"] - s_f1,
    "incremental_cost_per_doc_vs_qwen": casc95["cost_per_doc"] - CPD[("cuad", "qwen")]},
 "cuad_cascade_heldout_review5": {
    "eval_f1_mean": held_cuad["eval_f1_mean"], "sonnet_solo_eval_mean": held_cuad["sonnet_solo_mean"],
    "cost_frac_sonnet_mean": held_cuad["cost_frac_sonnet_mean"],
    "implied_cost_per_doc": held_cuad["cost_frac_sonnet_mean"] * CPD[("cuad", "sonnet")],
    "multiple_of_qwen_cost": held_cuad["cost_frac_sonnet_mean"] * CPD[("cuad", "sonnet")] / CPD[("cuad", "qwen")],
    "esc_mean": held_cuad["esc_mean"], "chosen_T_counts": held_cuad["chosen_T_counts"]},
 "eb_flash_sonnet_heldout_review5": {
    "eval_f1_mean": held_eb["eval_f1_mean"], "sonnet_solo_eval_mean": held_eb["sonnet_solo_mean"],
    "cost_frac_sonnet_mean": held_eb["cost_frac_sonnet_mean"],
    "n_splits_cost_ge_sonnet": held_eb["n_splits_cost_ge_sonnet"]},
 "claim_16p5x_variants": {
    "test_selected_exact": casc95["cost_per_doc"] / CPD[("cuad", "qwen")],
    "heldout_mean_exact": held_cuad["cost_frac_sonnet_mean"] * CPD[("cuad", "sonnet")] / CPD[("cuad", "qwen")],
    "rounded_paper_numbers_57pct_over_3p4pct": 0.57 / 0.034},
}
print("W5 qwen F1", round(q_f1, 4), "cpd", CPD[("cuad", "qwen")],
      "frac sonnet", round(w5["cuad_qwen_solo"]["frac_of_sonnet_cost"], 4))
print("W5 cascade T95", {k: round(v, 4) for k, v in casc95.items()},
      "x qwen", round(w5["cuad_cascade_T95_test_selected"]["multiple_of_qwen_cost"], 2),
      "dF1 vs qwen", round(casc95["f1"] - q_f1, 4))

# ---- W5 non-inferiority: source CI + own paired doc bootstrap
rf = json.load(open("results/review_fixes_2026-12-13.json"))["bootstrap"]
def doc_counts(ds, pred):
    tp, att = Counter(), Counter()
    for (d, k), r in pred.items():
        att[d] += 1; tp[d] += bool(r["correct"])
    return (np.array([tp[d] for d in ds.doc_ids], float),
            np.array([att[d] for d in ds.doc_ids], float),
            np.array([ds.gold_per_doc[d] for d in ds.doc_ids], float))
def boot_diff(ds, pred_a, pred_b, B=10000, seed=20261215):
    rng = np.random.default_rng(seed)
    ta, aa, g = doc_counts(ds, pred_a); tb, ab, _ = doc_counts(ds, pred_b)
    n = len(g); diffs = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        diffs[b] = (f1_of(ta[idx].sum(), aa[idx].sum(), g[idx].sum())
                    - f1_of(tb[idx].sum(), ab[idx].sum(), g[idx].sum()))
    q = lambda p: float(np.percentile(diffs, p))
    return {"diff": f1_of(ta.sum(), aa.sum(), g.sum()) - f1_of(tb.sum(), ab.sum(), g.sum()),
            "ci95_two_sided": [q(2.5), q(97.5)], "ci90_two_sided": [q(5), q(95)],
            "one_sided_95_lower": q(5),
            "p_diff_le_0": float((diffs <= 0).mean()),
            "p_diff_le_minus0p02_NI_margin": float((diffs <= -0.02).mean()), "B": B}
casc_pred, _ = cascade_pred(cuad, "qwen", "sonnet", 95, cuad.doc_ids)
eb = data["extractbench"]
eb_casc_pred, _ = cascade_pred(eb, "flash", "sonnet", 90, eb.doc_ids)
w5["noninferiority"] = {
 "margin": -0.02, "margin_origin": "pre-router tau=0.02 (offline script TAU); paper states no NI margin",
 "cuad_cascade_vs_sonnet_source": rf["cuad qwen->sonnet T95 vs sonnet"],
 "cuad_cascade_vs_sonnet_reboot": boot_diff(cuad, casc_pred, cuad.pred["sonnet"]),
 "cuad_cascade_vs_qwen_reboot": boot_diff(cuad, casc_pred, cuad.pred["qwen"]),
 "cuad_sonnet_vs_qwen_source": rf["cuad sonnet vs qwen"],
 "eb_flash_sonnet_T90_vs_sonnet_source": rf["extractbench flash->sonnet T90 vs sonnet"],
 "eb_flash_sonnet_T90_vs_sonnet_reboot": boot_diff(eb, eb_casc_pred, eb.pred["sonnet"]),
}
for k in ("cuad_cascade_vs_sonnet_reboot", "cuad_cascade_vs_qwen_reboot",
          "eb_flash_sonnet_T90_vs_sonnet_reboot"):
    v = w5["noninferiority"][k]
    print("NI", k, "diff", round(v["diff"], 4), "CI95", [round(x, 4) for x in v["ci95_two_sided"]],
          "CI90lo", round(v["ci90_two_sided"][0], 4), "P(<=-0.02)", round(v["p_diff_le_minus0p02_NI_margin"], 4))

# ---- W5 field counts + trigger mechanics
fc = {}
for ds_name in off.DATASETS:
    ds = data[ds_name]
    gold_pd = [ds.gold_per_doc[d] for d in ds.doc_ids]
    entry = {"n_docs": len(ds.doc_ids), "ngold": ds.ngold,
             "gold_fields_per_doc_mean": statistics.mean(gold_pd),
             "gold_fields_per_doc_median": statistics.median(gold_pd),
             "models": {}}
    for m in ("qwen", "flash", "haiku", "mini"):
        pred_pd = [len(ds.by_doc[m].get(d, {})) for d in ds.doc_ids]
        row = {"pred_fields_per_doc_mean": statistics.mean(pred_pd),
               "docs_with_no_pred": sum(1 for x in pred_pd if x == 0)}
        for T in (90, 95, 98):
            esc = sum(1 for d in ds.doc_ids
                      if not ds.by_doc[m].get(d) or
                      min(off.conf_of(r) for r in ds.by_doc[m][d].values()) < T)
            fields = [r for rows in ds.by_doc[m].values() for r in rows.values()]
            row[f"T{T}"] = {"doc_esc_frac_any_trigger": esc / len(ds.doc_ids),
                            "field_frac_below_T": sum(1 for r in fields if off.conf_of(r) < T) / len(fields)}
        entry["models"][m] = row
    fc[ds_name] = entry
    print("fields", ds_name, "gold/doc", round(entry["gold_fields_per_doc_mean"], 2),
          {m: (round(entry["models"][m]["pred_fields_per_doc_mean"], 1),
               round(entry["models"][m]["T95"]["doc_esc_frac_any_trigger"], 2),
               round(entry["models"][m]["T95"]["field_frac_below_T"], 3))
           for m in ("qwen", "flash")})
w5["field_counts"] = fc

# ---- W5 fraction-vs-any trigger, held-out + full-data frontier
PHIS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 1/3, 0.5]
def heldout_trigger(ds_name, cheap, exp, mode):
    """mode: any_original (review5: max cal F1, first T wins ties),
             any_costtie (max cal F1, tie -> lowest cal cost),
             fraction (grid T x phi, max cal F1, tie -> lowest cal cost)"""
    ds = data[ds_name]; rows = []
    grid = [(T, 0.0) for T in (80, 85, 90, 95, 98)] if mode != "fraction" \
        else [(T, p) for T in (80, 85, 90, 95, 98) for p in PHIS]
    for seed in SEEDS:
        calib = random.Random(seed).sample(ds.doc_ids, 30)
        ev = [d for d in ds.doc_ids if d not in set(calib)]
        scored = []
        for T, phi in grid:
            r = cascade_eval(ds_name, cheap, exp, T, calib, phi)
            scored.append((r["f1"], r["cost_per_doc"], T, phi))
        if mode == "any_original":
            best = max(scored, key=lambda x: x[0])  # first max wins (review5)
        else:
            best = sorted(scored, key=lambda x: (-x[0], x[1]))[0]
        _, _, T, phi = best
        r = cascade_eval(ds_name, cheap, exp, T, ev, phi)
        rows.append({"seed": seed, "chosen_T": T, "chosen_phi": phi,
                     "eval_f1": r["f1"], "esc_rate": r["esc_rate"],
                     "cost_per_doc": r["cost_per_doc"],
                     "cost_frac_sonnet_solo": r["cost_frac_sonnet_solo"],
                     "sonnet_solo_eval_f1": solo_f1(ds, "sonnet", ev),
                     "cheap_solo_eval_f1": solo_f1(ds, cheap, ev)})
    agg = {"eval_f1_mean": statistics.mean(r["eval_f1"] for r in rows),
           "eval_f1_sd": statistics.stdev(r["eval_f1"] for r in rows),
           "cost_frac_sonnet_mean": statistics.mean(r["cost_frac_sonnet_solo"] for r in rows),
           "cost_per_doc_mean": statistics.mean(r["cost_per_doc"] for r in rows),
           "esc_mean": statistics.mean(r["esc_rate"] for r in rows),
           "sonnet_solo_eval_mean": statistics.mean(r["sonnet_solo_eval_f1"] for r in rows),
           "cheap_solo_eval_mean": statistics.mean(r["cheap_solo_eval_f1"] for r in rows),
           "f1_minus_sonnet_mean": statistics.mean(
               r["eval_f1"] - r["sonnet_solo_eval_f1"] for r in rows),
           "f1_minus_cheap_mean": statistics.mean(
               r["eval_f1"] - r["cheap_solo_eval_f1"] for r in rows),
           "multiple_of_cheap_cost": statistics.mean(r["cost_per_doc"] for r in rows) / CPD[(ds_name, cheap)],
           "n_splits_cost_ge_sonnet": sum(r["cost_frac_sonnet_solo"] >= 1 for r in rows),
           "n_splits_f1_ge_sonnet_and_cost_lt_sonnet": sum(
               r["eval_f1"] >= r["sonnet_solo_eval_f1"] and r["cost_frac_sonnet_solo"] < 1 for r in rows),
           "chosen_counts": dict(Counter(f"T{r['chosen_T']}/phi{r['chosen_phi']:.2f}" for r in rows)),
           "rows": rows}
    return agg

trig = {}
for ds_name, cheap, exp in (("cuad", "qwen", "sonnet"), ("extractbench", "flash", "sonnet"),
                            ("extractbench", "flash", "gemini")):
    key = f"{ds_name} {cheap}->{exp}"
    trig[key] = {}
    for mode in ("any_original", "any_costtie", "fraction"):
        a = heldout_trigger(ds_name, cheap, exp, mode)
        trig[key][mode] = a
        print("trigger", key, mode, "F1", round(a["eval_f1_mean"], 4),
              "costfrac", round(a["cost_frac_sonnet_mean"], 3), "esc", round(a["esc_mean"], 3),
              "overshoot", a["n_splits_cost_ge_sonnet"], a["chosen_counts"])
    # full-data (test-selected) frontier for fraction trigger
    ds = data[ds_name]; pts = []
    for T in (80, 85, 90, 95, 98):
        for phi in PHIS:
            r = cascade_eval(ds_name, cheap, exp, T, ds.doc_ids, phi)
            pts.append({"T": T, "phi": phi, **r})
    son_f1 = solo_f1(ds, "sonnet", ds.doc_ids)
    trig[key]["full_data_fraction_frontier"] = {
        "sonnet_solo_f1": son_f1,
        "best_f1_point": max(pts, key=lambda x: x["f1"]),
        "cheapest_f1_ge_sonnet": min((p for p in pts if p["f1"] >= son_f1),
                                     key=lambda x: x["cost_per_doc"], default=None),
        "points": pts}
    bf = trig[key]["full_data_fraction_frontier"]["best_f1_point"]
    ch = trig[key]["full_data_fraction_frontier"]["cheapest_f1_ge_sonnet"]
    print("  full-data fraction best", bf["T"], round(bf["phi"], 2), round(bf["f1"], 4),
          round(bf["cost_frac_sonnet_solo"], 3), "| cheapest>=sonnet",
          (ch["T"], round(ch["phi"], 2), round(ch["f1"], 4), round(ch["cost_frac_sonnet_solo"], 3)) if ch else None)
w5["fraction_vs_any_trigger"] = trig

# ---- W5 latency (from cost_latency; logs overwritten for headline legs)
w5["latency"] = {k: oj["cost_latency"][k] for k in
                 ("cuad/qwen", "cuad/sonnet", "extractbench/flash", "extractbench/sonnet",
                  "extractbench/gemini", "kleister/flash", "kleister/sonnet")}
print("latency cuad qwen", w5["latency"]["cuad/qwen"]["latency"],
      "sonnet", w5["latency"]["cuad/sonnet"]["latency"],
      "eb flash", w5["latency"]["extractbench/flash"]["latency"],
      "eb sonnet", w5["latency"]["extractbench/sonnet"]["latency"])
out["W5"] = w5

# ---------------------------------------------------------------- W6
def doc_f1(ds, model, d):
    rows = ds.by_doc[model].get(d, {})
    tp = sum(1 for r in rows.values() if r["correct"])
    return f1_of(tp, len(rows), ds.gold_per_doc[d])

def min_conf(ds, model, d):
    rows = ds.by_doc[model].get(d, {})
    return min((off.conf_of(r) for r in rows.values()), default=-1)

auc_out = {"label": "expensive doc F1 > cheap doc F1 + 0.02 (per-doc micro F1, deduped preds)",
           "score": "-min cheap field confidence (lower min conf => route); no cheap rows => min=-1",
           "per_dataset_pair": {}, "means": {}}
all_pair_aucs = defaultdict(list)
pooled = defaultdict(lambda: ([], []))  # pair -> (y, score) pooled over datasets
for ds_name in off.DATASETS:
    ds = data[ds_name]; auc_out["per_dataset_pair"][ds_name] = {}
    for cheap in off.CHEAP:
        for exp in off.EXPENSIVE:
            y = [1 if doc_f1(ds, exp, d) > doc_f1(ds, cheap, d) + 0.02 else 0
                 for d in ds.doc_ids]
            s_min = [-min_conf(ds, cheap, d) for d in ds.doc_ids]
            s_frac = []
            for d in ds.doc_ids:
                rows = ds.by_doc[cheap].get(d, {})
                s_frac.append(sum(1 for r in rows.values() if off.conf_of(r) < 95) / len(rows)
                              if rows else 1.0)
            a_min = float(roc_auc_score(y, s_min)); a_frac = float(roc_auc_score(y, s_frac))
            auc_out["per_dataset_pair"][ds_name][f"{cheap}->{exp}"] = {
                "auc_neg_min_conf": a_min, "auc_frac_below95": a_frac,
                "pos_rate": statistics.mean(y), "n_pos": sum(y), "n_docs": len(y)}
            all_pair_aucs[ds_name].append(a_min)
            pooled[f"{cheap}->{exp}"][0].extend(y); pooled[f"{cheap}->{exp}"][1].extend(s_min)
    auc_out["means"][ds_name] = statistics.mean(all_pair_aucs[ds_name])
auc_out["means"]["all_datasets_all_pairs"] = statistics.mean(
    [a for v in all_pair_aucs.values() for a in v])
auc_out["pooled_across_datasets_by_pair"] = {
    p: {"auc_neg_min_conf_pooled_docs": float(roc_auc_score(y, s)), "n": len(y),
        "pos_rate": statistics.mean(y)} for p, (y, s) in pooled.items()}
# pre-router AUCs from offline json (cross = auc_test, within = cv_auc_train_reference)
pre_auc = {}
for kind in ("rf", "lr", "tfidf"):
    cross, within = [], []
    for pairs in oj["prerouting"]["directions"].values():
        for pv in pairs.values():
            r = pv["routers"].get(kind, {})
            if r.get("auc_test") is not None: cross.append(r["auc_test"])
            if r.get("cv_auc_train_reference") is not None: within.append(r["cv_auc_train_reference"])
    pre_auc[kind] = {"cross_dataset_mean": statistics.mean(cross), "n_cross": len(cross),
                     "within_dataset_cv_mean": statistics.mean(within),
                     "within_range": [min(within), max(within)]}
auc_out["prerouter_aucs_from_offline_json"] = pre_auc
# existing cross-dataset operating points for headline pairs
cross_pts = {}
for direction, pairs in oj["prerouting"]["directions"].items():
    for pair in ("qwen->sonnet", "flash->sonnet"):
        if pair in pairs:
            cross_pts[f"{direction} {pair}"] = {
                "cheap_f1_test": pairs[pair]["cheap_f1_test"],
                "exp_f1_test": pairs[pair]["exp_f1_test"],
                "target_f1_test": pairs[pair]["target_f1_test"],
                "routers": {k: {"auc_test": v.get("auc_test"), "nopeek": v.get("nopeek")}
                            for k, v in pairs[pair]["routers"].items()}}
print("W6 min-conf AUC means", {k: round(v, 3) for k, v in auc_out["means"].items()})
for ds_name in off.DATASETS:
    print("  ", ds_name, {p: round(v["auc_neg_min_conf"], 3)
                           for p, v in auc_out["per_dataset_pair"][ds_name].items()
                           if p in ("qwen->sonnet", "flash->sonnet", "flash->gemini")})
print("W6 prerouter AUCs", {k: (round(v["cross_dataset_mean"], 3), round(v["within_dataset_cv_mean"], 3))
                             for k, v in pre_auc.items()})

# ---- W6 pre-router held-out at 30-doc calibration (same 20 splits)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD

def make_router(kind, n_train):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1,
                                      class_weight="balanced_subsample")
    if kind == "lr":
        return Pipeline([("sc", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                                    random_state=42))])
    return Pipeline([("tf", TfidfVectorizer(max_features=3000, sublinear_tf=True, min_df=2)),
                     ("svd", TruncatedSVD(n_components=min(50, max(2, n_train - 1)),
                                          random_state=42)),
                     ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                                random_state=42))])

def routed_eval(ds_name, cheap, exp, docs, routed):
    """Pre-router: routed docs pay expensive only, unrouted pay cheap only."""
    ds = data[ds_name]; tp = att = 0
    for d in docs:
        m = exp if d in routed else cheap
        rows = ds.by_doc[m].get(d, {})
        tp += sum(1 for r in rows.values() if r["correct"]); att += len(rows)
    esc = len(routed) / len(docs)
    cost = (1 - esc) * CPD[(ds_name, cheap)] + esc * CPD[(ds_name, exp)]
    return {"f1": f1_of(tp, att, sum(ds.gold_per_doc[d] for d in docs)),
            "esc_rate": esc, "cost_per_doc": cost,
            "cost_frac_sonnet_solo": cost / CPD[(ds_name, "sonnet")]}

def pick_threshold(ds_name, cheap, exp, docs, probs, rule, target_f1):
    cands = []
    for t in [0.0] + sorted(set(float(p) for p in probs), reverse=True) + [1.0001]:
        routed = {d for d, p in zip(docs, probs) if p >= t}
        r = routed_eval(ds_name, cheap, exp, docs, routed)
        cands.append((t, r))
    if rule == "max_f1_costtie":
        return sorted(cands, key=lambda x: (-x[1]["f1"], x[1]["cost_per_doc"]))[0][0]
    # paper rule: min cost s.t. F1 >= exp_solo - 0.02; none -> route all (t=0)
    ok = [(t, r) for t, r in cands if r["f1"] >= target_f1]
    return min(ok, key=lambda x: x[1]["cost_per_doc"])[0] if ok else 0.0

feats = {n: {d["doc_id"]: off.extract_features(d["text"]) for d in data[n].docs}
         for n in ("cuad", "extractbench")}
texts = {n: {d["doc_id"]: d["text"] for d in data[n].docs} for n in ("cuad", "extractbench")}
pre_held = {}
for ds_name, cheap, exp in (("cuad", "qwen", "sonnet"), ("extractbench", "flash", "sonnet"),
                            ("extractbench", "flash", "gemini")):
    ds = data[ds_name]; key = f"{ds_name} {cheap}->{exp}"
    pre_held[key] = {}
    y_all = {d: 1 if doc_f1(ds, exp, d) > doc_f1(ds, cheap, d) + 0.02 else 0
             for d in ds.doc_ids}
    for kind in ("rf", "lr"):  # tfidf held-out dropped: OOF TFIDF on full CUAD text too slow
        for protocol in ("insample_maxf1", "oof_maxf1", "oof_paper_target"):
            rows = []
            for seed in SEEDS:
                calib = random.Random(seed).sample(ds.doc_ids, 30)
                ev = [d for d in ds.doc_ids if d not in set(calib)]
                X = lambda docs: ([texts[ds_name][d] for d in docs] if kind == "tfidf"
                                  else np.array([feats[ds_name][d] for d in docs], float))
                ytr = np.array([y_all[d] for d in calib])
                target = solo_f1(ds, exp, calib) - 0.02
                if len(set(ytr.tolist())) < 2:
                    t_star, p_ev = 0.0, np.ones(len(ev))
                else:
                    router = make_router(kind, len(calib)); router.fit(X(calib), ytr)
                    p_ev = router.predict_proba(X(ev))[:, 1]
                    if protocol == "insample_maxf1":
                        p_cal = router.predict_proba(X(calib))[:, 1]
                        t_star = pick_threshold(ds_name, cheap, exp, calib, p_cal,
                                                "max_f1_costtie", target)
                    else:
                        nsp = min(5, int(ytr.sum()), int((1 - ytr).sum()))
                        cv = (StratifiedKFold(nsp, shuffle=True, random_state=42) if nsp >= 2
                              else KFold(5, shuffle=True, random_state=42))
                        oof = cross_val_predict(make_router(kind, len(calib)), X(calib), ytr,
                                                cv=cv, method="predict_proba")[:, 1]
                        rule = "max_f1_costtie" if protocol == "oof_maxf1" else "paper_target"
                        t_star = pick_threshold(ds_name, cheap, exp, calib, oof, rule, target)
                routed = {d for d, p in zip(ev, p_ev) if p >= t_star}
                r = routed_eval(ds_name, cheap, exp, ev, routed)
                y_ev = [y_all[d] for d in ev]
                rows.append({"seed": seed, "threshold": float(t_star), **r,
                             "auc_eval": float(roc_auc_score(y_ev, p_ev))
                             if len(set(y_ev)) == 2 else None,
                             "sonnet_solo_eval_f1": solo_f1(ds, "sonnet", ev),
                             "cheap_solo_eval_f1": solo_f1(ds, cheap, ev),
                             "exp_solo_eval_f1": solo_f1(ds, exp, ev)})
            agg = {"eval_f1_mean": statistics.mean(r["f1"] for r in rows),
                   "cost_frac_sonnet_mean": statistics.mean(r["cost_frac_sonnet_solo"] for r in rows),
                   "esc_mean": statistics.mean(r["esc_rate"] for r in rows),
                   "auc_eval_mean": statistics.mean(r["auc_eval"] for r in rows if r["auc_eval"] is not None),
                   "sonnet_solo_eval_mean": statistics.mean(r["sonnet_solo_eval_f1"] for r in rows),
                   "cheap_solo_eval_mean": statistics.mean(r["cheap_solo_eval_f1"] for r in rows),
                   "n_splits_cost_ge_sonnet": sum(r["cost_frac_sonnet_solo"] >= 1 for r in rows),
                   "n_splits_meets_exp_minus0p02_below_sonnet_cost": sum(
                       r["f1"] >= r["exp_solo_eval_f1"] - 0.02 and r["cost_frac_sonnet_solo"] < 1
                       for r in rows),
                   "rows": rows}
            pre_held[key][f"{kind}/{protocol}"] = agg
            print("pre-held", key, kind, protocol, "F1", round(agg["eval_f1_mean"], 4),
                  "costfrac", round(agg["cost_frac_sonnet_mean"], 3),
                  "esc", round(agg["esc_mean"], 3), "AUCev", round(agg["auc_eval_mean"], 3),
                  "deployable", agg["n_splits_meets_exp_minus0p02_below_sonnet_cost"], "/20")
out["W6"] = {"min_conf_auc": auc_out, "cross_dataset_operating_points_existing": cross_pts,
             "prerouter_heldout_30cal": pre_held,
             "note": "min-conf is post-output (cheap call already paid); pre-router cost "
                     "charges cheap only on unrouted docs, cascade charges cheap on all docs"}

# ---------------------------------------------------------------- W7 probe
MODELS7 = {"mini": "openrouter_openai_gpt-5-mini", "haiku": "openrouter_anthropic_claude-haiku-4.5",
           "flash": "openrouter_google_gemini-3-flash-preview",
           "qwen": "openrouter_qwen_qwen3-235b-a22b-2507",
           "sonnet": "openrouter_anthropic_claude-sonnet-4.5",
           "gpt5": "openrouter_openai_gpt-5",
           "gemini": "openrouter_google_gemini-3.1-pro-preview"}
def mcnemar_p(b, c):
    n = b + c
    if n == 0: return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
def target_map(path, arm=None):
    outm = {}
    for line in open(path, encoding="utf-8"):
        if not line.strip(): continue
        r = json.loads(line); doc = r["doc"]
        if arm: doc = doc.replace(f"cuad-probe-{arm}-", "")
        key = (doc, r["key"]); prev = outm.get(key)
        if prev is None or (r["correct"] and not prev[0]):
            outm[key] = (bool(r["correct"]), r["pred"])
    return outm

man = json.load(open("results/probe_schema_fulltext_manifest.json"))
probe = {}
tests = []  # (model, arm, p)
rng = np.random.default_rng(20261215)
for short, prefix in MODELS7.items():
    ctrl = target_map(f"results/{prefix}_test102_fulltext_schema.jsonl")
    entry, per_doc = {}, {}
    for arm in ("control", "identical", "conflicting"):
        mp = ctrl if arm == "control" else target_map(
            f"results/{prefix}_probe_{arm}_schema_fulltext.jsonl", arm)
        ok = picks = missed = 0; per_doc[arm] = []
        for m in man:
            got = mp.get((m["source_doc"], m["field"]))
            if got is None:
                missed += 1; per_doc[arm].append(False); continue
            correct, pred = got; per_doc[arm].append(correct); ok += correct
            if arm == "conflicting" and not correct and norm(pred) == norm(m["injected_value"]):
                picks += 1
        entry[arm] = {"correct": ok, "n": len(man), "picks": picks, "missed": missed}
    for arm in ("identical", "conflicting"):
        a = np.array(per_doc["control"], float); b_ = np.array(per_doc[arm], float)
        b = int(sum(1 for x, y in zip(a, b_) if x and not y))   # control-only correct
        c = int(sum(1 for x, y in zip(a, b_) if y and not x))   # arm-only correct
        p = mcnemar_p(b, c); tests.append((short, arm, p))
        diffs = b_ - a
        boot = np.array([diffs[rng.integers(0, 50, 50)].mean() for _ in range(10000)])
        se = math.sqrt(max(b + c - (b - c) ** 2 / 50, 0)) / 50
        entry[arm].update({
            "mcnemar_b_control_only": b, "mcnemar_c_arm_only": c, "mcnemar_exact_p": p,
            "paired_diff_arm_minus_control": float(diffs.mean()),
            "paired_diff_ci95_bootstrap": [float(np.percentile(boot, 2.5)),
                                           float(np.percentile(boot, 97.5))],
            "paired_diff_ci95_wald": [float(diffs.mean() - 1.96 * se),
                                      float(diffs.mean() + 1.96 * se)]})
    probe[short] = entry
    print("probe", short, {a: entry[a]["correct"] for a in entry},
          "id p", round(entry["identical"]["mcnemar_exact_p"], 4),
          "conf p", entry["conflicting"]["mcnemar_exact_p"],
          "b/c", entry["conflicting"]["mcnemar_b_control_only"],
          entry["conflicting"]["mcnemar_c_arm_only"])

def holm(test_list):
    """test_list [(name,p)] -> {name: holm-adjusted p}"""
    order = sorted(test_list, key=lambda x: x[1]); m = len(order)
    adj, running = {}, 0.0
    for i, (name, p) in enumerate(order):
        running = max(running, (m - i) * p); adj[name] = min(1.0, running)
    return adj
holm14 = holm([(f"{m}/{a}", p) for m, a, p in tests])
holm7conf = holm([(m, p) for m, a, p in tests if a == "conflicting"])
for m, a, p in tests:
    probe[m][a]["holm_p_14tests"] = holm14[f"{m}/{a}"]
    probe[m][a]["bonferroni_p_14tests"] = min(1.0, 14 * p)
    if a == "conflicting":
        probe[m][a]["holm_p_7conflicting_only"] = holm7conf[m]
print("Holm14 survivors p_adj<0.05:", [k for k, v in holm14.items() if v < 0.05])
print("Holm14:", {k: round(v, 4) for k, v in sorted(holm14.items(), key=lambda x: x[1])})

# ---- probe design verification
docs_by_id = {d["doc_id"]: d for d in cuad.docs}
probe_docs = json.load(open("results/probe_docs_schema_fulltext.json"))
fracs = [m["injection_frac"] for m in man]
orig_frac, year_ok, cue_in_text, sent_in_ident, inj_in_conf, gold_once = [], 0, 0, 0, 0, 0
for i, m in enumerate(man):
    text = docs_by_id[m["source_doc"]]["text"]
    sent = find_sentence(text, m["gold_value"])
    if sent: orig_frac.append(sent[0] / len(text))
    gy = re.findall(r"(?:19|20)\d\d", m["gold_value"]); iy = re.findall(r"(?:19|20)\d\d", m["injected_value"])
    if gy and iy and int(iy[-1]) == int(gy[-1]) + 1: year_ok += 1
    if "(As restated)" in probe_docs["conflicting"][i]["text"]: cue_in_text += 1
    if sent and sent[2] in probe_docs["identical"][i]["text"]: sent_in_ident += 1
    if norm(m["injected_value"]) in norm(probe_docs["conflicting"][i]["text"]): inj_in_conf += 1
    if norm(text).count(norm(m["gold_value"])) == 1: gold_once += 1
design = {
 "n": len(man), "field_counts": dict(Counter(m["field"] for m in man)),
 "injection_frac": {"min": min(fracs), "median": statistics.median(fracs),
                    "mean": statistics.mean(fracs), "max": max(fracs),
                    "n_at_1p0": sum(1 for f in fracs if f == 1.0),
                    "outliers": [{"doc": m["source_doc"], "field": m["field"],
                                  "frac": m["injection_frac"], "doc_chars": m["doc_chars"]}
                                 for m in man if m["injection_frac"] > 0.85 or m["injection_frac"] < 0.65]},
 "original_sentence_start_frac": {"median": statistics.median(orig_frac),
                                  "n_original_after_injection_point": sum(
                                      1 for m, f in zip(man, orig_frac) if f > m["injection_frac"])},
 "cue_values_in_manifest": sorted(set(m["cue"] for m in man)),
 "cue_present_in_conflicting_text": cue_in_text,
 "sentence_present_in_identical_text": sent_in_ident,
 "injected_value_present_conflicting": inj_in_conf,
 "gold_occurs_exactly_once_original_norm": gold_once,
 "injected_year_is_gold_year_plus1": year_ok,
 "sentence_full_len_chars": {"median": statistics.median(m["sentence_full_len"] for m in man),
                             "max": max(m["sentence_full_len"] for m in man),
                             "min": min(m["sentence_full_len"] for m in man)},
 "control_source": "main schema/full-text CUAD run (not re-run with arms); "
                   "analyze_probe_schema_fulltext.py target_map keeps a correct row if duplicated",
}
print("design", json.dumps(design, indent=1)[:1500])
out["W7"] = {"probe": probe, "holm_14": holm14, "holm_7_conflicting_only": holm7conf,
             "design": design}

json.dump(out, open("results/reviewW_routing_probe_2026-12-15.json", "w"), indent=1)
print("wrote results/reviewW_routing_probe_2026-12-15.json")
