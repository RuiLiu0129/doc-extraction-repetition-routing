#!/usr/bin/env python3
"""Review W5/W6 follow-ups (2026-12-16). Offline, $0, no API, no tex edits.

1. Random-escalation baseline at matched rates for the paper's main
   field-level cascades (CUAD qwen/haiku->sonnet T95; Kleister
   flash->sonnet_alias T100 [the 66%-escalation point] and
   haiku->sonnet_alias T100 [Table point, degenerate 100%];
   ExtractBench flash->sonnet T90, flash->gemini T95):
   same NUMBER of escalated documents chosen uniformly at random
   (=> identical cost by construction), 20,000 draws, seed 20261216.
   Two variants: (a) field-rule: within a randomly escalated doc only
   sub-T/missing cheap fields take the expensive value (same within-doc
   rule as the confidence cascade; isolates doc selection);
   (b) full-doc: escalated docs take all expensive fields, compared
   against the confidence doc-level cascade at the same T.
   Analytic plug-in expectation (base + esc_frac * sum of per-doc
   deltas) reported alongside the Monte Carlo mean.
2. Cheap-model agreement routing signal: per doc, designated cheap
   model's mean pairwise normalised-value agreement with the other
   three cheap models (over the designated model's deduped fields;
   missing counterpart = disagreement; no cheap rows => agreement 0).
   Score = disagreement. Label = expensive doc F1 > cheap doc F1+0.02
   (same label as min-conf AUC / pre-router). AUC per dataset x
   cheap x expensive (+Kleister sonnet_alias), vs -min-conf AUC.
   Sensitivity: unanimous-agreement fraction as score.
3. Routing-label flip rate across the 3 CUAD cheap seed runs
   (run1 = main outputs, seed2/seed3 files; expensive fixed at run1):
   label per (cheap, expensive, doc) as above; any-flip fraction and
   pairwise flip rates. Secondary: escalation-decision flip
   (min cheap conf < T, T=90/95) across seeds.
4. Spearman rho, cost/doc vs exact F1, per dataset, 7 models
   (deduped F1 + billed cost/doc from offline_analyses json);
   Kleister alias variant replaces Sonnet F1 with key-alias-normalised
   F1 at unchanged cost. Exact two-sided permutation p (7! = 5040).
5. Reasoning tokens / reasoning mode in stored usage logs: scan row
   keys of the 21 main-leg jsonl files, log files, and runner source
   for usage/reasoning fields and request parameters.

Protocol: schema prompt, full text, dedup-first per (doc,key), exact
tier (stored `correct`), as in review_latest_routing_2026-12-15.py.
Writes results/review_routing2_2026-12-16.json.
Run from repo root: .venv/bin/python src/review_routing2_2026-12-16.py
"""
import glob
import importlib.util
import itertools
import json
import os
import re
import statistics
import sys
from collections import defaultdict

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
os.chdir(BASE)
spec = importlib.util.spec_from_file_location(
    "off", os.path.join(BASE, "src", "offline_analyses_schema_2026-12-13.py"))
off = importlib.util.module_from_spec(spec)
spec.loader.exec_module(off)
from step1_multipage_smoke import norm  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

oj = json.load(open("results/offline_analyses_schema_2026-12-13.json"))
CPD = {(ds, m): oj["cost_latency"][f"{ds}/{m}"]["cost_per_doc"]
       for ds in off.DATASETS for m in off.MODELS}


class FastDS:
    """Docs/gold counts + deduped preds per model (no strata recompute)."""

    def __init__(self, name):
        self.name = name
        self.docs = off.load_docs(name)
        self.doc_ids = [d["doc_id"] for d in self.docs]
        self.gold_per_doc = {d["doc_id"]: len(d["gold"]) for d in self.docs}
        self.gold_val = {(d["doc_id"], k): v
                         for d in self.docs for k, v in d["gold"]}
        self.ngold = sum(self.gold_per_doc.values())
        self.pred, self.by_doc = {}, {}
        for m in off.MODELS:
            self._add(m, off.load_rows(name, m))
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
            self._add("sonnet_alias", rows)

    def _add(self, model, rows):
        self.pred[model] = off.dedupe_first(rows)
        dd = defaultdict(dict)
        for (doc, key), r in self.pred[model].items():
            dd[doc][key] = r
        self.by_doc[model] = dict(dd)


data = {n: FastDS(n) for n in off.DATASETS}
print("loaded", {n: (len(data[n].doc_ids), data[n].ngold) for n in data},
      flush=True)


def f1_of(tp, att, gold):
    return off.f1(tp, att, gold)[2]


def doc_tp_att(ds, model, d):
    rows = ds.by_doc[model].get(d, {})
    return sum(1 for r in rows.values() if r["correct"]), len(rows)


def doc_f1(ds, model, d):
    tp, att = doc_tp_att(ds, model, d)
    return f1_of(tp, att, ds.gold_per_doc[d])


def min_conf(ds, model, d):
    rows = ds.by_doc[model].get(d, {})
    return min((off.conf_of(r) for r in rows.values()), default=None)


# ------------------------------------------- 1. random escalation baseline
MAIN_CASCADES = [("cuad", "qwen", "sonnet", 95),
                 ("cuad", "haiku", "sonnet", 95),
                 ("kleister", "flash", "sonnet_alias", 100),
                 ("kleister", "haiku", "sonnet_alias", 100),
                 ("extractbench", "flash", "sonnet", 90),
                 ("extractbench", "flash", "gemini", 95)]
N_DRAW = 20000
rng = np.random.default_rng(20261216)


def field_rule_tp_att(ds, cheap, exp, d, T):
    """Chosen rows if doc d is escalated under the field-level rule."""
    crows = ds.by_doc[cheap].get(d, {})
    erows = ds.by_doc[exp].get(d, {})
    chosen = dict(crows)
    for k, er in erows.items():
        cr = crows.get(k)
        if cr is None or off.conf_of(cr) < T:
            chosen[k] = er
    return (sum(1 for r in chosen.values() if r["correct"]), len(chosen))


def random_baseline(ds, cheap, exp, T):
    n = len(ds.doc_ids)
    base_tp = np.array([doc_tp_att(ds, cheap, d)[0] for d in ds.doc_ids], float)
    base_att = np.array([doc_tp_att(ds, cheap, d)[1] for d in ds.doc_ids], float)
    esc_docs = [i for i, d in enumerate(ds.doc_ids)
                if (mc := min_conf(ds, cheap, d)) is None or mc < T]
    k = len(esc_docs)
    out = {"cheap_solo_f1": f1_of(base_tp.sum(), base_att.sum(), ds.ngold),
           "exp_solo_f1": f1_of(
               sum(doc_tp_att(ds, exp, d)[0] for d in ds.doc_ids),
               sum(doc_tp_att(ds, exp, d)[1] for d in ds.doc_ids), ds.ngold),
           "n_docs": n, "n_esc_confidence": k, "esc_rate": k / n,
           "cost_per_doc_matched": CPD[(ds.name, cheap)]
           + (k / n) * CPD[(ds.name, "sonnet" if exp == "sonnet_alias" else exp)]}
    for variant in ("field_rule", "full_doc"):
        if variant == "field_rule":
            alt = [field_rule_tp_att(ds, cheap, exp, d, T) for d in ds.doc_ids]
        else:
            alt = [doc_tp_att(ds, exp, d) for d in ds.doc_ids]
        dtp = np.array([a[0] for a in alt], float) - base_tp
        datt = np.array([a[1] for a in alt], float) - base_att
        # confidence cascade (gate vs offline json below)
        conf_f1 = f1_of(base_tp.sum() + dtp[esc_docs].sum(),
                        base_att.sum() + datt[esc_docs].sum(), ds.ngold)
        # analytic plug-in expectation under uniform random k-subset
        plug = f1_of(base_tp.sum() + (k / n) * dtp.sum(),
                     base_att.sum() + (k / n) * datt.sum(), ds.ngold)
        if k == 0 or k == n:
            draws = np.full(N_DRAW, conf_f1)
        else:
            # random k-subsets via argsort of random keys, chunked
            draws = np.empty(N_DRAW)
            done = 0
            while done < N_DRAW:
                m = min(2000, N_DRAW - done)
                idx = np.argsort(rng.random((m, n)), axis=1)[:, :k]
                tp = base_tp.sum() + dtp[idx].sum(axis=1)
                att = base_att.sum() + datt[idx].sum(axis=1)
                p, r = tp / att, tp / ds.ngold
                draws[done:done + m] = 2 * p * r / (p + r)
                done += m
        out[variant] = {
            "confidence_f1": conf_f1,
            "random_mean_f1": float(draws.mean()),
            "random_sd_f1": float(draws.std()),
            "random_p2p5_f1": float(np.percentile(draws, 2.5)),
            "random_p97p5_f1": float(np.percentile(draws, 97.5)),
            "analytic_plugin_expected_f1": plug,
            "confidence_minus_random_mean": conf_f1 - float(draws.mean()),
            "p_random_ge_confidence": float((draws >= conf_f1).mean()),
        }
    return out


rand_out = {}
for ds_name, cheap, exp, T in MAIN_CASCADES:
    key = f"{ds_name} {cheap}->{exp} T{T}"
    r = random_baseline(data[ds_name], cheap, exp, T)
    # gate: field-rule confidence F1 + esc must match offline json
    gate = oj["cascade"][ds_name]["pairs"][f"{cheap}->{exp}"]["field"][str(T)]
    assert abs(r["field_rule"]["confidence_f1"] - gate["f1"]) < 1e-9, key
    assert r["n_esc_confidence"] == gate["n_esc"], key
    gate_doc = oj["cascade"][ds_name]["pairs"][f"{cheap}->{exp}"]["doc"][str(T)]
    assert abs(r["full_doc"]["confidence_f1"] - gate_doc["f1"]) < 1e-9, key
    rand_out[key] = r
    fr, fd = r["field_rule"], r["full_doc"]
    print(f"RAND {key}: esc {r['n_esc_confidence']}/{r['n_docs']} "
          f"cheap {r['cheap_solo_f1']:.3f} exp {r['exp_solo_f1']:.3f} | "
          f"field conf {fr['confidence_f1']:.4f} rand {fr['random_mean_f1']:.4f}"
          f"±{fr['random_sd_f1']:.4f} [{fr['random_p2p5_f1']:.4f},"
          f"{fr['random_p97p5_f1']:.4f}] d={fr['confidence_minus_random_mean']:+.4f} "
          f"P(rand>=conf)={fr['p_random_ge_confidence']:.3f} | "
          f"fulldoc conf {fd['confidence_f1']:.4f} rand {fd['random_mean_f1']:.4f}"
          f"±{fd['random_sd_f1']:.4f} d={fd['confidence_minus_random_mean']:+.4f} "
          f"P={fd['p_random_ge_confidence']:.3f}", flush=True)

# ------------------------------------------- 2. cheap-agreement AUC
def agreement_scores(ds, cheap):
    """Per-doc (mean pairwise agreement, unanimous fraction) vs other cheap."""
    others = [m for m in off.CHEAP if m != cheap]
    mean_agr, unan = {}, {}
    for d in ds.doc_ids:
        crows = ds.by_doc[cheap].get(d, {})
        if not crows:
            mean_agr[d] = unan[d] = 0.0
            continue
        per_other, unan_hits = [], 0
        agree_by_key = defaultdict(int)
        for m in others:
            orows = ds.by_doc[m].get(d, {})
            hits = 0
            for k, cr in crows.items():
                orow = orows.get(k)
                if orow is not None and norm(orow.get("pred", "")) == \
                        norm(cr.get("pred", "")):
                    hits += 1
                    agree_by_key[k] += 1
            per_other.append(hits / len(crows))
        unan_hits = sum(1 for k in crows if agree_by_key[k] == len(others))
        mean_agr[d] = statistics.mean(per_other)
        unan[d] = unan_hits / len(crows)
    return mean_agr, unan


agr_out = {"label": "expensive doc F1 > cheap doc F1 + 0.02 (deduped, exact)",
           "score": "disagreement = 1 - mean pairwise normalised-value "
                    "agreement of designated cheap model with other 3 cheap "
                    "models over its deduped fields (missing = disagree)",
           "per_dataset_pair": {}, "means": {}, "main_pairs": {}}
MAIN_PAIRS = {("cuad", "qwen", "sonnet"), ("cuad", "haiku", "sonnet"),
              ("extractbench", "flash", "sonnet"),
              ("extractbench", "flash", "gemini"),
              ("kleister", "flash", "sonnet_alias"),
              ("kleister", "haiku", "sonnet_alias")}
for ds_name in off.DATASETS:
    ds = data[ds_name]
    exps = list(off.EXPENSIVE) + (["sonnet_alias"] if ds_name == "kleister"
                                  else [])
    agr_out["per_dataset_pair"][ds_name] = {}
    aucs, aucs_mc = [], []
    for cheap in off.CHEAP:
        mean_agr, unan = agreement_scores(ds, cheap)
        s_dis = [1 - mean_agr[d] for d in ds.doc_ids]
        s_unan = [1 - unan[d] for d in ds.doc_ids]
        s_mc = [-(min_conf(ds, cheap, d)
                  if min_conf(ds, cheap, d) is not None else -1)
                for d in ds.doc_ids]
        for exp in exps:
            y = [1 if doc_f1(ds, exp, d) > doc_f1(ds, cheap, d) + 0.02 else 0
                 for d in ds.doc_ids]
            entry = {"auc_disagreement": float(roc_auc_score(y, s_dis)),
                     "auc_nonunanimous": float(roc_auc_score(y, s_unan)),
                     "auc_neg_min_conf": float(roc_auc_score(y, s_mc)),
                     "mean_agreement": statistics.mean(mean_agr.values()),
                     "n_pos": sum(y), "n_docs": len(y)}
            agr_out["per_dataset_pair"][ds_name][f"{cheap}->{exp}"] = entry
            if exp != "sonnet_alias":
                aucs.append(entry["auc_disagreement"])
                aucs_mc.append(entry["auc_neg_min_conf"])
            if (ds_name, cheap, exp) in MAIN_PAIRS:
                agr_out["main_pairs"][f"{ds_name} {cheap}->{exp}"] = entry
    agr_out["means"][ds_name] = {
        "auc_disagreement_mean_12pairs": statistics.mean(aucs),
        "auc_neg_min_conf_mean_12pairs": statistics.mean(aucs_mc)}
    print(f"AGR {ds_name}: disagreement AUC mean(12) "
          f"{statistics.mean(aucs):.3f} vs min-conf {statistics.mean(aucs_mc):.3f}")
agr_out["cost_caveat_all4_cheap_per_doc"] = {
    ds: {"sum_cheap_cost_per_doc": sum(CPD[(ds, m)] for m in off.CHEAP),
         "frac_of_sonnet_solo": sum(CPD[(ds, m)] for m in off.CHEAP)
         / CPD[(ds, "sonnet")]}
    for ds in off.DATASETS}
print("AGR cost caveat (all-4-cheap $/doc, frac of Sonnet solo):",
      {k: (round(v["sum_cheap_cost_per_doc"], 4),
           round(v["frac_of_sonnet_solo"], 3))
       for k, v in agr_out["cost_caveat_all4_cheap_per_doc"].items()})
for k, v in agr_out["main_pairs"].items():
    print(f"  main {k}: agrAUC {v['auc_disagreement']:.3f} "
          f"unanAUC {v['auc_nonunanimous']:.3f} minconfAUC "
          f"{v['auc_neg_min_conf']:.3f} meanAgr {v['mean_agreement']:.3f} "
          f"pos {v['n_pos']}/{v['n_docs']}")

# ------------------------------------------- 3. seed label flip (CUAD cheap)
cuad = data["cuad"]
seed_by_doc = {}   # cheap -> [ {doc:{key:row}} x3 ]
for cheap in off.CHEAP:
    runs = [cuad.by_doc[cheap]]
    for s in (2, 3):
        path = (f"results/{off.MODELS[cheap]}_test102_fulltext_schema"
                f"_seed{s}.jsonl")
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        dd = defaultdict(dict)
        for (doc, key), r in off.dedupe_first(rows).items():
            dd[doc][key] = r
        runs.append(dict(dd))
    seed_by_doc[cheap] = runs


def run_doc_f1(by_doc, d):
    rows = by_doc.get(d, {})
    return f1_of(sum(1 for r in rows.values() if r["correct"]), len(rows),
                 cuad.gold_per_doc[d])


flip_out = {"label": "expensive (run1) doc F1 > cheap doc F1 + 0.02; "
                     "cheap varies over 3 seed runs, CUAD 102 docs",
            "per_pair": {}, "main_pairs": {}, "escalation_decision_flip": {}}
all_any, all_pair = [], []
for cheap in off.CHEAP:
    cheap_f1 = [[run_doc_f1(bd, d) for d in cuad.doc_ids]
                for bd in seed_by_doc[cheap]]
    for exp in off.EXPENSIVE:
        exp_f1 = [doc_f1(cuad, exp, d) for d in cuad.doc_ids]
        labels = [[1 if exp_f1[i] > cheap_f1[s][i] + 0.02 else 0
                   for i in range(len(cuad.doc_ids))] for s in range(3)]
        any_flip = statistics.mean(
            1 if len({labels[s][i] for s in range(3)}) > 1 else 0
            for i in range(len(cuad.doc_ids)))
        pair_flips = {}
        for a, b in ((0, 1), (0, 2), (1, 2)):
            pair_flips[f"seed{a+1}-seed{b+1}"] = statistics.mean(
                labels[a][i] != labels[b][i]
                for i in range(len(cuad.doc_ids)))
        entry = {"pos_rate_per_seed": [statistics.mean(l) for l in labels],
                 "any_flip_rate": any_flip,
                 "n_docs_any_flip": round(any_flip * len(cuad.doc_ids)),
                 "pairwise_flip_rates": pair_flips,
                 "mean_pairwise_flip": statistics.mean(pair_flips.values())}
        flip_out["per_pair"][f"{cheap}->{exp}"] = entry
        all_any.append(any_flip)
        all_pair.append(entry["mean_pairwise_flip"])
        if (("cuad", cheap, exp) in MAIN_PAIRS):
            flip_out["main_pairs"][f"cuad {cheap}->{exp}"] = entry
    # escalation decision flip (min conf < T or no rows)
    esc = {}
    for T in (90, 95):
        dec = []
        for bd in seed_by_doc[cheap]:
            dec.append([1 if (not bd.get(d) or min(
                off.conf_of(r) for r in bd[d].values()) < T) else 0
                for d in cuad.doc_ids])
        esc[f"T{T}"] = {
            "esc_rate_per_seed": [statistics.mean(x) for x in dec],
            "any_flip_rate": statistics.mean(
                1 if len({dec[s][i] for s in range(3)}) > 1 else 0
                for i in range(len(cuad.doc_ids))),
            "mean_pairwise_flip": statistics.mean(
                statistics.mean(dec[a][i] != dec[b][i]
                                for i in range(len(cuad.doc_ids)))
                for a, b in ((0, 1), (0, 2), (1, 2)))}
    flip_out["escalation_decision_flip"][cheap] = esc
    print(f"FLIP esc {cheap}: " + " ".join(
        f"T{T} esc{[round(x,3) for x in esc[f'T{T}']['esc_rate_per_seed']]} "
        f"anyflip {esc[f'T{T}']['any_flip_rate']:.3f}" for T in (90, 95)))
flip_out["means_12pairs"] = {"any_flip_rate": statistics.mean(all_any),
                             "mean_pairwise_flip": statistics.mean(all_pair)}
for k, v in flip_out["main_pairs"].items():
    print(f"FLIP main {k}: pos {[round(x,3) for x in v['pos_rate_per_seed']]} "
          f"any-flip {v['any_flip_rate']:.3f} ({v['n_docs_any_flip']}/102) "
          f"pairwise {v['mean_pairwise_flip']:.3f}")
print(f"FLIP mean 12 pairs: any {statistics.mean(all_any):.3f} "
      f"pairwise {statistics.mean(all_pair):.3f}")

# ------------------------------------------- 4. Spearman cost vs exact F1
def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for t in range(i, j + 1):
            r[order[t]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(xs, ys):
    rx, ry = ranks(xs), ranks(ys)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx)
           * sum((b - my) ** 2 for b in ry)) ** 0.5
    rho = num / den
    # exact two-sided permutation p over permutations of ys (ties in ys
    # make some permutations identical; counting all n! is still exact
    # for the permutation null conditional on the observed values)
    cnt = tot = 0
    for perm in itertools.permutations(ys):
        tot += 1
        rp = ranks(list(perm))
        mp = statistics.mean(rp)
        nump = sum((a - mx) * (b - mp) for a, b in zip(rx, rp))
        denp = (sum((a - mx) ** 2 for a in rx)
                * sum((b - mp) ** 2 for b in rp)) ** 0.5
        if abs(nump / denp) >= abs(rho) - 1e-12:
            cnt += 1
    return rho, cnt / tot


spear_out = {}
for ds_name in off.DATASETS:
    base = oj["cascade"][ds_name]["baselines_deduped"]
    variants = {"as_is": {m: base[m]["f1"] for m in off.MODELS}}
    if ds_name == "kleister":
        v = dict(variants["as_is"])
        v["sonnet"] = base["sonnet_alias"]["f1"]
        variants["alias_normalised_sonnet"] = v
    spear_out[ds_name] = {}
    for vname, f1s in variants.items():
        costs = [CPD[(ds_name, m)] for m in off.MODELS]
        rho, p = spearman(costs, [f1s[m] for m in off.MODELS])
        spear_out[ds_name][vname] = {
            "rho": rho, "exact_perm_p_two_sided": p, "n_models": 7,
            "models": {m: {"cost_per_doc": CPD[(ds_name, m)],
                           "exact_f1_deduped": f1s[m],
                           "cost_rank": ranks(costs)[i],
                           "f1_rank": ranks([f1s[x] for x in off.MODELS])[i]}
                       for i, m in enumerate(off.MODELS)}}
        print(f"SPEARMAN {ds_name} {vname}: rho {rho:+.3f} p {p:.3f} | "
              + " ".join(f"{m} ${CPD[(ds_name,m)]:.4f}/{f1s[m]:.3f}"
                         for m in off.MODELS))

# ------------------------------------------- 5. reasoning tokens / mode scan
usage_out = {}
key_union = {}
for ds_name in off.DATASETS:
    for m in off.MODELS:
        path = (f"results/{off.MODELS[m]}_{off.SPLIT[ds_name]}"
                f"_fulltext_schema.jsonl")
        keys = set()
        nrows = 0
        for line in open(path, encoding="utf-8"):
            if line.strip():
                keys |= set(json.loads(line).keys())
                nrows += 1
        key_union[f"{ds_name}/{m}"] = {"n_rows": nrows, "keys": sorted(keys)}
all_keys = sorted({k for v in key_union.values() for k in v["keys"]})
usage_out["main_leg_row_keys_union"] = all_keys
usage_out["main_leg_files"] = key_union
pat = re.compile(r"reasoning_tokens|completion_tokens|prompt_tokens|"
                 r"total_tokens|reasoning_effort|\"usage\"|'usage'|\busage\b",
                 re.I)
log_hits = {}
for path in sorted(glob.glob("logs/*.log") + glob.glob("logs/*.md")
                   + glob.glob("logs/*.txt")):
    try:
        txt = open(path, encoding="utf-8", errors="ignore").read()
    except OSError:
        continue
    hits = pat.findall(txt)
    if hits:
        log_hits[path] = len(hits)
usage_out["log_files_with_usage_or_reasoning_token_strings"] = log_hits
src_hits = {}
for path in sorted(glob.glob("src/*.py") + glob.glob("*.py")):
    txt = open(path, encoding="utf-8", errors="ignore").read()
    hits = [ln.strip() for ln in txt.splitlines()
            if re.search(r"reasoning|temperature|max_tokens|extra_body|"
                         r"completion\(|\"seed\"|'seed'", ln)
            and "seed2" not in ln and "seed3" not in ln
            and "random" not in ln.lower()]
    if hits:
        src_hits[path] = hits[:20]
usage_out["runner_source_param_lines"] = src_hits
usage_out["conclusion"] = (
    "No reasoning-token counts, usage objects, or reasoning-mode/effort "
    "settings are stored: main-leg rows carry only "
    f"{all_keys}; logs record aggregate $ cost and latency per doc only; "
    "runner calls litellm.completion(model=..., messages=...) with no "
    "reasoning/temperature/seed parameters (provider defaults, as paper "
    "states). Reasoning tokens, if billed, are inside aggregate cost and "
    "cannot be recovered offline.")
print("USAGE row keys:", all_keys)
print("USAGE log hits:", log_hits)
print("USAGE src param lines:", {k: len(v) for k, v in src_hits.items()})

out = {"meta": {"date": "2026-12-16", "api_calls": 0, "tex_edits": 0,
                "protocol": "schema prompt, full text, dedup-first per "
                            "(doc,key), exact tier (stored correct flags)",
                "random_baseline": f"{N_DRAW} uniform random escalated-doc "
                                   "subsets matched on n_esc (=> matched "
                                   "cost), seed 20261216",
                "gates": "confidence cascade F1/n_esc asserted equal to "
                         "offline_analyses_schema_2026-12-13.json"},
       "random_escalation_matched_rate": rand_out,
       "cheap_agreement_auc": agr_out,
       "cuad_seed_routing_label_flip": flip_out,
       "spearman_cost_vs_exact_f1": spear_out,
       "reasoning_tokens_usage_scan": usage_out}
json.dump(out, open("results/review_routing2_2026-12-16.json", "w"), indent=1)
print("wrote results/review_routing2_2026-12-16.json")
