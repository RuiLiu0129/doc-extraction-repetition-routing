#!/usr/bin/env python3
"""Paper 3 — offline must-do analyses on schema+fulltext outputs ($0).

Reruns, on the *_fulltext_schema.jsonl outputs (cheap-4 + expensive-3):
  1. RQ3 confidence-threshold cascade (cheap -> expensive), doc + field level
  2. Rajendran-style pre-routing cross-dataset transfer (AUC, no-peek point)
  3. Human-in-the-loop routing (field + doc level, T sweep)
  4. Confidence calibration (separation, conf-100 error, bins, ECE, AUC)
  5. Strata decomposition (all models) + cost/latency table from ledgers/logs

Conventions (same as Dec 10 RQ3 scripts):
  - exact tier = stored `correct` flags; headline gate uses RAW rows and
    ngold cuad 605 / kleister 3423 / extractbench 7440 (fulltext loader).
  - routing/human/calibration use dedup-first per (doc, key).
  - Sonnet-Kleister: exact as-is (0.611); alias variant remaps
    single-underscore address keys to schema double-underscore and
    recomputes correctness (exact 0.801 / semantic 0.811 expected).
  - Costs = ACTUAL leg spend from the two schema spend ledgers, per-doc =
    leg total / dataset ndocs. Cascade cost/doc = cheap + esc_rate*exp.
  - Pre-routing features from FULL document text (models saw full text;
    no truncation anywhere in this script).

Usage (repo root): .venv/bin/python src/offline_analyses_schema_2026-12-13.py
Writes results/offline_analyses_schema_2026-12-13.json
"""
import json
import os
import re
import sys
from collections import Counter, defaultdict

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
os.chdir(BASE)

from step1_multipage_smoke import (  # noqa: E402
    count_occurrences, load_cuad, load_extractbench, load_kleister, norm, stratum,
)
from score_two_tier import canon, NONE  # noqa: E402

RESULTS = os.path.join(BASE, "results")
LOGS = os.path.join(BASE, "logs")
STRATA = ("single", "repeated-identical", "repeated-conflicting")
DATASETS = ["cuad", "kleister", "extractbench"]
NDOCS = {"cuad": 102, "kleister": 440, "extractbench": 252}
NGOLD = {"cuad": 605, "kleister": 3423, "extractbench": 7440}

MODELS = {
    "mini": "openrouter_openai_gpt-5-mini",
    "qwen": "openrouter_qwen_qwen3-235b-a22b-2507",
    "flash": "openrouter_google_gemini-3-flash-preview",
    "haiku": "openrouter_anthropic_claude-haiku-4.5",
    "sonnet": "openrouter_anthropic_claude-sonnet-4.5",
    "gpt5": "openrouter_openai_gpt-5",
    "gemini": "openrouter_google_gemini-3.1-pro-preview",
}
CHEAP = ["mini", "qwen", "flash", "haiku"]
EXPENSIVE = ["sonnet", "gpt5", "gemini"]
SPLIT = {"cuad": "test102", "kleister": "kleister-dev0", "extractbench": "extractbench-short"}

# Headline exact F1 gate (raw rows), from Dec 11 cheap-4 + Dec 13 expensive-3 scoring.
EXPECTED_F1 = {
    "cuad": {"mini": 0.259, "qwen": 0.490, "flash": 0.429, "haiku": 0.487,
             "sonnet": 0.499, "gpt5": 0.365, "gemini": 0.349},
    "kleister": {"mini": 0.749, "qwen": 0.736, "flash": 0.782, "haiku": 0.778,
                 "sonnet": 0.611, "gpt5": 0.759, "gemini": 0.780},
    "extractbench": {"mini": 0.522, "qwen": 0.528, "flash": 0.621, "haiku": 0.538,
                     "sonnet": 0.651, "gpt5": 0.602, "gemini": 0.634},
}

# Actual leg spend ($), summed over ledger rows per leg.
# logs/stage1_schema_spend_ledger.md (cheap-4) + stage2_schema_expensive3_spend_ledger.md.
# haiku-eb: ledger records $4.0151 up to the guardrail trip (doc 241/252); the
# resume spend is not in the ledger. Cheap-4 total was $25.73, ledger rows sum
# to $25.5309, so haiku-eb total ~= $4.214 (inferred, flagged in output).
LEG_COST = {
    ("cuad", "qwen"): 0.1461, ("cuad", "mini"): 0.7433,
    ("cuad", "flash"): 0.6389, ("cuad", "haiku"): 1.4327 + 0.0073,
    ("kleister", "qwen"): 0.57, ("kleister", "mini"): 2.5030,
    ("kleister", "flash"): 3.2180, ("kleister", "haiku"): 6.0812,
    ("extractbench", "qwen"): 0.3318 + 0.2337 + 0.1078,
    ("extractbench", "mini"): 3.1207, ("extractbench", "flash"): 2.3813,
    ("extractbench", "haiku"): 4.214,  # inferred, see note above
    ("extractbench", "sonnet"): 10.1780 + 2.7037 + 0.0152,
    ("cuad", "sonnet"): 4.0744 + 0.0934,
    ("extractbench", "gemini"): 8.0913 + 21.917,
    ("kleister", "sonnet"): 18.639,
    ("cuad", "gemini"): 6.1570,
    ("extractbench", "gpt5"): 19.5092,
    ("kleister", "gemini"): 23.3078,
    ("cuad", "gpt5"): 4.6477,
    ("kleister", "gpt5"): 14.4792,
}
CPD = {k: v / NDOCS[k[0]] for k, v in LEG_COST.items()}  # cost per doc

ALIAS = {"address_street_line": "address__street_line",
         "address_post_town": "address__post_town",
         "address_postcode": "address__postcode"}


def f1(tp, att, ngold):
    p = tp / att if att else 0.0
    r = tp / ngold if ngold else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def load_docs(ds):
    if ds == "cuad":
        return load_cuad(102, split="test")
    if ds == "kleister":
        return load_kleister(440, split="test")
    return load_extractbench(252)


def load_rows(ds, model):
    path = os.path.join(RESULTS, f"{MODELS[model]}_{SPLIT[ds]}_fulltext_schema.jsonl")
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def dedupe_first(rows):
    seen = {}
    for r in rows:
        k = (r["doc"], r["key"])
        if k not in seen:
            seen[k] = r
    return seen


def conf_of(r):
    c = r.get("confidence")
    return 0 if c is None else c


class DS:
    """One dataset: docs, gold, strata, per-model deduped predictions."""

    def __init__(self, name):
        self.name = name
        self.docs = load_docs(name)
        self.doc_ids = [d["doc_id"] for d in self.docs]
        self.gold_per_doc = {d["doc_id"]: len(d["gold"]) for d in self.docs}
        self.gold_val = {}
        self.gold_stratum = {}
        for d in self.docs:
            by_key = defaultdict(list)
            for k, v in d["gold"]:
                by_key[k].append(v)
                self.gold_val[(d["doc_id"], k)] = v
            norm_text = norm(d["text"])  # cache: count_occurrences re-norms per call
            for k, vals in by_key.items():
                def occ(v):
                    nv = norm(v)
                    return norm_text.count(nv) if nv and len(nv) >= 2 else 0
                n_occ = max((occ(v) for v in vals), default=0)
                fs = d.get("field_stats", {}).get(k, {"distinct": 1, "n_annot": 1})
                self.gold_stratum[(d["doc_id"], k)] = stratum(
                    n_occ, fs["distinct"], fs["n_annot"])
        self.ngold = sum(self.gold_per_doc.values())
        self.gold_s = Counter(self.gold_stratum.values())
        # note: gold_stratum keyed per (doc,key); gold pairs are unique per key
        self.raw = {}
        self.pred = {}     # model -> {(doc,key): row} deduped
        self.by_doc = {}   # model -> {doc: {key: row}}
        for m in MODELS:
            rows = load_rows(name, m)
            self.raw[m] = rows
            self.pred[m] = dedupe_first(rows)
            dd = defaultdict(dict)
            for (doc, key), r in self.pred[m].items():
                dd[doc][key] = r
            self.by_doc[m] = dict(dd)

    def add_alias_sonnet(self):
        """Kleister only: sonnet rows with key-alias remap + recomputed correct."""
        rows = []
        for r in self.raw["sonnet"]:
            r2 = dict(r)
            if r2["key"] in ALIAS:
                r2["key"] = ALIAS[r2["key"]]
            gv = self.gold_val.get((r2["doc"], r2["key"]))
            r2["correct"] = bool(gv is not None and norm(r2.get("pred", "")) == norm(gv))
            r2["stratum"] = self.gold_stratum.get((r2["doc"], r2["key"]), r2["stratum"])
            rows.append(r2)
        self.raw["sonnet_alias"] = rows
        self.pred["sonnet_alias"] = dedupe_first(rows)
        dd = defaultdict(dict)
        for (doc, key), r in self.pred["sonnet_alias"].items():
            dd[doc][key] = r
        self.by_doc["sonnet_alias"] = dict(dd)

    def score(self, pred):
        tp = sum(1 for r in pred.values() if r["correct"])
        att = len(pred)
        p, rc, f = f1(tp, att, self.ngold)
        tp_s, att_s = Counter(), Counter()
        corr_doc = Counter()
        for (doc, key), r in pred.items():
            s = self.gold_stratum.get((doc, key), r.get("stratum"))
            att_s[s] += 1
            if r["correct"]:
                tp_s[s] += 1
                corr_doc[doc] += 1
        by = {}
        for s in STRATA:
            ps, rs, fs = f1(tp_s[s], att_s[s], self.gold_s[s])
            by[s] = {"f1": fs, "p": ps, "r": rs, "tp": tp_s[s],
                     "attempted": att_s[s], "gold": self.gold_s[s]}
        stp = sum(1 for d in self.doc_ids if corr_doc.get(d, 0) == self.gold_per_doc[d])
        return {"f1": f, "p": p, "r": rc, "tp": tp, "attempted": att,
                "stp": stp, "by_stratum": by}


# ---------------------------------------------------------------------------
# 1. Cascade
# ---------------------------------------------------------------------------
THRESHOLDS = [0, 50, 60, 70, 80, 85, 90, 95, 100]


def cascade(ds, cheap, exp, T, level):
    final = {}
    esc = 0
    for d in ds.doc_ids:
        crows = ds.by_doc[cheap].get(d, {})
        erows = ds.by_doc[exp].get(d, {})
        mc = min((conf_of(r) for r in crows.values()), default=None)
        escalate = mc is None or mc < T
        if escalate:
            esc += 1
        if level == "field" and escalate:
            chosen = dict(crows)
            for k, er in erows.items():
                cr = crows.get(k)
                if cr is None or conf_of(cr) < T:
                    chosen[k] = er
        elif escalate:
            chosen = erows
        else:
            chosen = crows
        for k, r in chosen.items():
            final[(d, k)] = r
    sc = ds.score(final)
    esc_rate = esc / len(ds.doc_ids)
    exp_key = "sonnet" if exp == "sonnet_alias" else exp
    cost = CPD[(ds.name, cheap)] + esc_rate * CPD[(ds.name, exp_key)]
    return {**{k: sc[k] for k in ("f1", "p", "r", "stp")},
            "esc_rate": esc_rate, "n_esc": esc, "cost_per_doc": cost,
            "conflicting_f1": sc["by_stratum"]["repeated-conflicting"]["f1"],
            "by_stratum": sc["by_stratum"]}


def run_cascade(data):
    out = {}
    for name in DATASETS:
        ds = data[name]
        exp_models = list(EXPENSIVE) + (["sonnet_alias"] if name == "kleister" else [])
        base = {m: ds.score(ds.pred[m]) for m in list(MODELS) + (["sonnet_alias"] if name == "kleister" else [])}
        best_exp_f1 = max(base[m]["f1"] for m in EXPENSIVE)
        best_all_f1 = max(base[m]["f1"] for m in MODELS)
        pairs = {}
        for cheap in CHEAP:
            for exp in exp_models:
                pair = f"{cheap}->{exp}"
                pairs[pair] = {}
                for level in ("doc", "field"):
                    pairs[pair][level] = {
                        str(T): cascade(ds, cheap, exp, T, level) for T in THRESHOLDS}
        # highlights
        points = []
        for pair, lv in pairs.items():
            for level, sweep in lv.items():
                for T, r in sweep.items():
                    points.append({"pair": pair, "level": level, "T": int(T),
                                   "f1": r["f1"], "esc_rate": r["esc_rate"],
                                   "cost_per_doc": r["cost_per_doc"],
                                   "conflicting_f1": r["conflicting_f1"]})
        best_point = max(points, key=lambda x: x["f1"])
        def cheapest_to(target):
            cand = [p for p in points if p["f1"] >= target]
            return min(cand, key=lambda x: x["cost_per_doc"]) if cand else None
        out[name] = {
            "baselines_deduped": {m: {"f1": base[m]["f1"], "p": base[m]["p"],
                                      "r": base[m]["r"], "stp": base[m]["stp"],
                                      "cost_per_doc": CPD[(name, "sonnet" if m == "sonnet_alias" else m)],
                                      "conflicting_f1": base[m]["by_stratum"]["repeated-conflicting"]["f1"]}
                                  for m in base},
            "best_expensive_f1": best_exp_f1, "best_overall_f1": best_all_f1,
            "pairs": pairs,
            "best_cascade_point": best_point,
            "cheapest_to_99pct_best_expensive": cheapest_to(0.99 * best_exp_f1),
            "cheapest_to_100pct_best_expensive": cheapest_to(best_exp_f1),
            "cheapest_to_best_overall": cheapest_to(best_all_f1),
        }
        print(f"[cascade {name}] best_exp={best_exp_f1:.3f} best_all={best_all_f1:.3f} "
              f"best_cascade={best_point['pair']} {best_point['level']} T={best_point['T']} "
              f"F1={best_point['f1']:.3f} esc={best_point['esc_rate']:.2f} "
              f"${best_point['cost_per_doc']:.4f}/doc")
    return out


# ---------------------------------------------------------------------------
# 2. Pre-routing (Rajendran-style, full-text features)
# ---------------------------------------------------------------------------
_MONEY_RE = re.compile(r"£\s*\d[\d,]*(\.\d{1,2})?|\d{1,3}(,\d{3})+(\.\d{1,2})?|\d+\.\d{2}")
_DATE_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b|\b\d{1,2}-\d{1,2}-\d{2,4}\b"
    r"|\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?"
    r"|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2},?\s+\d{4}\b",
    re.IGNORECASE)
_NUM_RE = re.compile(r"\b\d[\d,]*(\.\d+)?\b")
FEATURE_NAMES = ["n_chars", "n_words", "n_lines", "mean_line_len", "frac_short_lines",
                 "n_money", "n_distinct_money", "money_repeat", "n_dates",
                 "n_distinct_dates", "date_repeat", "n_numbers",
                 "n_distinct_numbers", "num_repeat", "max_money_per_line",
                 "n_lines_2plus_money", "n_lines_2plus_dates",
                 "frac_lines_with_money", "frac_repeated_lines"]


def _repeat(matches, norm_fn):
    n = len(matches)
    if n == 0:
        return 0, 0, 0.0
    d = len({norm_fn(m) for m in matches})
    return n, d, 1.0 - d / n


def extract_features(text):
    t = text  # FULL text, no truncation
    lines = t.split("\n")
    n_lines = max(1, len(lines))
    money = _MONEY_RE.findall(t)
    dates = _DATE_RE.findall(t)
    nums = _NUM_RE.findall(t)
    n_m, d_m, r_m = _repeat(money, norm)
    nd = lambda s: re.sub(r"\s+", " ", s.lower().replace(",", "")).strip()
    n_dt, d_dt, r_dt = _repeat(dates, nd)
    n_n, d_n, r_n = _repeat(nums, lambda s: s.replace(",", ""))
    per_money, per_dates, lines_money = [], [], 0
    for ln in lines:
        lm = {norm(m) for m in _MONEY_RE.findall(ln)}
        ld = {nd(m) for m in _DATE_RE.findall(ln)}
        per_money.append(len(lm))
        per_dates.append(len(ld))
        if lm:
            lines_money += 1
    norm_lines = [re.sub(r"\s+", " ", ln.lower()).strip() for ln in lines]
    cnt = Counter(x for x in norm_lines if len(x) >= 20)
    repeated = sum(1 for x in norm_lines if len(x) >= 20 and cnt[x] >= 2)
    short = sum(1 for ln in lines if len(ln) <= 10)
    return [len(t), len(t.split()), n_lines, len(t) / n_lines, short / n_lines,
            n_m, d_m, r_m, n_dt, d_dt, r_dt, n_n, d_n, r_n,
            max(per_money) if per_money else 0,
            sum(1 for x in per_money if x >= 2),
            sum(1 for x in per_dates if x >= 2),
            lines_money / n_lines, repeated / n_lines]


TAU = 0.02
SEED = 42


def doc_aggregates(ds, model):
    """per-doc (tp, attempted) for fast routing evaluation."""
    out = {}
    for d in ds.doc_ids:
        rows = ds.by_doc[model].get(d, {})
        out[d] = (sum(1 for r in rows.values() if r["correct"]), len(rows))
    return out


def routed_f1_cost(ds, cheap_agg, exp_agg, routed, cheap, exp):
    tp = att = 0
    for d in ds.doc_ids:
        a = exp_agg[d] if d in routed else cheap_agg[d]
        tp += a[0]
        att += a[1]
    _, _, f = f1(tp, att, ds.ngold)
    esc_rate = len(routed) / len(ds.doc_ids)
    cost = (1 - esc_rate) * CPD[(ds.name, cheap)] + esc_rate * CPD[(ds.name, exp)]
    return f, cost, esc_rate


def run_prerouting(data):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD

    feats = {name: {d["doc_id"]: extract_features(d["text"]) for d in data[name].docs}
             for name in DATASETS}
    texts = {name: {d["doc_id"]: d["text"] for d in data[name].docs} for name in DATASETS}
    agg = {(name, m): doc_aggregates(data[name], m) for name in DATASETS for m in MODELS}
    base_f1 = {(name, m): data[name].score(data[name].pred[m])["f1"]
               for name in DATASETS for m in MODELS}

    def doc_f1_map(name, model):
        ds = data[name]
        out = {}
        for d in ds.doc_ids:
            tp, att = agg[(name, model)][d]
            _, _, f = f1(tp, att, ds.gold_per_doc[d])
            out[d] = f
        return out

    def make_router(kind):
        if kind == "rf":
            return RandomForestClassifier(n_estimators=300, random_state=SEED,
                                          n_jobs=-1, class_weight="balanced_subsample")
        if kind == "lr":
            return Pipeline([("sc", StandardScaler()),
                             ("clf", LogisticRegression(max_iter=1000,
                                                        class_weight="balanced",
                                                        random_state=SEED))])
        return Pipeline([("tf", TfidfVectorizer(max_features=3000, sublinear_tf=True, min_df=2)),
                         ("svd", TruncatedSVD(n_components=50, random_state=SEED)),
                         ("clf", LogisticRegression(max_iter=1000,
                                                    class_weight="balanced",
                                                    random_state=SEED))])

    out = {"tau": TAU, "features": FEATURE_NAMES, "directions": {}}
    deployable = Counter()
    total = Counter()
    for train_ds in DATASETS:
        for test_ds in DATASETS:
            if train_ds == test_ds:
                continue
            direction = f"{train_ds}->{test_ds}"
            tr, te = data[train_ds], data[test_ds]
            Xtr = np.array([feats[train_ds][i] for i in tr.doc_ids], dtype=float)
            Xte = np.array([feats[test_ds][i] for i in te.doc_ids], dtype=float)
            Ttr = [texts[train_ds][i] for i in tr.doc_ids]
            Tte = [texts[test_ds][i] for i in te.doc_ids]
            dir_out = {}
            out["directions"][direction] = dir_out
            for cheap in CHEAP:
                for exp in EXPENSIVE:
                    pair = f"{cheap}->{exp}"
                    f1c_tr, f1e_tr = doc_f1_map(train_ds, cheap), doc_f1_map(train_ds, exp)
                    f1c_te, f1e_te = doc_f1_map(test_ds, cheap), doc_f1_map(test_ds, exp)
                    ytr = np.array([1 if f1e_tr[i] - f1c_tr[i] > TAU else 0
                                    for i in tr.doc_ids], dtype=int)
                    yte = np.array([1 if f1e_te[i] - f1c_te[i] > TAU else 0
                                    for i in te.doc_ids], dtype=int)
                    target_tr = base_f1[(train_ds, exp)] - TAU
                    target_te = base_f1[(test_ds, exp)] - TAU
                    pair_out = {"train_pos_rate": float(ytr.mean()),
                                "test_pos_rate": float(yte.mean()),
                                "cheap_f1_test": base_f1[(test_ds, cheap)],
                                "exp_f1_test": base_f1[(test_ds, exp)],
                                "target_f1_test": target_te, "routers": {}}
                    dir_out[pair] = pair_out
                    for kind in ("rf", "lr", "tfidf"):
                        Xtr_k = Ttr if kind == "tfidf" else Xtr
                        Xte_k = Tte if kind == "tfidf" else Xte
                        n_pos, n_neg = int(ytr.sum()), len(ytr) - int(ytr.sum())
                        n_splits = min(5, n_pos, n_neg)
                        r_out = {}
                        if n_splits < 2:
                            r_out["error"] = f"minority class too small (pos={n_pos})"
                            pair_out["routers"][kind] = r_out
                            continue
                        cv = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                             random_state=SEED)
                        oof = cross_val_predict(make_router(kind), Xtr_k, ytr, cv=cv,
                                                method="predict_proba")[:, 1]
                        r_out["cv_auc_train_reference"] = float(roc_auc_score(ytr, oof))
                        # no-peek threshold: min cost on train OOF s.t. F1 >= target
                        best = None
                        for t in [0.0] + sorted(set(float(x) for x in oof), reverse=True) + [1.0]:
                            routed = {d for d, p in zip(tr.doc_ids, oof) if p >= t}
                            f, c, _ = routed_f1_cost(tr, agg[(train_ds, cheap)],
                                                     agg[(train_ds, exp)], routed, cheap, exp)
                            if f >= target_tr and (best is None or c < best[1]):
                                best = (t, c, f)
                        t_star = best[0] if best else 0.0
                        r_out["threshold_nopeek"] = t_star
                        r_out["tolerance_met_on_train_oof"] = best is not None
                        router = make_router(kind)
                        router.fit(Xtr_k, ytr)
                        p_te = router.predict_proba(Xte_k)[:, 1]
                        r_out["auc_test"] = (float(roc_auc_score(yte, p_te))
                                             if len(set(yte.tolist())) == 2 else None)
                        routed = {d for d, p in zip(te.doc_ids, p_te) if p >= t_star}
                        f, c, esc = routed_f1_cost(te, agg[(test_ds, cheap)],
                                                   agg[(test_ds, exp)], routed, cheap, exp)
                        r_out["nopeek"] = {"f1": f, "cost_per_doc": c, "esc_rate": esc,
                                           "meets_target": bool(f >= target_te),
                                           "cheaper_than_expensive": bool(c < CPD[(test_ds, exp)])}
                        pair_out["routers"][kind] = r_out
                        total[kind] += 1
                        if r_out["nopeek"]["meets_target"] and r_out["nopeek"]["cheaper_than_expensive"]:
                            deployable[kind] += 1
            aucs = [dir_out[p]["routers"].get("rf", {}).get("auc_test") for p in dir_out]
            aucs = [a for a in aucs if a is not None]
            print(f"[prerouting {direction}] rf AUC mean={sum(aucs)/len(aucs):.3f} "
                  f"range {min(aucs):.3f}-{max(aucs):.3f}")
    out["deployable_nopeek"] = {k: {"deployable": deployable[k], "total": total[k]}
                                for k in total}
    return out


# ---------------------------------------------------------------------------
# 3. Human-in-the-loop
# ---------------------------------------------------------------------------
HUMAN_T = [0, 50, 60, 70, 80, 85, 90, 95, 99, 100, 101]


def human_field(ds, model, T):
    gold_keys = set(ds.gold_val.keys())
    tp = att_final = n_routed = n_att = 0
    tp_s, att_s, routed_s, att_all_s = Counter(), Counter(), Counter(), Counter()
    doc_ok = {d: True for d in ds.doc_ids}
    doc_gold_att = Counter()
    for (doc, key), r in ds.pred[model].items():
        n_att += 1
        s = ds.gold_stratum.get((doc, key), r.get("stratum"))
        att_all_s[s] += 1
        is_gold = (doc, key) in gold_keys
        if conf_of(r) < T:
            n_routed += 1
            routed_s[s] += 1
            if is_gold:
                tp += 1
                tp_s[s] += 1
                att_final += 1
                att_s[s] += 1
                doc_gold_att[doc] += 1
        else:
            att_final += 1
            att_s[s] += 1
            if r["correct"]:
                tp += 1
                tp_s[s] += 1
                doc_gold_att[doc] += 1
            else:
                doc_ok[doc] = False
            if not is_gold:
                doc_ok[doc] = False
    for d in ds.doc_ids:
        if doc_gold_att[d] != ds.gold_per_doc[d]:
            doc_ok[d] = False
    p, rc, f = f1(tp, att_final, ds.ngold)
    by = {}
    for s in STRATA:
        _, _, fs = f1(tp_s[s], att_s[s], ds.gold_s[s])
        by[s] = {"f1": fs, "human_rate": routed_s[s] / att_all_s[s] if att_all_s[s] else 0.0,
                 "n_routed": routed_s[s], "n_attempted": att_all_s[s], "gold": ds.gold_s[s]}
    return {"f1": f, "p": p, "r": rc, "human_rate": n_routed / n_att if n_att else 0.0,
            "n_routed": n_routed, "n_attempted": n_att,
            "stp": sum(1 for d in ds.doc_ids if doc_ok[d]), "by_stratum": by}


def human_doc(ds, model, T):
    gold_keys = set(ds.gold_val.keys())
    n_routed = tp = att_final = stp = 0
    for d in ds.doc_ids:
        rows = ds.by_doc[model].get(d, {})
        routed = (not rows) or min(conf_of(r) for r in rows.values()) < T
        if routed:
            n_routed += 1
            tp += ds.gold_per_doc[d]
            att_final += ds.gold_per_doc[d]
            stp += 1
        else:
            ok = True
            att_gold = 0
            for key, r in rows.items():
                att_final += 1
                if r["correct"]:
                    tp += 1
                    att_gold += 1
                else:
                    ok = False
                if (d, key) not in gold_keys:
                    ok = False
            if att_gold != ds.gold_per_doc[d]:
                ok = False
            if ok:
                stp += 1
    p, rc, f = f1(tp, att_final, ds.ngold)
    return {"f1": f, "p": p, "r": rc, "doc_rate": n_routed / len(ds.doc_ids),
            "n_routed_docs": n_routed, "stp": stp}


def run_human(data):
    out = {}
    for name in DATASETS:
        ds = data[name]
        models = list(MODELS) + (["sonnet_alias"] if name == "kleister" else [])
        ds_out = {}
        for m in models:
            gold_keys = set(ds.gold_val.keys())
            n_att_gold = sum(1 for k in ds.pred[m] if k in gold_keys)
            coverage = n_att_gold / ds.ngold
            ceiling = 2 * coverage / (1 + coverage) if coverage else 0.0
            field = {str(T): human_field(ds, m, T) for T in HUMAN_T}
            doc = {str(T): human_doc(ds, m, T) for T in HUMAN_T}
            targets = {}
            for target in (0.90, 0.95):
                hit = None
                for T in HUMAN_T:
                    if field[str(T)]["f1"] >= target:
                        hit = {"T": T, "human_rate": field[str(T)]["human_rate"],
                               "f1": field[str(T)]["f1"]}
                        break
                targets[str(target)] = hit
            ds_out[m] = {"attempted_gold_coverage": coverage,
                         "field_ceiling_f1_route_all": ceiling,
                         "field": field, "doc": doc, "targets_field": targets}
            print(f"[human {name} {m}] base={field['0']['f1']:.3f} "
                  f"T80 rate={field['80']['human_rate']:.2f} F1={field['80']['f1']:.3f} "
                  f"T95 rate={field['95']['human_rate']:.2f} F1={field['95']['f1']:.3f} "
                  f"ceiling={ceiling:.3f}")
        out[name] = ds_out
    return out


# ---------------------------------------------------------------------------
# 4. Calibration
# ---------------------------------------------------------------------------
BINS = [(0, 50), (50, 70), (70, 80), (80, 90), (90, 95), (95, 99), (99, 100), (100, 101)]


def run_calibration(data):
    from sklearn.metrics import roc_auc_score
    out = {}
    for name in DATASETS:
        ds = data[name]
        models = list(MODELS) + (["sonnet_alias"] if name == "kleister" else [])
        ds_out = {}
        for m in models:
            rows = list(ds.pred[m].values())
            corr = [conf_of(r) for r in rows if r["correct"]]
            wrong = [conf_of(r) for r in rows if not r["correct"]]
            c100 = [r for r in rows if conf_of(r) == 100]
            c100_wrong = sum(1 for r in c100 if not r["correct"])
            bins = []
            ece = 0.0
            for lo, hi in BINS:
                brs = [r for r in rows if lo <= conf_of(r) < hi]
                if not brs:
                    bins.append({"bin": f"{lo}-{hi-1 if hi<=100 else 100}", "n": 0})
                    continue
                acc = sum(1 for r in brs if r["correct"]) / len(brs)
                mean_conf = sum(conf_of(r) for r in brs) / len(brs)
                ece += len(brs) / len(rows) * abs(acc - mean_conf / 100.0)
                bins.append({"bin": f"{lo}-{hi-1 if hi<=100 else 100}", "n": len(brs),
                             "mean_conf": mean_conf, "accuracy": acc})
            auc = None
            if corr and wrong:
                auc = float(roc_auc_score([1 if r["correct"] else 0 for r in rows],
                                          [conf_of(r) for r in rows]))
            ds_out[m] = {
                "n": len(rows), "n_correct": len(corr), "n_wrong": len(wrong),
                "mean_conf_correct": sum(corr) / len(corr) if corr else 0.0,
                "mean_conf_wrong": sum(wrong) / len(wrong) if wrong else 0.0,
                "separation": (sum(corr) / len(corr) - sum(wrong) / len(wrong))
                              if corr and wrong else None,
                "conf_auc_correct_vs_wrong": auc,
                "n_conf100": len(c100), "n_conf100_wrong": c100_wrong,
                "frac_conf100_wrong": c100_wrong / len(c100) if c100 else 0.0,
                "frac_wrong_ge_80": sum(1 for c in wrong if c >= 80) / len(wrong) if wrong else 0.0,
                "frac_wrong_ge_90": sum(1 for c in wrong if c >= 90) / len(wrong) if wrong else 0.0,
                "frac_correct_lt_80": sum(1 for c in corr if c < 80) / len(corr) if corr else 0.0,
                "ece_8bin": ece, "bins": bins,
            }
            d = ds_out[m]
            print(f"[calib {name} {m}] sep={d['separation']:.1f} auc={auc:.3f} "
                  f"conf100_wrong={d['frac_conf100_wrong']:.2f} ({c100_wrong}/{len(c100)}) "
                  f"ece={ece:.3f}")
        out[name] = ds_out
    return out


# ---------------------------------------------------------------------------
# 5. Strata + cost/latency
# ---------------------------------------------------------------------------
def run_strata(data):
    out = {}
    for name in DATASETS:
        ds = data[name]
        models = list(MODELS) + (["sonnet_alias"] if name == "kleister" else [])
        ds_out = {"gold_by_stratum": dict(ds.gold_s), "models": {}}
        for m in models:
            sc = ds.score(ds.pred[m])
            ds_out["models"][m] = {"f1": sc["f1"], "by_stratum": sc["by_stratum"]}
        out[name] = ds_out
    return out


LEG_LOG_FILES = {
    # (dataset, model) -> log filename stems in logs/
    ("cuad", "qwen"): ["stage1_schema_qwen_cuad"], ("cuad", "mini"): ["stage1_schema_mini_cuad"],
    ("cuad", "flash"): ["stage1_schema_flash_cuad"], ("cuad", "haiku"): ["stage1_schema_haiku_cuad"],
    ("kleister", "qwen"): ["stage1_schema_qwen_kleister", "stage1_schema_qwen_kleister_resume"],
    ("kleister", "mini"): ["stage1_schema_mini_kleister"],
    ("kleister", "flash"): ["stage1_schema_flash_kleister"],
    ("kleister", "haiku"): ["stage1_schema_haiku_kleister"],
    ("extractbench", "qwen"): ["stage1_schema_qwen_eb", "stage1_schema_qwen_eb_resume"],
    ("extractbench", "mini"): ["stage1_schema_mini_eb", "stage1_schema_mini_eb_resume"],
    ("extractbench", "flash"): ["stage1_schema_flash_eb", "stage1_schema_flash_eb_resume"],
    ("extractbench", "haiku"): ["stage1_schema_haiku_eb"],
    ("cuad", "sonnet"): ["stage2_schema_sonnet_cuad", "stage2_schema_sonnet_cuad_resume"],
    ("kleister", "sonnet"): ["stage2_schema_sonnet_kleister", "stage2_schema_sonnet_kleister_resume"],
    ("extractbench", "sonnet"): ["stage2_schema_sonnet_eb", "stage2_schema_sonnet_eb_resume"],
    ("cuad", "gpt5"): ["stage2_schema_gpt5_cuad"],
    ("kleister", "gpt5"): ["stage2_schema_gpt5_kleister"],
    ("extractbench", "gpt5"): ["stage2_schema_gpt5_eb", "stage2_schema_gpt5_eb_resume"],
    ("cuad", "gemini"): ["stage2_schema_gemini_cuad"],
    ("kleister", "gemini"): ["stage2_schema_gemini_kleister"],
    ("extractbench", "gemini"): ["stage2_schema_gemini_eb", "stage2_schema_gemini_eb_resume"],
}
_LAT_RE = re.compile(r"^(\S+): \$[\d.]+ total so far, ([\d.]+)s")


def run_cost_latency():
    out = {}
    for (ds_name, model), stems in sorted(LEG_LOG_FILES.items()):
        per_doc = defaultdict(float)
        n_entries = 0
        for stem in stems:
            path = os.path.join(LOGS, stem + ".log")
            if not os.path.exists(path):
                continue
            with open(path, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    mm = _LAT_RE.match(line)
                    if mm:
                        per_doc[mm.group(1)] += float(mm.group(2))
                        n_entries += 1
        vals = sorted(per_doc.values())
        lat = None
        if vals:
            lat = {"docs_covered": len(vals), "n_entries": n_entries,
                   "mean_s_per_doc_summed": sum(vals) / len(vals),
                   "median_s_per_doc_summed": vals[len(vals) // 2]}
        out[f"{ds_name}/{model}"] = {
            "leg_cost_total": LEG_COST[(ds_name, model)],
            "cost_per_doc": CPD[(ds_name, model)],
            "ndocs": NDOCS[ds_name], "latency": lat,
            "log_files": [s + ".log" for s in stems],
        }
        print(f"[cost {ds_name}/{model}] ${LEG_COST[(ds_name, model)]:.2f} "
              f"(${CPD[(ds_name, model)]:.4f}/doc) latency="
              f"{lat['mean_s_per_doc_summed']:.1f}s mean over {lat['docs_covered']} docs"
              if lat else f"[cost {ds_name}/{model}] ${LEG_COST[(ds_name, model)]:.2f} latency=n/a")
    return out


def main():
    data = {name: DS(name) for name in DATASETS}
    data["kleister"].add_alias_sonnet()

    # ---- Validation gate: raw-row exact F1 vs recorded schema numbers ----
    print("--- validation gate (raw rows) ---")
    gate = {}
    ok_all = True
    for name in DATASETS:
        ds = data[name]
        assert len(ds.docs) == NDOCS[name], (name, len(ds.docs))
        assert ds.ngold == NGOLD[name], (name, ds.ngold)
        for m in MODELS:
            rows = ds.raw[m]
            tp = sum(1 for r in rows if r["correct"])
            _, _, f = f1(tp, len(rows), ds.ngold)
            exp = EXPECTED_F1[name][m]
            ok = abs(f - exp) <= 0.0015
            ok_all &= ok
            gate[f"{name}/{m}"] = {"f1": f, "expected": exp, "rows": len(rows),
                                   "docs_seen": len({r['doc'] for r in rows})}
            print(f"  {name:13s} {m:7s} F1={f:.3f} expected={exp:.3f} {'OK' if ok else 'MISMATCH'}")
    # Sonnet-Kleister alias gate: exact 0.801 / semantic 0.811
    ds = data["kleister"]
    rows = ds.raw["sonnet_alias"]
    tp = sum(1 for r in rows if r["correct"])
    _, _, f_alias = f1(tp, len(rows), ds.ngold)
    sem_gold = {d: Counter((k, canon(v)) for k, v in
                            [(kk, ds.gold_val[(d, kk)]) for kk in
                             {k for (dd, k) in ds.gold_val if dd == d}])
                for d in ds.doc_ids}
    tp_sem = 0
    for r in rows:
        item = (r["key"], canon(r.get("pred", "")))
        if item[1] != NONE and sem_gold[r["doc"]].get(item, 0) > 0:
            sem_gold[r["doc"]][item] -= 1
            tp_sem += 1
    _, _, f_alias_sem = f1(tp_sem, len(rows), ds.ngold)
    print(f"  kleister sonnet_alias exact F1={f_alias:.3f} (expected 0.801) "
          f"semantic F1={f_alias_sem:.3f} (expected 0.811)")
    gate["kleister/sonnet_alias"] = {"exact_f1": f_alias, "semantic_f1": f_alias_sem}
    if not ok_all:
        print("GATE FAILED")
        sys.exit(3)
    print("gate PASSED")

    results = {
        "meta": {
            "date": "2026-12-13",
            "inputs": "results/*_fulltext_schema.jsonl (cheap-4 + expensive-3, 7 models x 3 datasets)",
            "exact_tier": "stored correct flags; ngold cuad 605 / kleister 3423 / extractbench 7440",
            "dedup": "routing/human/calibration dedupe first row per (doc,key); headline gate raw rows",
            "costs": "actual leg spend from logs/stage1_schema_spend_ledger.md + "
                     "logs/stage2_schema_expensive3_spend_ledger.md; per-doc = leg total / ndocs; "
                     "haiku-eb total $4.214 inferred (ledger $4.0151 to doc 241 + resume unrecorded; "
                     "cheap-4 total $25.73)",
            "latency": "per-doc summed seconds from leg log lines 'doc: $X total so far, Ys' "
                       "(retries summed); legs whose main log was overwritten by a resume run "
                       "have partial/no coverage and are marked as such",
            "sonnet_kleister": "exact as-is 0.611; sonnet_alias = key-alias normalised "
                               "(exact 0.801 / semantic 0.811), footnote reporting per Rui 2026-12-13",
            "no_truncation": "all analyses on complete schema outputs; pre-routing features on full text",
        },
        "validation_gate": gate,
        "cascade": run_cascade(data),
        "prerouting": run_prerouting(data),
        "human": run_human(data),
        "calibration": run_calibration(data),
        "strata": run_strata(data),
        "cost_latency": run_cost_latency(),
    }
    out_path = os.path.join(RESULTS, "offline_analyses_schema_2026-12-13.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1, ensure_ascii=False)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
