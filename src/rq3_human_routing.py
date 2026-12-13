#!/usr/bin/env python3
"""Paper 3 — RQ3 human-in-the-loop routing (selective prediction), OFFLINE.

The user's proposal: keep a model's prediction when its self-reported
confidence is high; route everything below a threshold T to a HUMAN reviewer,
assumed always correct; measure the human-review proportion and the resulting
accuracy. This is the standard industry human-in-the-loop practice for
document extraction.

Two routing granularities, per model x dataset, thresholds
T in {0, 50, 60, 70, 80, 85, 90, 95, 99, 100} plus T=101 ("route all"):
  1. FIELD-LEVEL (primary): a field is routed iff its confidence < T.
     A routed field is corrected by the human: if the (doc, key) has a gold
     value it becomes a true positive; if it is a spurious key (no gold
     value) the human marks it absent and the attempt is removed. Gold
     fields the model never attempted are NEVER surfaced, so they stay
     false negatives — field-level human review cannot fix recall of
     unattempted fields. This is the honest reading of "review the model's
     output", and it is why field-level F1 at T=100 (or even route-all) is
     below 1.0: the ceiling is the attempt-coverage bound 2R/(1+R).
  2. DOC-LEVEL (secondary, for direct comparison with the model cascade):
     a doc is routed iff its minimum field confidence < T (docs with no rows
     always route). A routed doc is fully re-read by the human: all its gold
     fields become correct and spurious attempts are removed. At route-all
     this reaches F1 = 1.0 and STP = 1.0.

Routing rule is confidence < T, the same convention as src/rq3_routing.py
(cascade). At T=100, confidence-100 rows/docs are RETAINED — they are the
confidently-wrong problem, reported explicitly. T=101 is the route-all limit.

No API calls. Deterministic. Uses src/rq3_routing.py loaders/scoring
(imported as R, same pattern as src/rq3_prerouting.py).

Usage (from the repo root):
    .venv/bin/python src/rq3_human_routing.py [--out-dir results]
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
import rq3_routing as R  # noqa: E402

RESULTS = os.path.join(BASE, "results")
DATASETS = ["cuad", "kleister", "extractbench"]
THRESHOLDS = [0, 50, 60, 70, 80, 85, 90, 95, 99, 100, 101]  # 101 = route all
STRATA = ("single", "repeated-identical", "repeated-conflicting")

# Validation gate: headline micro-F1s from RAW rows (duplicates counted,
# exactly like the original analyzers).
EXPECTED_RAW_F1 = {
    "cuad": {"mini": 0.310},
    "kleister": {"flash": 0.491},
    "extractbench": {"haiku": 0.348},
}
EXPECTED_GOLD = {"cuad": 605, "kleister": 3423, "extractbench": 7383}


def conf_of(row):
    c = row.get("confidence")
    return 0 if c is None else c


def raw_f1(rows, ngold):
    tp = sum(1 for r in rows if r["correct"])
    att = len(rows)
    p = tp / att if att else 0.0
    rc = tp / ngold if ngold else 0.0
    return 2 * p * rc / (p + rc) if (p + rc) else 0.0


def f1_from_tp_att(tp, att, ngold):
    p = tp / att if att else 0.0
    rc = tp / ngold if ngold else 0.0
    return 2 * p * rc / (p + rc) if (p + rc) else 0.0


def field_level(by_doc, gold_keys, gold_per_doc, gold_stratum_map, doc_ids, T):
    """Human review of the model's OUTPUT fields only.

    Returns dict with overall metrics, per-stratum metrics, STP, and
    wrong-field capture counts (computed by caller from returned rows).
    by_doc: {doc: {key: row}} deduped predictions.
    gold_keys: set of (doc, key) with a gold value.
    """
    tp = 0
    att_final = 0
    n_routed = 0
    n_attempted = 0
    n_retained = 0
    n_retained_correct = 0
    tp_s = Counter()
    att_s = Counter()
    routed_s = Counter()
    att_all_s = Counter()
    gold_s = Counter()
    for (doc, key), s in gold_stratum_map.items():
        gold_s[s] += 1
    # per-doc bookkeeping for STP: doc is fully correct iff every gold key
    # was attempted and (correct or routed), and every spurious attempt
    # was routed.
    doc_ok = {d: True for d in doc_ids}
    doc_gold_attempted = Counter()
    for doc, keys in by_doc.items():
        for key, r in keys.items():
            n_attempted += 1
            c = conf_of(r)
            routed = c < T
            is_gold = (doc, key) in gold_keys
            s = gold_stratum_map.get((doc, key), r["stratum"])
            att_all_s[s] += 1
            if routed:
                n_routed += 1
                routed_s[s] += 1
                if is_gold:
                    tp += 1
                    tp_s[s] += 1
                    att_final += 1
                    att_s[s] += 1
                    doc_gold_attempted[doc] += 1
                else:
                    # spurious key: human marks it absent; attempt removed.
                    pass
            else:
                n_retained += 1
                att_final += 1
                att_s[s] += 1
                if r["correct"]:
                    n_retained_correct += 1
                    tp += 1
                    tp_s[s] += 1
                    doc_gold_attempted[doc] += 1
                else:
                    doc_ok[doc] = False
            if not is_gold and not routed:
                doc_ok[doc] = False
    ngold = sum(gold_per_doc.values())
    for d in doc_ids:
        if doc_gold_attempted[d] != gold_per_doc[d]:
            doc_ok[d] = False
    stp = sum(1 for d in doc_ids if doc_ok[d])
    by = {}
    for s in STRATA:
        by[s] = {
            "f1": f1_from_tp_att(tp_s[s], att_s[s], gold_s[s]),
            "tp": tp_s[s],
            "attempted_final": att_s[s],
            "gold": gold_s[s],
            "n_routed": routed_s[s],
            "n_attempted": att_all_s[s],
            "human_rate": routed_s[s] / att_all_s[s] if att_all_s[s] else 0.0,
        }
    return {
        "f1": f1_from_tp_att(tp, att_final, ngold),
        "p": tp / att_final if att_final else 0.0,
        "r": tp / ngold if ngold else 0.0,
        "tp": tp,
        "attempted_final": att_final,
        "gold": ngold,
        "human_rate": n_routed / n_attempted if n_attempted else 0.0,
        "n_routed": n_routed,
        "n_attempted": n_attempted,
        "n_retained": n_retained,
        "retained_acc": n_retained_correct / n_retained if n_retained else 0.0,
        "stp": stp,
        "stp_rate": stp / len(doc_ids) if doc_ids else 0.0,
        "by_stratum": by,
    }


def doc_level_exact(by_doc, gold_keys, gold_per_doc, doc_ids, T):
    """Exact doc-level routing incl. STP for unrouted docs."""
    n_routed_docs = 0
    tp = 0
    att_final = 0
    stp = 0
    ngold = sum(gold_per_doc.values())
    for d in doc_ids:
        rows = by_doc.get(d, {})
        if not rows:
            routed = True
        else:
            routed = min(conf_of(r) for r in rows.values()) < T
        if routed:
            n_routed_docs += 1
            tp += gold_per_doc[d]
            att_final += gold_per_doc[d]
            stp += 1
        else:
            ok = True
            attempted_gold = 0
            for key, r in rows.items():
                att_final += 1
                if r["correct"]:
                    tp += 1
                    attempted_gold += 1
                else:
                    ok = False
                if (d, key) not in gold_keys:
                    ok = False
            if attempted_gold != gold_per_doc[d]:
                ok = False
            if ok:
                stp += 1
    return {
        "f1": f1_from_tp_att(tp, att_final, ngold),
        "p": tp / att_final if att_final else 0.0,
        "r": tp / ngold if ngold else 0.0,
        "tp": tp,
        "attempted_final": att_final,
        "gold": ngold,
        "doc_rate": n_routed_docs / len(doc_ids) if doc_ids else 0.0,
        "n_routed_docs": n_routed_docs,
        "stp": stp,
        "stp_rate": stp / len(doc_ids) if doc_ids else 0.0,
    }


def calibration(rows_dedup):
    """Confidence behaviour of correct vs wrong fields (deduped rows)."""
    correct = [conf_of(r) for r in rows_dedup if r["correct"]]
    wrong = [conf_of(r) for r in rows_dedup if not r["correct"]]
    n = len(rows_dedup)
    conf100 = [conf_of(r) for r in rows_dedup if conf_of(r) == 100]
    conf100_wrong = sum(1 for r in rows_dedup
                        if conf_of(r) == 100 and not r["correct"])
    return {
        "n": n,
        "n_correct": len(correct),
        "n_wrong": len(wrong),
        "mean_conf_correct": sum(correct) / len(correct) if correct else 0.0,
        "mean_conf_wrong": sum(wrong) / len(wrong) if wrong else 0.0,
        "frac_wrong_ge_80": sum(1 for c in wrong if c >= 80) / len(wrong) if wrong else 0.0,
        "frac_wrong_ge_90": sum(1 for c in wrong if c >= 90) / len(wrong) if wrong else 0.0,
        "frac_wrong_eq_100": sum(1 for c in wrong if c == 100) / len(wrong) if wrong else 0.0,
        "frac_correct_lt_80": sum(1 for c in correct if c < 80) / len(correct) if correct else 0.0,
        "frac_conf100_wrong": conf100_wrong / len(conf100) if conf100 else 0.0,
        "n_conf100": len(conf100),
        "n_conf100_wrong": conf100_wrong,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=os.path.join(BASE, "results"))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(os.path.join(RESULTS, "rq3_routing_2026-12-10.json"),
              encoding="utf-8") as fh:
        cascade_ref = json.load(fh)

    out = {"meta": {
        "thresholds": THRESHOLDS,
        "routing_rule": "route iff confidence < T (same as cascade); T=101 routes all",
        "human_model": ("field-level: routed field corrected if it has a gold "
                        "value, else the spurious attempt is removed; gold "
                        "fields never attempted are never surfaced. doc-level: "
                        "routed doc fully re-read, all gold fields correct."),
        "note": ("Human assumed 100% correct: an upper bound. Confidence is "
                 "the model's self-reported 0-100 score, not a calibrated "
                 "probability."),
    }, "validation": {}, "datasets": {}, "cascade_comparison": {}}

    # ---- Validation gate 1: raw-row headline F1s -------------------------
    print("--- validation gate 1: raw-row headline F1s ---")
    gate1 = {}
    for ds, models in EXPECTED_RAW_F1.items():
        for m, exp in models.items():
            rows = R.load_rows(ds, m)
            f1 = raw_f1(rows, EXPECTED_GOLD[ds])
            ok = round(f1, 3) == exp
            print(f"  {ds:13s} {m:7s} raw F1={f1:.3f} expected={exp:.3f} "
                  f"{'OK' if ok else 'MISMATCH'}")
            assert ok, f"raw F1 mismatch {ds} {m}"
            gate1[f"{ds}/{m}"] = {"f1": round(f1, 4), "expected": exp}
    out["validation"]["gate1_raw_headline_f1"] = gate1

    # ---- Load datasets ---------------------------------------------------
    for ds in DATASETS:
        docs = R.LOADERS[ds]()
        doc_ids = [d["doc_id"] for d in docs]
        gold_per_doc = {d["doc_id"]: len(d["gold"]) for d in docs}
        gold_keys = set()
        gold_stratum_map = {}
        for d in docs:
            for k, v in d["gold"]:
                gold_keys.add((d["doc_id"], k))
                gold_stratum_map[(d["doc_id"], k)] = R.gold_stratum(d, k, v)
        assert sum(gold_per_doc.values()) == EXPECTED_GOLD[ds], ds
        rows_by_model = {m: R.load_rows(ds, m) for m in R.DATASET_MODELS[ds]}
        pred_by_model = {m: R.dedupe_first(rows_by_model[m])
                         for m in R.DATASET_MODELS[ds]}
        by_doc = {}
        for m in R.DATASET_MODELS[ds]:
            dd = defaultdict(dict)
            for (doc, key), r in pred_by_model[m].items():
                dd[doc][key] = r
            by_doc[m] = dict(dd)
        print(f"loaded {ds}: {len(docs)} docs, gold={sum(gold_per_doc.values())}")

        # ---- Validation gate 2: deduped baselines vs RQ3 JSON -----------
        for m in R.DATASET_MODELS[ds]:
            pred_m = {(doc, k): r for doc in doc_ids
                      for k, r in by_doc[m].get(doc, {}).items()}
            sc = R.score_predictions(pred_m, gold_per_doc, gold_stratum_map,
                                     doc_ids)
            ref = cascade_ref["datasets"][ds]["baselines"][m]["f1"]
            assert round(sc["f1"], 3) == round(ref, 3), \
                f"baseline mismatch {ds} {m}: {sc['f1']:.3f} vs {ref:.3f}"
        print(f"  gate 2 OK: deduped baselines match RQ3 JSON ({ds})")

        ds_out = {"ndocs": len(doc_ids), "gold": sum(gold_per_doc.values()),
                  "models": {}}
        for m in R.DATASET_MODELS[ds]:
            rows_dedup = list(pred_by_model[m].values())
            n_spurious = sum(1 for (doc, key) in pred_by_model[m]
                             if (doc, key) not in gold_keys)
            n_attempted_gold = sum(1 for (doc, key) in pred_by_model[m]
                                   if (doc, key) in gold_keys)
            r_att = n_attempted_gold / sum(gold_per_doc.values())
            ceiling = 2 * r_att / (1 + r_att) if (1 + r_att) else 0.0
            m_out = {
                "attempted": len(rows_dedup),
                "attempted_gold": n_attempted_gold,
                "attempted_gold_coverage": r_att,
                "spurious_attempts": n_spurious,
                "field_level_ceiling_f1_route_all": ceiling,
                "calibration": calibration(rows_dedup),
                "field": {},
                "doc": {},
            }
            # field-level sweep
            for T in THRESHOLDS:
                fl = field_level(by_doc[m], gold_keys, gold_per_doc,
                                 gold_stratum_map, doc_ids, T)
                # wrong-field capture at this T
                wc = {}
                for s in STRATA + ("overall",):
                    wc[s] = {"wrong": 0, "routed": 0}
                for doc, keys in by_doc[m].items():
                    for key, r in keys.items():
                        if r["correct"]:
                            continue
                        s = gold_stratum_map.get((doc, key), r["stratum"])
                        wc[s]["wrong"] += 1
                        wc["overall"]["wrong"] += 1
                        if conf_of(r) < T:
                            wc[s]["routed"] += 1
                            wc["overall"]["routed"] += 1
                for s in wc:
                    w = wc[s]["wrong"]
                    wc[s]["routed_frac"] = wc[s]["routed"] / w if w else 0.0
                    wc[s]["missed_frac"] = 1 - wc[s]["routed_frac"] if w else 0.0
                fl["wrong_capture"] = wc
                m_out["field"][str(T)] = fl
            # sanity: T=0 equals deduped baseline; route-all ceiling identity
            base = R.score_predictions(
                {(doc, k): r for doc in doc_ids
                 for k, r in by_doc[m].get(doc, {}).items()},
                gold_per_doc, gold_stratum_map, doc_ids)
            assert abs(m_out["field"]["0"]["f1"] - base["f1"]) < 1e-9, \
                f"T=0 != baseline {ds} {m}"
            fl101 = m_out["field"]["101"]
            assert abs(fl101["f1"] - ceiling) < 1e-9, \
                (f"route-all ceiling mismatch {ds} {m}: "
                 f"{fl101['f1']:.4f} vs {ceiling:.4f}")
            assert abs(fl101["p"] - 1.0) < 1e-9, f"P!=1 at route-all {ds} {m}"
            assert fl101["stp"] == sum(
                1 for d in doc_ids
                if all((d, k) in pred_by_model[m] for k, _ in
                       [g for g in docs if g["doc_id"] == d][0]["gold"])
            ), f"STP route-all mismatch {ds} {m}"
            # targets: smallest T reaching F1 0.90 / 0.95 (field-level)
            targets = {}
            for target in (0.90, 0.95):
                hit = None
                for T in THRESHOLDS:
                    if m_out["field"][str(T)]["f1"] >= target:
                        hit = {"T": T,
                               "human_rate": m_out["field"][str(T)]["human_rate"],
                               "f1": m_out["field"][str(T)]["f1"]}
                        break
                targets[str(target)] = hit  # None = unreachable
            m_out["targets_field"] = targets
            # STP milestones (field-level): first T with STP rate >0, >=0.5, >=0.9
            stp_m = {}
            for level in (0.0, 0.5, 0.9):
                hit = None
                for T in THRESHOLDS:
                    sr = m_out["field"][str(T)]["stp_rate"]
                    if (sr > 0.0 if level == 0.0 else sr >= level):
                        hit = {"T": T,
                               "human_rate": m_out["field"][str(T)]["human_rate"],
                               "stp_rate": sr}
                        break
                stp_m[str(level)] = hit
            m_out["stp_milestones_field"] = stp_m
            # doc-level sweep
            for T in THRESHOLDS:
                m_out["doc"][str(T)] = doc_level_exact(
                    by_doc[m], gold_keys, gold_per_doc, doc_ids, T)
            # doc-level route-all sanity: F1 1.0, STP 1.0
            d101 = m_out["doc"]["101"]
            assert abs(d101["f1"] - 1.0) < 1e-9 and abs(d101["stp_rate"] - 1.0) < 1e-9
            ds_out["models"][m] = m_out
        out["datasets"][ds] = ds_out

    # ---- Cascade comparison: human doc-level vs model cascade -----------
    # For each dataset: cascade upper envelope (max F1 at esc_rate <= r) over
    # all cascade_doc points; human doc-level (haiku + qwen) at matched rates.
    comp = {}
    for ds in DATASETS:
        pts = []
        for pair, sweep in cascade_ref["datasets"][ds]["cascade_doc"].items():
            for t, v in sweep.items():
                pts.append({"pair": pair, "T": int(t),
                            "esc_rate": v["esc_rate"], "f1": v["f1"]})
        pts.sort(key=lambda p: p["esc_rate"])
        # upper envelope: best F1 among points with esc_rate <= r
        env = []
        best = -1.0
        for p in pts:
            if p["f1"] > best:
                best = p["f1"]
                env.append({"esc_rate": p["esc_rate"], "f1": p["f1"],
                            "pair": p["pair"], "T": p["T"]})
        # best cascade F1 overall and its esc rate
        best_c = max(pts, key=lambda p: p["f1"])
        comp[ds] = {"cascade_best": best_c,
                    "cascade_envelope": env,
                    "human_doc_matched": {}}
        for m in ("haiku", "qwen"):
            if m not in out["datasets"][ds]["models"]:
                continue
            rows_m = []
            for T in THRESHOLDS:
                d = out["datasets"][ds]["models"][m]["doc"][str(T)]
                rows_m.append({"T": T, "doc_rate": d["doc_rate"],
                               "f1": d["f1"], "stp_rate": d["stp_rate"]})
            # human doc rate needed to reach cascade best F1
            need = None
            for r in rows_m:
                if r["f1"] >= best_c["f1"]:
                    need = r
                    break
            # human F1 at the cascade-best esc rate (smallest T with
            # doc_rate >= cascade esc rate)
            at_rate = None
            for r in rows_m:
                if r["doc_rate"] >= best_c["esc_rate"]:
                    at_rate = r
                    break
            comp[ds]["human_doc_matched"][m] = {
                "curve": rows_m,
                "doc_rate_to_reach_cascade_best_f1": need,
                "human_at_cascade_best_esc_rate": at_rate,
            }
    out["cascade_comparison"] = comp

    # ---- Write outputs ----------------------------------------------------
    with open(os.path.join(args.out_dir, "rq3_human_routing_2026-12-10.json"),
              "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False)
    print("wrote results/rq3_human_routing_2026-12-10.json")
    return out


if __name__ == "__main__":
    main()
