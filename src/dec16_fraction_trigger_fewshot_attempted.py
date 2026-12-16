#!/usr/bin/env python3
"""Dec 16 offline diagnostics ($0, no API calls, read-only inputs).

1. Fraction-vs-any escalation trigger: extraction of the W5 trigger block of
   src/reviewW_routing_probe_2026-12-15.py (whose output json is missing),
   same splits/protocol as src/review5_analyses_2026-12-14.py / paper:
   20 splits, seeds 20261214..20261233, 30 calibration docs sampled with
   random.Random(seed).sample(doc_ids, 30), eval = remaining docs;
   T in {80,85,90,95,98} chosen by max calibration micro-F1 (exact tier,
   dedupe-first rows); cascade = escalate doc in full, sub-T/missing fields
   take expensive value, other fields keep cheap value; cost/doc =
   cheap_cpd + esc_rate * expensive_cpd (billed leg cost / ndocs from
   results/offline_analyses_schema_2026-12-13.json), % solo vs Sonnet solo.
   Fraction trigger: escalate iff fraction of cheap fields with conf < T
   strictly exceeds phi, phi in {0,.05,.10,.15,.20,.25,1/3,.5}
   (phi=0 is exactly the paper's any-field trigger; a doc with no cheap
   rows always escalates). Extra labelled mode fraction_phi_positive
   restricts phi>0 so the trigger is genuinely field-count-normalised.
2. Few-shot attempted-rate decomposition: Dec 16 few-shot rows
   (results/dec16_fewshot_<m>*.jsonl) vs zero-shot 41-label rows
   (results/legA_fulllabel_<m>*.jsonl), loaded exactly as
   src/analyze_dec16.py (sorted glob, dedupe-first per (doc,key));
   attempted = gold key with non-empty pred. Non-attempted gold fields are
   split into unparseable-sentinel doc / missing doc / row present but
   empty-or-null pred / key omitted from a parseable doc.

Writes results/dec16_fraction_trigger_fewshot_attempted.json + .md (new).
Run: .venv/bin/python src/dec16_fraction_trigger_fewshot_attempted.py
"""
import glob, importlib.util, json, os, random, statistics, sys
from collections import Counter, defaultdict

os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src")); os.chdir(BASE)

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

off = _load("off", "src/offline_analyses_schema_2026-12-13.py")
leg = _load("legab", "src/run_legAB_2026-12-15.py")
from step1_multipage_smoke import norm, stratum, count_occurrences

oj = json.load(open("results/offline_analyses_schema_2026-12-13.json"))
CPD = {(ds, m): oj["cost_latency"][f"{ds}/{m}"]["cost_per_doc"]
       for ds in ("cuad", "extractbench") for m in ("qwen", "flash", "sonnet", "gemini")}
SEEDS = list(range(20261214, 20261234))
PHIS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 1 / 3, 0.5]
TS = (80, 85, 90, 95, 98)

class FastDS:
    def __init__(self, name, models):
        self.name = name
        self.docs = off.load_docs(name)
        self.doc_ids = [d["doc_id"] for d in self.docs]
        self.gold_per_doc = {d["doc_id"]: len(d["gold"]) for d in self.docs}
        self.ngold = sum(self.gold_per_doc.values())
        self.pred, self.by_doc = {}, {}
        for m in models:
            self.pred[m] = off.dedupe_first(off.load_rows(name, m))
            dd = defaultdict(dict)
            for (doc, key), r in self.pred[m].items(): dd[doc][key] = r
            self.by_doc[m] = dict(dd)

data = {"cuad": FastDS("cuad", ("qwen", "sonnet")),
        "extractbench": FastDS("extractbench", ("flash", "sonnet", "gemini"))}
print("loaded", {n: (len(data[n].doc_ids), data[n].ngold) for n in data}, flush=True)

def f1_of(tp, att, gold): return off.f1(tp, att, gold)[2]

def cascade_pred(ds, cheap, exp, T, docs, phi=0.0):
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
    cost = CPD[(ds_name, cheap)] + esc_rate * CPD[(ds_name, exp)]
    return {"f1": score_subset(ds, pred, docs), "esc_rate": esc_rate,
            "cost_per_doc": cost, "cost_frac_sonnet_solo": cost / CPD[(ds_name, "sonnet")]}

def heldout_trigger(ds_name, cheap, exp, mode):
    ds = data[ds_name]; rows = []
    if mode.startswith("any"):
        grid = [(T, 0.0) for T in TS]
    elif mode == "fraction":
        grid = [(T, p) for T in TS for p in PHIS]
    else:  # fraction_phi_positive
        grid = [(T, p) for T in TS for p in PHIS if p > 0]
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
            best = sorted(scored, key=lambda x: (-x[0], x[1]))[0]  # tie -> lowest cal cost
        _, _, T, phi = best
        r = cascade_eval(ds_name, cheap, exp, T, ev, phi)
        rows.append({"seed": seed, "chosen_T": T, "chosen_phi": phi,
                     "eval_f1": r["f1"], "esc_rate": r["esc_rate"],
                     "cost_per_doc": r["cost_per_doc"],
                     "cost_frac_sonnet_solo": r["cost_frac_sonnet_solo"],
                     "sonnet_solo_eval_f1": solo_f1(ds, "sonnet", ev),
                     "cheap_solo_eval_f1": solo_f1(ds, cheap, ev),
                     "exp_solo_eval_f1": solo_f1(ds, exp, ev)})
    mean = lambda k: statistics.mean(r[k] for r in rows)
    return {"eval_f1_mean": mean("eval_f1"), "eval_f1_sd": statistics.stdev(r["eval_f1"] for r in rows),
            "cost_frac_sonnet_mean": mean("cost_frac_sonnet_solo"),
            "cost_frac_sonnet_sd": statistics.stdev(r["cost_frac_sonnet_solo"] for r in rows),
            "cost_frac_sonnet_min": min(r["cost_frac_sonnet_solo"] for r in rows),
            "cost_frac_sonnet_max": max(r["cost_frac_sonnet_solo"] for r in rows),
            "cost_per_doc_mean": mean("cost_per_doc"), "esc_mean": mean("esc_rate"),
            "sonnet_solo_eval_mean": mean("sonnet_solo_eval_f1"),
            "cheap_solo_eval_mean": mean("cheap_solo_eval_f1"),
            "exp_solo_eval_mean": mean("exp_solo_eval_f1"),
            "f1_minus_sonnet_mean": statistics.mean(r["eval_f1"] - r["sonnet_solo_eval_f1"] for r in rows),
            "f1_minus_cheap_mean": statistics.mean(r["eval_f1"] - r["cheap_solo_eval_f1"] for r in rows),
            "multiple_of_cheap_cost": mean("cost_per_doc") / CPD[(ds_name, cheap)],
            "cheap_cost_frac_sonnet_solo": CPD[(ds_name, cheap)] / CPD[(ds_name, "sonnet")],
            "n_splits_cost_ge_sonnet": sum(r["cost_frac_sonnet_solo"] >= 1 for r in rows),
            "n_splits_f1_ge_sonnet_and_cost_lt_sonnet": sum(
                r["eval_f1"] >= r["sonnet_solo_eval_f1"] and r["cost_frac_sonnet_solo"] < 1 for r in rows),
            "n_splits_f1_gt_cheap": sum(r["eval_f1"] > r["cheap_solo_eval_f1"] for r in rows),
            "chosen_counts": dict(Counter(f"T{r['chosen_T']}/phi{r['chosen_phi']:.3f}" for r in rows)),
            "rows": rows}

trig = {}
for ds_name, cheap, exp in (("cuad", "qwen", "sonnet"), ("extractbench", "flash", "sonnet"),
                            ("extractbench", "flash", "gemini")):
    key = f"{ds_name} {cheap}->{exp}"; trig[key] = {}
    for mode in ("any_original", "any_costtie", "fraction", "fraction_phi_positive"):
        a = heldout_trigger(ds_name, cheap, exp, mode); trig[key][mode] = a
        print("trigger", key, mode, "F1", round(a["eval_f1_mean"], 4),
              "costfrac", round(a["cost_frac_sonnet_mean"], 3), "esc", round(a["esc_mean"], 3),
              "overshoot", a["n_splits_cost_ge_sonnet"], a["chosen_counts"], flush=True)
    ds = data[ds_name]; pts = []
    for T in TS:
        for phi in PHIS:
            pts.append({"T": T, "phi": phi, **cascade_eval(ds_name, cheap, exp, T, ds.doc_ids, phi)})
    son_f1 = solo_f1(ds, "sonnet", ds.doc_ids)
    trig[key]["full_data"] = {
        "sonnet_solo_f1": son_f1, "cheap_solo_f1": solo_f1(ds, cheap, ds.doc_ids),
        "exp_solo_f1": solo_f1(ds, exp, ds.doc_ids),
        "cheap_cost_frac_sonnet_solo": CPD[(ds_name, cheap)] / CPD[(ds_name, "sonnet")],
        "gold_fields_per_doc_mean": statistics.mean(ds.gold_per_doc.values()),
        "cheap_pred_fields_per_doc_mean": statistics.mean(
            len(ds.by_doc[cheap].get(d, {})) for d in ds.doc_ids),
        "best_f1_point_fraction_grid": max(pts, key=lambda x: x["f1"]),
        "cheapest_f1_ge_sonnet_fraction_grid": min(
            (p for p in pts if p["f1"] >= son_f1), key=lambda x: x["cost_per_doc"], default=None),
        "points": pts}

# verify any_original against stored review5 held-out rows
r5 = json.load(open("results/review5_analyses_2026-12-14.json"))["heldout_multisplit"]
verify = {}
for key in ("cuad qwen->sonnet", "extractbench flash->sonnet", "extractbench flash->gemini"):
    if key not in r5:
        verify[key] = "not in review5 json"; continue
    mine = {r["seed"]: r for r in trig[key]["any_original"]["rows"]}
    theirs = {r["seed"]: r for r in r5[key]["rows"]}
    verify[key] = {
        "review5_eval_f1_mean": r5[key]["eval_f1_mean"],
        "mine_eval_f1_mean": trig[key]["any_original"]["eval_f1_mean"],
        "review5_cost_frac_sonnet_mean": r5[key]["cost_frac_sonnet_mean"],
        "mine_cost_frac_sonnet_mean": trig[key]["any_original"]["cost_frac_sonnet_mean"],
        "max_abs_row_f1_diff": max(abs(mine[s]["eval_f1"] - theirs[s]["eval_f1"]) for s in theirs),
        "max_abs_row_costfrac_diff": max(
            abs(mine[s]["cost_frac_sonnet_solo"] - theirs[s]["cost_frac_sonnet_solo"]) for s in theirs),
        "chosen_T_match_all_splits": all(mine[s]["chosen_T"] == theirs[s]["chosen_T"] for s in theirs)}
    print("verify", key, verify[key], flush=True)

# ---------------------------------------------------------------- few-shot
docs = leg.load_all()
gold, strat, allans = {}, {}, {}
for d in docs:
    for lab, val in d["gold"]:
        k = (d["doc_id"], lab); gold[k] = val
        allans[k] = d["all_answers"].get(lab, [val])
        strat[k] = stratum(count_occurrences(val, d["text"]),
                           len({norm(v) for v in allans[k]}), len(allans[k]))
allk = list(gold)
clean = [k for k in allk if strat[k] == "repeated-conflicting"
         and k[1] not in ("Parties", "Effective Date")]
subsets = {"all": allk, "clean_multi367": clean}
doc_ids = [d["doc_id"] for d in docs]
gold_keys_by_doc = defaultdict(set)
for doc, lab in allk: gold_keys_by_doc[doc].add(lab)

def load_arm(pattern):
    """Exactly analyze_dec16.load, plus raw-row bookkeeping."""
    rows, raw, files = {}, 0, sorted(glob.glob(pattern))
    for fn in files:
        for line in open(fn):
            if line.strip():
                raw += 1; r = json.loads(line)
                rows.setdefault((r["doc"], r["key"]), r)
    return rows, raw, [os.path.basename(f) for f in files]

def attempted(r):
    return r is not None and bool(str(r.get("pred") or "").strip())

def reason(pred, doc, key):
    """Why a gold field is not attempted (pred = deduped rows)."""
    r = pred.get((doc, key))
    if attempted(r): return "attempted"
    if r is not None:
        return "row_present_null_pred" if r.get("pred") is None else "row_present_empty_pred"
    doc_rows = [rr for (dd, _), rr in pred.items() if dd == doc]
    if not doc_rows: return "missing_doc_no_rows"
    if any(rr.get("unparseable") for rr in doc_rows): return "unparseable_doc"
    return "key_omitted_parseable_doc"

dec16 = json.load(open("results/dec16_analyses.json"))["cuad"]
few = {}
for m in ("qwen", "mini", "flash", "haiku"):
    arms = {}
    for arm, pat in (("zeroshot", f"results/legA_fulllabel_{m}*.jsonl"),
                     ("fewshot", f"results/dec16_fewshot_{m}*.jsonl")):
        pred, raw, files = load_arm(pat)
        docs_with_rows = {d for d, _ in pred}
        unp_docs = sorted({d for (d, _), r in pred.items() if r.get("unparseable")})
        keys_per_doc = [len({k for (dd, k) in pred if dd == d and k}) for d in doc_ids]
        entry = {"files": files, "raw_rows": raw, "deduped_rows": len(pred),
                 "duplicate_raw_rows_discarded": raw - len(pred),
                 "docs_expected": len(doc_ids), "docs_with_any_row": len(docs_with_rows),
                 "missing_docs": sorted(set(doc_ids) - docs_with_rows),
                 "unparseable_sentinel_docs": unp_docs,
                 "keys_returned_per_doc_mean_all102": statistics.mean(keys_per_doc),
                 "keys_returned_per_doc_median_all102": statistics.median(keys_per_doc),
                 "non_gold_key_rows": sum(1 for k in pred if k not in gold and k[1]),
                 "subsets": {}}
        for sname, keys in subsets.items():
            reasons = Counter(reason(pred, d, k) for d, k in keys)
            att = reasons.pop("attempted", 0)
            entry["subsets"][sname] = {
                "n_gold": len(keys), "attempted": att,
                "attempted_rate": att / len(keys),
                "not_attempted": len(keys) - att,
                "not_attempted_reasons": dict(reasons),
                "dec16_analyses_attempted": dec16[f"{arm}_{m}"][sname]["attempted"],
                "matches_dec16_analyses": att == dec16[f"{arm}_{m}"][sname]["attempted"]}
        arms[arm] = (pred, entry)
        print("few", m, arm, {s: (entry["subsets"][s]["attempted"], entry["subsets"][s]["not_attempted_reasons"])
                              for s in subsets}, "missing", entry["missing_docs"],
              "unp", unp_docs, flush=True)
    trans = {}
    for sname, keys in subsets.items():
        c = Counter()
        for d, k in keys:
            za, fa = attempted(arms["zeroshot"][0].get((d, k))), attempted(arms["fewshot"][0].get((d, k)))
            c[("both" if za and fa else "zeroshot_only" if za else
               "fewshot_only" if fa else "neither")] += 1
            if za and not fa:
                c[f"zeroshot_only__fewshot_reason:{reason(arms['fewshot'][0], d, k)}"] += 1
            if fa and not za:
                c[f"fewshot_only__zeroshot_reason:{reason(arms['zeroshot'][0], d, k)}"] += 1
        trans[sname] = dict(c)
    few[m] = {"zeroshot": arms["zeroshot"][1], "fewshot": arms["fewshot"][1],
              "transition_zeroshot_to_fewshot": trans}

out = {"meta": {"date": "2026-12-16", "api_calls": 0,
                "protocol_routing": "20 splits seeds 20261214..20261233; 30 calibration docs "
                "(random.Random(seed).sample); eval = rest (CUAD 72, ExtractBench 222 docs); "
                "T in {80,85,90,95,98}; phi in {0,.05,.10,.15,.20,.25,1/3,.5}; selection = max "
                "calibration micro-F1 (any_original: first max in T order, review5/paper; other "
                "modes: tie -> lowest calibration cost); escalate iff frac cheap fields conf<T "
                "strictly > phi (phi=0 = any-field); doc with no cheap rows always escalates; "
                "escalated doc: sub-T/missing fields take expensive value, rest keep cheap; "
                "cost/doc = cheap_cpd + esc_rate*expensive_cpd, % solo vs Sonnet solo cpd; "
                "exact tier stored correct flags, dedupe-first rows",
                "cost_per_doc": {f"{ds}/{m}": CPD[(ds, m)] for ds, m in sorted(CPD)},
                "fewshot_loading": "sorted glob dec16_fewshot_<m>*.jsonl vs legA_fulllabel_<m>*.jsonl, "
                "dedupe-first (doc,key), as src/analyze_dec16.py; attempted = non-empty pred on gold key; "
                "gold/strata as analyze_dec16 (clean multi = repeated-conflicting excl. Parties/Effective Date)"},
       "fraction_vs_any_trigger": trig, "any_original_vs_review5_verification": verify,
       "fewshot_attempted_decomposition": few}
json.dump(out, open("results/dec16_fraction_trigger_fewshot_attempted.json", "w"), indent=1)

# ---------------------------------------------------------------- md summary
def pct(x): return f"{100*x:.1f}%"
L = ["# Dec 16 offline diagnostics: fraction trigger + few-shot attempted drop",
     "", "Offline only, $0, no API calls. Script: `src/dec16_fraction_trigger_fewshot_attempted.py`; "
     "full numbers: `results/dec16_fraction_trigger_fewshot_attempted.json`.", "",
     "## 1. Field-count-normalised (fraction) escalation trigger", "",
     "Protocol (paper/review5/reviewW): 20 splits, seeds 20261214–20261233, 30 calibration docs, "
     "eval = rest (CUAD 72, ExtractBench 222); T ∈ {80,85,90,95,98} by max calibration micro-F1; "
     "fraction grid adds φ ∈ {0, .05, .10, .15, .20, .25, 1/3, .5}, escalate iff fraction of cheap "
     "fields with conf < T strictly exceeds φ (φ=0 = any-field trigger; no cheap rows ⇒ escalate); "
     "escalated doc: sub-T/missing fields take expensive value; cost/doc = cheap + esc_rate × expensive, "
     "% solo vs Sonnet solo. `any_original` = paper selection (first max wins ties); other modes break "
     "calibration-F1 ties by lowest calibration cost. `fraction φ>0` excludes φ=0 (genuinely normalised).",
     "", "| Pair | Mode | Held-out F1 | Cheap solo F1 | Sonnet solo F1 | Esc. | Cost % Sonnet solo (mean±SD, range) | ×cheap cost | Splits cost≥solo | Splits F1≥Sonnet & cost<solo | Chosen |",
     "|---|---|---|---|---|---|---|---|---|---|---|"]
for key, modes in trig.items():
    for mode in ("any_original", "any_costtie", "fraction", "fraction_phi_positive"):
        a = modes[mode]
        L.append(f"| {key} | {mode} | {a['eval_f1_mean']:.3f} | {a['cheap_solo_eval_mean']:.3f} | "
                 f"{a['sonnet_solo_eval_mean']:.3f} | {pct(a['esc_mean'])} | "
                 f"{pct(a['cost_frac_sonnet_mean'])}±{100*a['cost_frac_sonnet_sd']:.0f} "
                 f"({pct(a['cost_frac_sonnet_min'])}–{pct(a['cost_frac_sonnet_max'])}) | "
                 f"{a['multiple_of_cheap_cost']:.1f}× | {a['n_splits_cost_ge_sonnet']}/20 | "
                 f"{a['n_splits_f1_ge_sonnet_and_cost_lt_sonnet']}/20 | "
                 f"{', '.join(f'{k}×{v}' for k, v in sorted(a['chosen_counts'].items()))} |")
L += ["", "Verification of `any_original` against stored `results/review5_analyses_2026-12-14.json`: " +
      "; ".join(f"{k}: F1 mean {v['mine_eval_f1_mean']:.4f} vs review5 {v['review5_eval_f1_mean']:.4f}, "
                f"cost {pct(v['mine_cost_frac_sonnet_mean'])} vs {pct(v['review5_cost_frac_sonnet_mean'])}, "
                f"max row diffs F1 {v['max_abs_row_f1_diff']:.2g} / cost {v['max_abs_row_costfrac_diff']:.2g}, "
                f"chosen T match all splits: {v['chosen_T_match_all_splits']}"
                for k, v in verify.items() if isinstance(v, dict)) + ".", ""]
for key, modes in trig.items():
    fd = modes["full_data"]; bf, ch = fd["best_f1_point_fraction_grid"], fd["cheapest_f1_ge_sonnet_fraction_grid"]
    L.append(f"Full-data (test-selected) fraction frontier, {key}: cheap solo F1 {fd['cheap_solo_f1']:.3f} "
             f"at {pct(fd['cheap_cost_frac_sonnet_solo'])} of Sonnet solo cost; Sonnet solo {fd['sonnet_solo_f1']:.3f}; "
             f"best fraction-grid point T{bf['T']}/φ{bf['phi']:.2f} F1 {bf['f1']:.3f}, esc {pct(bf['esc_rate'])}, "
             f"{pct(bf['cost_frac_sonnet_solo'])} solo; cheapest point with F1 ≥ Sonnet: " +
             (f"T{ch['T']}/φ{ch['phi']:.2f} F1 {ch['f1']:.3f}, esc {pct(ch['esc_rate'])}, {pct(ch['cost_frac_sonnet_solo'])} solo."
              if ch else "none.") +
             f" Gold fields/doc mean {fd['gold_fields_per_doc_mean']:.1f}, cheap predicted fields/doc mean "
             f"{fd['cheap_pred_fields_per_doc_mean']:.1f}.")
cu, eb = trig["cuad qwen->sonnet"], trig["extractbench flash->sonnet"]
L += ["", f"**Conclusion unchanged.** CUAD: fraction trigger cuts held-out cost "
      f"{pct(cu['any_original']['cost_frac_sonnet_mean'])} -> {pct(cu['fraction']['cost_frac_sonnet_mean'])} of Sonnet solo "
      f"(esc {pct(cu['any_original']['esc_mean'])} -> {pct(cu['fraction']['esc_mean'])}) at F1 "
      f"{cu['any_original']['eval_f1_mean']:.3f} -> {cu['fraction']['eval_f1_mean']:.3f} (cheap solo "
      f"{cu['fraction']['cheap_solo_eval_mean']:.3f}, Sonnet solo {cu['fraction']['sonnet_solo_eval_mean']:.3f}); "
      f"still {cu['fraction']['multiple_of_cheap_cost']:.1f}x Qwen-alone cost for +{cu['fraction']['f1_minus_cheap_mean']:.3f} F1 "
      "over Qwen and below Sonnet on average — insurance, not a saving over the best cheap model. "
      "ExtractBench Flash->Sonnet: calibration never selects phi>0 (fraction mode identical to any-field, "
      f"F1 {eb['fraction']['eval_f1_mean']:.3f} at {pct(eb['fraction']['cost_frac_sonnet_mean'])} solo, overshoot "
      f"{eb['fraction']['n_splits_cost_ge_sonnet']}/20); forcing phi>0 is worse (F1 {eb['fraction_phi_positive']['eval_f1_mean']:.3f} "
      f"at {pct(eb['fraction_phi_positive']['cost_frac_sonnet_mean'])} solo, overshoot "
      f"{eb['fraction_phi_positive']['n_splits_cost_ge_sonnet']}/20). Flash->Gemini-Pro likewise stays at "
      f"{pct(trig['extractbench flash->gemini']['fraction']['cost_frac_sonnet_mean'])} of Sonnet solo. "
      "Field-count normalisation does not rescue cascade savings on either dataset.", "",
      "## 2. Few-shot attempted-rate decomposition (cheap-4, CUAD 41 labels, 102 docs)", "",
      "Attempted = gold key returned with non-empty, non-null pred (loading exactly as `src/analyze_dec16.py`: "
      "sorted glob, dedupe-first; attempted counts match `results/dec16_analyses.json` everywhere except "
      "Mini zero-shot overall: 1102 here vs 1106 there, because analyze_dec16 counted 4 null preds as "
      "attempted (str(None) is non-empty); none of the 4 is in clean multi and Mini few-shot has no nulls, "
      "so the overall Mini drop is -32 on a null-as-not-attempted definition, -36 on the dec16_analyses definition). "
      "Non-attempted reasons: `unparseable_doc` = sentinel row (parse_json returned no fields on the "
      "initial call and the one retry); `missing_doc_no_rows` = no stored row for the doc at all "
      "(zero-shot runner wrote no sentinel); `row_present_empty/null_pred` = key returned with "
      "empty/null value; `key_omitted_parseable_doc` = doc parsed but key not returned "
      "(prompt: omit a field if it does not appear — abstention-by-omission / fewer keys).", ""]
for sname in ("clean_multi367", "all"):
    L += [f"### {sname} (n={367 if sname=='clean_multi367' else 1244})", "",
          "| Model | Zero-shot attempted | Few-shot attempted | Δ | Few-shot non-attempted: unparseable / missing / empty / null / omitted | Zero-shot non-attempted: unparseable / missing / empty / null / omitted |",
          "|---|---|---|---|---|---|"]
    for m in ("qwen", "mini", "flash", "haiku"):
        z, f = few[m]["zeroshot"]["subsets"][sname], few[m]["fewshot"]["subsets"][sname]
        def rs(s):
            r = s["not_attempted_reasons"]
            return (f"{r.get('unparseable_doc',0)} / {r.get('missing_doc_no_rows',0)} / "
                    f"{r.get('row_present_empty_pred',0)} / {r.get('row_present_null_pred',0)} / "
                    f"{r.get('key_omitted_parseable_doc',0)}")
        L.append(f"| {m} | {z['attempted']} ({pct(z['attempted_rate'])}) | {f['attempted']} "
                 f"({pct(f['attempted_rate'])}) | {f['attempted']-z['attempted']:+d} | {rs(f)} | {rs(z)} |")
    L.append("")
L += ["### Transitions (gold fields attempted in one arm only) + doc-level", "",
      "| Model | Subset | Both | Zero-only | Few-only | Neither | Zero-only by few-shot reason | Docs: zero missing/unparseable → few missing/unparseable | Keys/doc mean zero → few |",
      "|---|---|---|---|---|---|---|---|---|"]
for m in ("qwen", "mini", "flash", "haiku"):
    for sname in ("clean_multi367", "all"):
        t = few[m]["transition_zeroshot_to_fewshot"][sname]
        zo = {k.split(":", 1)[1]: v for k, v in t.items() if k.startswith("zeroshot_only__")}
        z, f = few[m]["zeroshot"], few[m]["fewshot"]
        L.append(f"| {m} | {sname} | {t.get('both',0)} | {t.get('zeroshot_only',0)} | {t.get('fewshot_only',0)} | "
                 f"{t.get('neither',0)} | {zo} | {len(z['missing_docs'])}/{len(z['unparseable_sentinel_docs'])} → "
                 f"{len(f['missing_docs'])}/{len(f['unparseable_sentinel_docs'])} | "
                 f"{z['keys_returned_per_doc_mean_all102']:.2f} → {f['keys_returned_per_doc_mean_all102']:.2f} |")
L += ["", "**Reading.** Haiku clean-multi net -41 attempted: non-attempted in unparseable/missing docs "
      "6 -> 20 (+14, parse failure: 3 zero-shot missing docs -> 8 few-shot unparseable-sentinel docs) and "
      "key-omitted in parseable docs 110 -> 137 (+27, abstention/fewer keys); gross transitions 55 zero-only "
      "(42 omitted, 13 unparseable) vs 14 few-only. Overall Haiku net -115: unparseable/missing 45 -> 95 (+50) "
      "and omitted 264 -> 329 (+65) — roughly half parse failure, half omission overall; one-third/two-thirds "
      "on clean multi. Mini has zero parse failures in either arm (102/102 docs both): its drop "
      "(clean multi -13, overall -32) is entirely key omission (46 -> 59 clean multi; 138 -> 174 overall, "
      "plus 4 zero-shot nulls -> 0). Qwen and Flash likewise: no unparseable/missing docs in either arm, "
      "drops are omission (Qwen clean -11/overall -29; Flash -5/-19); empty preds negligible "
      "(Qwen few-shot 4 overall, 1 clean multi).", "",
      "Caveats: no raw model text is stored (only parsed rows), so an unparseable sentinel proves "
      "`parse_json` found no usable `fields` list twice (initial + one retry) but cannot distinguish "
      "truncated/invalid JSON from an empty/absent fields list; an omitted key in a parseable doc "
      "cannot be split further into deliberate abstention vs the model simply dropping the key. "
      "Zero-shot Haiku missing docs (cuad-test-39/68/83) have no sentinel (that runner wrote none), but "
      "logs/legA_haiku.log shows rows=0 for exactly those three after a resume pass and "
      "logs/legAB_spend_ledger.md states 3/102 Haiku docs unparseable after retry, so they are parse "
      "failures, not cap stops. Prompt lists only labels with gold in that doc, so omission is abstention "
      "given an oracle label set, not label discovery failure."]
open("results/dec16_fraction_trigger_fewshot_attempted.md", "w").write("\n".join(L) + "\n")
print("wrote results/dec16_fraction_trigger_fewshot_attempted.json/.md")
