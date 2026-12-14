#!/usr/bin/env python3
"""Review-5 offline analyses (2026-12-14). $0, no API calls.
1. Clean CUAD conflicting subset: excl Parties + Effective Date (n=41):
   exact + overlap-any F1 per model, doc-bootstrap 95% CI (10k).
2. Label prompt/gold consistency for Minimum Commitment / Termination
   For Convenience (gold token/char lengths, conflicting + all).
3. Held-out cascade threshold over 20 random 30-doc calibration splits
   (seeds 20261214..20261233), same protocol as review4.
4. Selection chance baseline from review4 JSON (recompute mean k, 1/k).
5. Single-stratum located-only exact F1 (Kleister, ExtractBench, CUAD).
"""
import importlib.util, json, os, random, re, statistics, sys
from collections import Counter, defaultdict

os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src")); os.chdir(BASE)
spec = importlib.util.spec_from_file_location("off", os.path.join(BASE, "src", "offline_analyses_schema_2026-12-13.py"))
off = importlib.util.module_from_spec(spec); spec.loader.exec_module(off)
from step1_multipage_smoke import norm, CUAD_SHORT_LABELS

data = {n: off.DS(n) for n in off.DATASETS}
data["kleister"].add_alias_sonnet()
out = {"meta": {"date": "2026-12-14", "api_calls": 0}}

raw = json.load(open("data/test.json")); all_ans = {}
for i, entry in enumerate(raw["data"][:102]):
    for para in entry["paragraphs"]:
        for qa in para["qas"]:
            mm = re.search(r'related to "([^\"]+)"', qa["question"])
            if not mm or mm.group(1) not in CUAD_SHORT_LABELS: continue
            vals = [a["text"] for a in qa.get("answers") or [] if a.get("text")]
            if vals: all_ans.setdefault((f"cuad-test-{i}", mm.group(1)), []).extend(vals)

def toks(s): return set(re.findall(r"[a-z0-9]+", str(s).lower()))
def jac(a, b):
    A, B = toks(a), toks(b)
    return len(A & B) / len(A | B) if A and B else 0.0

cuad = data["cuad"]
conf = [k for k, s in cuad.gold_stratum.items() if s == "repeated-conflicting"]
nonp = [k for k in conf if k[1] != "Parties"]
clean = sorted(k for k in nonp if k[1] != "Effective Date")
eff = [k for k in nonp if k[1] == "Effective Date"]
print(f"conf={len(conf)} nonp={len(nonp)} eff={len(eff)} clean={len(clean)} labels={Counter(k[1] for k in clean)}")
assert len(clean) == 41

# ---- 1. clean subset exact/overlap + bootstrap CI (resample docs among clean docs)
clean_docs = sorted({k[0] for k in clean})
by_doc = defaultdict(list)
for k in clean: by_doc[k[0]].append(k)
rng = random.Random(20261214)
def f1_of(tp, att, gold): return off.f1(tp, att, gold)[2]
clean_out = {"n_fields": 41, "labels": dict(Counter(k[1] for k in clean)),
             "n_docs": len(clean_docs), "models": {}}
for m in off.MODELS:
    per_doc = {}
    for d in clean_docs:
        tp_e = tp_o = att = 0
        for k in by_doc[d]:
            r = cuad.pred[m].get(k)
            if r is None: continue
            att += 1
            if norm(r.get("pred", "")) == norm(cuad.gold_val[k]): tp_e += 1
            if any(jac(r.get("pred", ""), c) >= 0.5 for c in all_ans.get(k, [])): tp_o += 1
        per_doc[d] = (tp_e, tp_o, att, len(by_doc[d]))
    te = sum(v[0] for v in per_doc.values()); to = sum(v[1] for v in per_doc.values())
    att = sum(v[2] for v in per_doc.values())
    boot_e, boot_o = [], []
    docs = clean_docs
    for _ in range(10000):
        samp = [docs[rng.randrange(len(docs))] for _ in docs]
        be = sum(per_doc[d][0] for d in samp); bo = sum(per_doc[d][1] for d in samp)
        ba = sum(per_doc[d][2] for d in samp); bg = sum(per_doc[d][3] for d in samp)
        boot_e.append(f1_of(be, ba, bg)); boot_o.append(f1_of(bo, ba, bg))
    ci = lambda xs: [sorted(xs)[250], sorted(xs)[9750]]
    clean_out["models"][m] = {"attempted": att, "exact_tp": te, "exact_f1": f1_of(te, att, 41),
                              "exact_ci95": ci(boot_e), "overlap_tp": to,
                              "overlap_f1": f1_of(to, att, 41), "overlap_ci95": ci(boot_o)}
    v = clean_out["models"][m]
    print(f"  {m:7s} att={att} exact {te}/41 F1={v['exact_f1']:.3f} CI[{v['exact_ci95'][0]:.3f},{v['exact_ci95'][1]:.3f}] "
          f"overlap {to}/41 F1={v['overlap_f1']:.3f} CI[{v['overlap_ci95'][0]:.3f},{v['overlap_ci95'][1]:.3f}]")
# also short/clause split within clean + effective exact/overlap for context
for name, subset in (("effective_date", eff), ("clean_short_le8tok", [k for k in clean if len(str(cuad.gold_val[k]).split()) <= 8]),
                     ("clean_clause_gt8tok", [k for k in clean if len(str(cuad.gold_val[k]).split()) > 8])):
    row = {}
    for m in off.MODELS:
        te = to = att = 0
        for k in subset:
            r = cuad.pred[m].get(k)
            if r is None: continue
            att += 1
            te += norm(r.get("pred", "")) == norm(cuad.gold_val[k])
            to += any(jac(r.get("pred", ""), c) >= 0.5 for c in all_ans.get(k, []))
        row[m] = {"att": att, "exact_f1": f1_of(te, att, len(subset)), "overlap_f1": f1_of(to, att, len(subset))}
    clean_out[name] = {"n": len(subset), "labels": dict(Counter(k[1] for k in subset)), "models": row}
    print(f"  {name} n={len(subset)} {Counter(k[1] for k in subset)} exact range "
          f"{min(v['exact_f1'] for v in row.values()):.3f}-{max(v['exact_f1'] for v in row.values()):.3f} overlap "
          f"{min(v['overlap_f1'] for v in row.values()):.3f}-{max(v['overlap_f1'] for v in row.values()):.3f}")
out["clean_subset"] = clean_out

# ---- 2. label consistency
lab_out = {}
for lab in ("Minimum Commitment", "Termination For Convenience", "Effective Date", "Governing Law", "Expiration Date"):
    allk = [k for k in cuad.gold_val if k[1] == lab]
    confk = [k for k in conf if k[1] == lab]
    for tag, ks in (("all", allk), ("conflicting", confk)):
        chars = [len(str(cuad.gold_val[k])) for k in ks]
        tk = [len(str(cuad.gold_val[k]).split()) for k in ks]
        lab_out[f"{lab}/{tag}"] = {"n": len(ks), "char_median": statistics.median(chars) if chars else None,
                                   "char_min": min(chars) if chars else None,
                                   "tok_median": statistics.median(tk) if tk else None,
                                   "n_le30chars": sum(c <= 30 for c in chars),
                                   "n_le8tok": sum(t <= 8 for t in tk)}
        print(f"  {lab}/{tag}: n={len(ks)} char med={lab_out[f'{lab}/{tag}']['char_median']} min={min(chars) if chars else '-'} "
              f"<=30ch={sum(c<=30 for c in chars)} tok med={lab_out[f'{lab}/{tag}']['tok_median']} <=8tok={sum(t<=8 for t in tk)}")
out["label_consistency"] = lab_out

# ---- 3. multi-split held-out
oj = json.load(open("results/offline_analyses_schema_2026-12-13.json"))
CPD = {(ds, m): oj["cost_latency"][f"{ds}/{m}"]["cost_per_doc"] for ds in off.DATASETS for m in off.MODELS}
def cascade_pred(ds, cheap, exp, T, docs):
    final = {}; n_esc = 0
    for d in docs:
        crows = ds.by_doc[cheap].get(d, {}); erows = ds.by_doc[exp].get(d, {})
        mc = min((off.conf_of(r) for r in crows.values()), default=None)
        esc = mc is None or mc < T; n_esc += esc
        if esc:
            chosen = dict(crows)
            for k, er in erows.items():
                cr = crows.get(k)
                if cr is None or off.conf_of(cr) < T: chosen[k] = er
        else: chosen = crows
        for k, r in chosen.items(): final[(d, k)] = r
    return final, n_esc
def score_subset(ds, pred, docs):
    tp = sum(1 for r in pred.values() if r["correct"])
    return off.f1(tp, len(pred), sum(ds.gold_per_doc[d] for d in docs))[2]
def solo(ds, model, docs):
    s = set(docs)
    return score_subset(ds, {k: r for k, r in ds.pred[model].items() if k[0] in s}, docs)

ms = {}
for ds_name, cheap, exp in (("cuad", "qwen", "sonnet"), ("extractbench", "flash", "sonnet"),
                            ("extractbench", "flash", "gemini")):
    ds = data[ds_name]; rows = []
    for seed in range(20261214, 20261234):
        calib = random.Random(seed).sample(ds.doc_ids, 30)
        ev = [d for d in ds.doc_ids if d not in set(calib)]
        best = None
        for T in (80, 85, 90, 95, 98):
            pred, _ = cascade_pred(ds, cheap, exp, T, calib)
            f = score_subset(ds, pred, calib)
            if best is None or f > best[1]: best = (T, f)
        T = best[0]
        pred, n_esc = cascade_pred(ds, cheap, exp, T, ev)
        ef = score_subset(ds, pred, ev)
        esc_rate = n_esc / len(ev)
        cost = CPD[(ds_name, cheap)] + esc_rate * CPD[(ds_name, exp)]
        rows.append({"seed": seed, "chosen_T": T, "eval_f1": ef, "esc_rate": esc_rate,
                     "cost_per_doc": cost, "cost_frac_sonnet_solo": cost / CPD[(ds_name, "sonnet")],
                     "sonnet_solo_eval_f1": solo(ds, "sonnet", ev),
                     "exp_solo_eval_f1": solo(ds, exp, ev), "cheap_solo_eval_f1": solo(ds, cheap, ev)})
    agg = {"chosen_T_counts": dict(Counter(r["chosen_T"] for r in rows)),
           "eval_f1_mean": statistics.mean(r["eval_f1"] for r in rows),
           "eval_f1_min": min(r["eval_f1"] for r in rows), "eval_f1_max": max(r["eval_f1"] for r in rows),
           "sonnet_solo_mean": statistics.mean(r["sonnet_solo_eval_f1"] for r in rows),
           "cost_frac_sonnet_mean": statistics.mean(r["cost_frac_sonnet_solo"] for r in rows),
           "cost_frac_sonnet_min": min(r["cost_frac_sonnet_solo"] for r in rows),
           "cost_frac_sonnet_max": max(r["cost_frac_sonnet_solo"] for r in rows),
           "esc_mean": statistics.mean(r["esc_rate"] for r in rows),
           "n_splits_f1_ge_sonnet_and_cost_lt_sonnet": sum(
               r["eval_f1"] >= r["sonnet_solo_eval_f1"] and r["cost_frac_sonnet_solo"] < 1 for r in rows),
           "n_splits_cost_ge_sonnet": sum(r["cost_frac_sonnet_solo"] >= 1 for r in rows),
           "rows": rows}
    ms[f"{ds_name} {cheap}->{exp}"] = agg
    print(f"  {ds_name} {cheap}->{exp}: T counts={agg['chosen_T_counts']} evalF1 mean={agg['eval_f1_mean']:.3f} "
          f"[{agg['eval_f1_min']:.3f},{agg['eval_f1_max']:.3f}] sonnet solo mean={agg['sonnet_solo_mean']:.3f} "
          f"cost frac mean={agg['cost_frac_sonnet_mean']:.2f} [{agg['cost_frac_sonnet_min']:.2f},{agg['cost_frac_sonnet_max']:.2f}] "
          f"esc mean={agg['esc_mean']:.2f} win={agg['n_splits_f1_ge_sonnet_and_cost_lt_sonnet']}/20 cost>=sonnet {agg['n_splits_cost_ge_sonnet']}/20")
out["heldout_multisplit"] = ms

# ---- 4. selection baseline (from review4 json)
r4 = json.load(open("results/review4_analyses_2026-12-14.json"))["clause_selection"]
out["selection_baseline"] = {
    "n_clause_fields": r4["n_fields"], "mean_candidates": r4["distinct_candidates_per_field"]["mean"],
    "mean_1_over_k": r4["distinct_candidates_per_field"]["mean_1_over_k_random_choice_reference"],
    "pooled_gold_share": r4["diagnostics"]["pooled_gold_share_of_exclusive_hits"],
    "pooled_attempted_mean_1_over_k": r4["diagnostics"]["pooled_attempted_mean_1_over_k"],
    "per_model": {m: {"gold_only": v["jaccard_ge_0.5"]["gold_only"],
                      "competing_only": v["jaccard_ge_0.5"]["competing_only"],
                      "both": v["jaccard_ge_0.5"]["both"], "neither": v["jaccard_ge_0.5"]["neither"],
                      "attempted": v["attempted"], "gold_share": v["gold_share_of_exclusive_hits"]}
                  for m, v in r4["models"].items()}}
print("  selection:", out["selection_baseline"]["mean_candidates"], out["selection_baseline"]["mean_1_over_k"],
      out["selection_baseline"]["pooled_gold_share"])

# ---- 5. single located-only F1
loc_out = {}
for ds_name in off.DATASETS:
    ds = data[ds_name]
    located = {}
    for d in ds.docs:
        nt = norm(d["text"])
        for k, v in d["gold"]:
            nv = norm(v)
            located[(d["doc_id"], k)] = bool(nv) and len(nv) >= 2 and nt.count(nv) > 0
    single = [k for k, s in ds.gold_stratum.items() if s == "single"]
    single_loc = [k for k in single if located.get(k)]
    models = list(off.MODELS) + (["sonnet_alias"] if ds_name == "kleister" else [])
    row = {}
    for m in models:
        def f1_on(subset):
            tp = att = 0
            for k in subset:
                r = ds.pred[m].get(k)
                if r is None: continue
                att += 1; tp += bool(r["correct"])
            return {"tp": tp, "att": att, "gold": len(subset), "f1": f1_of(tp, att, len(subset))}
        row[m] = {"single_all": f1_on(single), "single_located": f1_on(single_loc)}
    loc_out[ds_name] = {"n_single": len(single), "n_single_located": len(single_loc), "models": row}
    print(f"  {ds_name} single {len(single)} located {len(single_loc)}: " + "; ".join(
        f"{m} {row[m]['single_all']['f1']:.3f}->{row[m]['single_located']['f1']:.3f}" for m in models))
out["single_located_only"] = loc_out

json.dump(out, open("results/review5_analyses_2026-12-14.json", "w"), indent=1)
print("wrote results/review5_analyses_2026-12-14.json")
