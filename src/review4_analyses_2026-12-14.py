#!/usr/bin/env python3
"""Review-4 offline analyses (2026-12-14). $0, no API calls.

Reuses src/offline_analyses_schema_2026-12-13.py (DS loader, dedup-first
predictions, strata, CPD) and the conventions of review_fixes*.py /
review3_fixes_2026-12-14.py. Writes results/review4_analyses_2026-12-14.json.

Conventions
-----------
1. Clause selection: CUAD repeated-conflicting fields excl. Parties whose
   gold (first annotated span) has >8 whitespace tokens (n=44 expected).
   Candidates = distinct normalised annotated values for (doc,label) from
   data/test.json; "gold occurrence" = candidate with norm == norm(gold),
   "competing" = every other distinct candidate. Primary hit = token-set
   Jaccard >= 0.5, tokens = [a-z0-9]+ lowercased (same as review_fixes2 /
   review3 overlap). Categories per attempted prediction are mutually
   exclusive: gold_only / competing_only / both / neither. Sensitivity:
   overlap coefficient |A&B|/min(|A|,|B|) >= 0.5, and Jaccard >= 0.3.
   Also argmax-closeness (max Jaccard to gold vs to any competing).
2. Held-out cascade threshold: calibration = 30 docs drawn with
   random.Random(20261214).sample(doc_ids, 30), fresh RNG per dataset,
   doc_ids in loader order; eval = remaining docs in loader order.
   Primary cascade = field-level (paper/review_fixes convention): a doc
   escalates iff cheap model has no rows for it or min cheap confidence
   < T; on escalated docs, fields with cheap conf < T (or missing cheap)
   take the expensive model's prediction, other fields keep cheap.
   Cost/doc = cheap CPD + doc_escalation_rate * expensive CPD, CPD read
   from results/offline_analyses_schema_2026-12-13.json cost_latency.
   T in {80,85,90,95,98} chosen by max calibration micro-F1; ties broken
   by smallest T (cheapest). Doc-level cascade reported as sensitivity.
   Micro-F1 on a subset: precision tp/attempted, recall tp/gold-in-subset.
3. Unlocated gold: strata-consistent occurrence count, i.e. exactly the
   DS construction: occ = norm(text).count(norm(gold)) if norm(gold)
   non-empty and len>=2 else 0; unlocated iff occ == 0. Denominator =
   gold fields per (doc,key) stratum (DS.gold_stratum). A literal variant
   (non-empty norm, substring count == 0, no len>=2 rule) is also reported.
   Note construction implications: ExtractBench has no field_stats, so
   distinct=1/n_annot=1 always -> no conflicting stratum, and identical
   requires occ>=2, so unlocated-identical is structurally 0 there and in
   Kleister; CUAD identical can arise from n_annot>=2 with occ 0/1, and
   conflicting (distinct>=2) is independent of occ in CUAD/Kleister.
4. Carryover checks use: raw-row exact F1 (headline) + deduped exact F1;
   CPD ratios from the offline JSON; Kleister strata F1 deduped (sonnet
   as-is and sonnet_alias); CUAD overlap overall exactly as review_fixes2
   (raw rows, greedy candidate removal) plus a deduped variant;
   any-annotated excl-Parties conflicting as review_fixes (deduped);
   human routing T80 field-level rate = routed/attempted deduped
   predictions with conf<80 (doc-level rate also given); auto-approve
   error = fraction incorrect among deduped predictions with conf>=95
   (all attempted fields; gold-key-only sensitivity for CUAD).
"""
import importlib.util, json, os, random, re, sys
from collections import Counter, defaultdict

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src")); os.chdir(BASE)

spec = importlib.util.spec_from_file_location(
    "off", os.path.join(BASE, "src", "offline_analyses_schema_2026-12-13.py"))
off = importlib.util.module_from_spec(spec); spec.loader.exec_module(off)
from step1_multipage_smoke import norm, CUAD_SHORT_LABELS

SEED = 20261214
oj = json.load(open("results/offline_analyses_schema_2026-12-13.json"))
CPD = {(ds, m): oj["cost_latency"][f"{ds}/{m}"]["cost_per_doc"]
       for ds in off.DATASETS for m in off.MODELS}
for k, v in CPD.items():
    assert abs(v - off.CPD[k]) < 1e-12, (k, v, off.CPD[k])

data = {n: off.DS(n) for n in off.DATASETS}
data["kleister"].add_alias_sonnet()
out = {"meta": {"date": "2026-12-14", "seed": SEED, "api_calls": 0,
                "cpd_source": "results/offline_analyses_schema_2026-12-13.json cost_latency",
                "cpd": {f"{d}/{m}": CPD[(d, m)] for d in off.DATASETS for m in off.MODELS}}}

# CUAD all annotated answers per (doc,label), as in review_fixes*.py
raw = json.load(open("data/test.json")); all_ans = {}
for i, entry in enumerate(raw["data"][:102]):
    for para in entry["paragraphs"]:
        for qa in para["qas"]:
            mm = re.search(r'related to "([^\"]+)"', qa["question"])
            if not mm or mm.group(1) not in CUAD_SHORT_LABELS:
                continue
            vals = [a["text"] for a in qa.get("answers") or [] if a.get("text")]
            if vals:
                all_ans.setdefault((f"cuad-test-{i}", mm.group(1)), []).extend(vals)

def toks(s):
    return set(re.findall(r"[a-z0-9]+", str(s).lower()))

def jac(a, b):
    A, B = toks(a), toks(b)
    return len(A & B) / len(A | B) if A and B else 0.0

def overlap_coef(a, b):
    A, B = toks(a), toks(b)
    return len(A & B) / min(len(A), len(B)) if A and B else 0.0

# ---------------------------------------------------------------- 1. clause
cuad = data["cuad"]
conf = [k for k, s in cuad.gold_stratum.items() if s == "repeated-conflicting"]
nonp = [k for k in conf if k[1] != "Parties"]
clause = sorted(k for k in nonp if len(str(cuad.gold_val[k]).split()) > 8)
assert len(nonp) == 55 and len(clause) == 44, (len(nonp), len(clause))

def candidates(k):
    """(gold_raw, [competing distinct raw values]) deduped by norm."""
    gold = cuad.gold_val[k]; seen = {}; comp = []
    for v in all_ans.get(k, []):
        nv = norm(v)
        if nv in seen:
            continue
        seen[nv] = v
        if nv != norm(gold):
            comp.append(v)
    assert norm(gold) in seen, k
    return gold, comp

cand = {k: candidates(k) for k in clause}
assert all(len(c[1]) >= 1 for c in cand.values())
ndist = [1 + len(cand[k][1]) for k in clause]
clause_out = {
    "n_fields": len(clause),
    "labels": dict(Counter(k[1] for k in clause)),
    "distinct_candidates_per_field": {
        "distribution": dict(sorted(Counter(ndist).items())),
        "mean": sum(ndist) / len(ndist),
        "mean_1_over_k_random_choice_reference": sum(1 / x for x in ndist) / len(ndist)},
    "fields": [{"doc": k[0], "label": k[1],
                "gold_tokens": len(str(cand[k][0]).split()),
                "n_distinct_candidates": 1 + len(cand[k][1])} for k in clause],
    "models": {},
}
print(f"== 1. Clause selection: {len(clause)} fields, labels={clause_out['labels']}")
print(f"   distinct candidates/field dist={clause_out['distinct_candidates_per_field']['distribution']} "
      f"mean={clause_out['distinct_candidates_per_field']['mean']:.2f} "
      f"mean(1/k)={clause_out['distinct_candidates_per_field']['mean_1_over_k_random_choice_reference']:.3f}")

def categorise(hit_gold, hit_comp):
    if hit_gold and hit_comp: return "both"
    if hit_gold: return "gold_only"
    if hit_comp: return "competing_only"
    return "neither"

for m in off.MODELS:
    cats = {name: Counter() for name in ("jaccard_ge_0.5", "jaccard_ge_0.3", "overlap_coef_ge_0.5")}
    att = missing = empty = exact_gold = exact_comp = 0
    closer = Counter(); maxj_gold = []; maxj_comp = []
    for k in clause:
        r = cuad.pred[m].get(k)
        if r is None:
            missing += 1; continue
        att += 1
        pred = r.get("pred", "")
        if not str(pred).strip():
            empty += 1
        gold, comp = cand[k]
        if norm(pred) == norm(gold): exact_gold += 1
        if any(norm(pred) == norm(c) for c in comp): exact_comp += 1
        jg = jac(pred, gold); jc = max((jac(pred, c) for c in comp), default=0.0)
        og = overlap_coef(pred, gold); oc = max((overlap_coef(pred, c) for c in comp), default=0.0)
        maxj_gold.append(jg); maxj_comp.append(jc)
        cats["jaccard_ge_0.5"][categorise(jg >= 0.5, jc >= 0.5)] += 1
        cats["jaccard_ge_0.3"][categorise(jg >= 0.3, jc >= 0.3)] += 1
        cats["overlap_coef_ge_0.5"][categorise(og >= 0.5, oc >= 0.5)] += 1
        if jg == 0 and jc == 0: closer["both_zero"] += 1
        elif abs(jg - jc) < 1e-12: closer["tie"] += 1
        elif jg > jc: closer["gold_closer"] += 1
        else: closer["competing_closer"] += 1
    def pack(c):
        d = {x: c[x] for x in ("gold_only", "competing_only", "both", "neither")}
        d.update({"hit_gold_marginal": d["gold_only"] + d["both"],
                  "hit_competing_marginal": d["competing_only"] + d["both"],
                  "hit_either": att - d["neither"]})
        return d
    med = lambda xs: sorted(xs)[len(xs) // 2] if xs else None
    clause_out["models"][m] = {
        "attempted": att, "missing": missing, "empty_pred": empty,
        "exact_gold": exact_gold, "exact_competing": exact_comp,
        **{name: pack(c) for name, c in cats.items()},
        "argmax_jaccard": {x: closer[x] for x in
                           ("gold_closer", "competing_closer", "tie", "both_zero")},
        "max_jaccard_to_gold_mean": sum(maxj_gold) / att if att else None,
        "max_jaccard_to_gold_median": med(maxj_gold),
        "max_jaccard_to_competing_mean": sum(maxj_comp) / att if att else None,
        "max_jaccard_to_competing_median": med(maxj_comp),
    }
    p = clause_out["models"][m]["jaccard_ge_0.5"]
    print(f"   {m:7s} att={att} gold_only={p['gold_only']} comp_only={p['competing_only']} "
          f"both={p['both']} neither={p['neither']} | hit_gold={p['hit_gold_marginal']} "
          f"hit_comp={p['hit_competing_marginal']} either={p['hit_either']} | "
          f"exact_gold={exact_gold} exact_comp={exact_comp} | closer g/c/tie/0="
          f"{closer['gold_closer']}/{closer['competing_closer']}/{closer['tie']}/{closer['both_zero']} | "
          f"meanMaxJ gold={clause_out['models'][m]['max_jaccard_to_gold_mean']:.3f} "
          f"comp={clause_out['models'][m]['max_jaccard_to_competing_mean']:.3f}")
pooled = Counter()
for m in off.MODELS:
    for x in ("gold_only", "competing_only", "both", "neither"):
        pooled[x] += clause_out["models"][m]["jaccard_ge_0.5"][x]
pooled_att = sum(clause_out["models"][m]["attempted"] for m in off.MODELS)
clause_out["pooled_jaccard_ge_0.5"] = {**dict(pooled), "attempted": pooled_att}
print(f"   POOLED att={pooled_att} {dict(pooled)}")
# diagnostics: uniform-choice reference over attempted fields, candidate lengths
att_1overk = []
for m in off.MODELS:
    ks = [k for k in clause if k in cuad.pred[m]]
    att_1overk += [1 / (1 + len(cand[k][1])) for k in ks]
    clause_out["models"][m]["attempted_mean_1_over_k"] = (
        sum(1 / (1 + len(cand[k][1])) for k in ks) / len(ks))
    go = clause_out["models"][m]["jaccard_ge_0.5"]["gold_only"]
    co = clause_out["models"][m]["jaccard_ge_0.5"]["competing_only"]
    clause_out["models"][m]["gold_share_of_exclusive_hits"] = go / (go + co) if go + co else None
gold_lens = [len(str(cand[k][0]).split()) for k in clause]
comp_lens = [len(str(c).split()) for k in clause for c in cand[k][1]]
inter = [max(jac(cand[k][0], c) for c in cand[k][1]) for k in clause]
med_ = lambda xs: sorted(xs)[len(xs) // 2]
clause_out["diagnostics"] = {
    "pooled_attempted_mean_1_over_k": sum(att_1overk) / len(att_1overk),
    "pooled_gold_share_of_exclusive_hits":
        pooled["gold_only"] / (pooled["gold_only"] + pooled["competing_only"]),
    "gold_candidate_tokens_mean": sum(gold_lens) / len(gold_lens),
    "gold_candidate_tokens_median": med_(gold_lens),
    "competing_candidate_tokens_mean": sum(comp_lens) / len(comp_lens),
    "competing_candidate_tokens_median": med_(comp_lens),
    "n_competing_candidates_total": len(comp_lens),
    "max_jaccard_gold_vs_competing_mean": sum(inter) / len(inter),
    "max_jaccard_gold_vs_competing_median": med_(inter),
}
print(f"   diagnostics: pooled gold share of exclusive hits="
      f"{clause_out['diagnostics']['pooled_gold_share_of_exclusive_hits']:.3f} vs attempted mean(1/k)="
      f"{clause_out['diagnostics']['pooled_attempted_mean_1_over_k']:.3f}; "
      f"gold cand tokens mean/med={clause_out['diagnostics']['gold_candidate_tokens_mean']:.1f}/"
      f"{clause_out['diagnostics']['gold_candidate_tokens_median']} competing="
      f"{clause_out['diagnostics']['competing_candidate_tokens_mean']:.1f}/"
      f"{clause_out['diagnostics']['competing_candidate_tokens_median']} "
      f"(n={len(comp_lens)}); maxJac(gold,comp) mean/med="
      f"{clause_out['diagnostics']['max_jaccard_gold_vs_competing_mean']:.3f}/"
      f"{clause_out['diagnostics']['max_jaccard_gold_vs_competing_median']:.3f}")
out["clause_selection"] = clause_out

# ------------------------------------------------------- 2. held-out cascade
def cascade_pred(ds, cheap, exp, T, docs, level="field"):
    final = {}; n_esc = 0
    for d in docs:
        crows = ds.by_doc[cheap].get(d, {}); erows = ds.by_doc[exp].get(d, {})
        mc = min((off.conf_of(r) for r in crows.values()), default=None)
        escalate = mc is None or mc < T
        n_esc += 1 if escalate else 0
        if level == "field" and escalate:
            chosen = dict(crows)
            for k, er in erows.items():
                cr = crows.get(k)
                if cr is None or off.conf_of(cr) < T:
                    chosen[k] = er
        elif escalate:
            chosen = erows
        else:
            chosen = crows
        for k, r in chosen.items():
            final[(d, k)] = r
    return final, n_esc

def score_subset(ds, pred, docs):
    tp = sum(1 for r in pred.values() if r["correct"]); att = len(pred)
    gold = sum(ds.gold_per_doc[d] for d in docs)
    p, rc, f = off.f1(tp, att, gold)
    return {"f1": f, "p": p, "r": rc, "tp": tp, "attempted": att, "gold": gold}

def solo_subset(ds, model, docs):
    docset = set(docs)
    return score_subset(ds, {k: r for k, r in ds.pred[model].items() if k[0] in docset}, docs)

held = {"seed": SEED, "calibration_n": 30,
        "split_rule": "random.Random(20261214).sample(doc_ids,30), fresh RNG per dataset; eval=rest in loader order",
        "thresholds": [80, 85, 90, 95, 98], "pairs": {}}
print(f"\n== 2. Held-out cascade threshold (seed={SEED}, calib=30 docs)")
for ds_name, cheap, exp in (("cuad", "qwen", "sonnet"),
                            ("extractbench", "flash", "sonnet"),
                            ("extractbench", "flash", "gemini")):
    ds = data[ds_name]
    calib = random.Random(SEED).sample(ds.doc_ids, 30)
    calib_set = set(calib)
    ev = [d for d in ds.doc_ids if d not in calib_set]
    pair = {"dataset": ds_name, "cheap": cheap, "expensive": exp,
            "n_docs": len(ds.doc_ids), "calibration_docs": calib,
            "n_eval_docs": len(ev),
            "gold_calibration": sum(ds.gold_per_doc[d] for d in calib),
            "gold_eval": sum(ds.gold_per_doc[d] for d in ev),
            "cpd_cheap": CPD[(ds_name, cheap)], "cpd_expensive": CPD[(ds_name, exp)]}
    for level in ("field", "doc"):
        table = {}
        for T in held["thresholds"]:
            row = {}
            for subset_name, docs in (("calibration", calib), ("eval", ev)):
                pred, n_esc = cascade_pred(ds, cheap, exp, T, docs, level)
                esc = n_esc / len(docs)
                row[subset_name] = {**score_subset(ds, pred, docs),
                                    "doc_esc_rate": esc, "n_doc_esc": n_esc,
                                    "cost_per_doc": CPD[(ds_name, cheap)] + esc * CPD[(ds_name, exp)]}
            table[str(T)] = row
        best_f1 = max(table[str(T)]["calibration"]["f1"] for T in held["thresholds"])
        tied = [T for T in held["thresholds"] if table[str(T)]["calibration"]["f1"] == best_f1]
        chosen_T = min(tied)
        pair[level] = {"table": table, "chosen_T": chosen_T, "tied_T_at_best_calib_f1": tied,
                       "chosen_calibration": table[str(chosen_T)]["calibration"],
                       "chosen_eval": table[str(chosen_T)]["eval"]}
    solos_cal = {m: solo_subset(ds, m, calib) for m in off.MODELS}
    solos_ev = {m: solo_subset(ds, m, ev) for m in off.MODELS}
    best_ev = max(solos_ev, key=lambda m: solos_ev[m]["f1"])
    best_exp_ev = max(off.EXPENSIVE, key=lambda m: solos_ev[m]["f1"])
    best_cal = max(solos_cal, key=lambda m: solos_cal[m]["f1"])
    ch = pair["field"]["chosen_eval"]
    pair["solo_calibration"] = solos_cal
    pair["solo_eval"] = solos_ev
    pair["best_solo_eval_descriptive"] = {"model": best_ev, **solos_ev[best_ev],
                                          "cost_per_doc": CPD[(ds_name, best_ev)]}
    pair["best_expensive_solo_eval"] = {"model": best_exp_ev, **solos_ev[best_exp_ev],
                                        "cost_per_doc": CPD[(ds_name, best_exp_ev)]}
    pair["best_solo_by_calibration_then_eval"] = {
        "model": best_cal, "calibration": solos_cal[best_cal], "eval": solos_ev[best_cal],
        "cost_per_doc": CPD[(ds_name, best_cal)]}
    pair["field_chosen_vs"] = {
        "cascade_minus_best_solo_eval_f1": ch["f1"] - solos_ev[best_ev]["f1"],
        "cascade_minus_expensive_solo_eval_f1": ch["f1"] - solos_ev[exp]["f1"],
        "cascade_minus_cheap_solo_eval_f1": ch["f1"] - solos_ev[cheap]["f1"],
        "cascade_cost_over_expensive_solo_cost": ch["cost_per_doc"] / CPD[(ds_name, exp)],
        "cascade_cost_over_best_solo_cost": ch["cost_per_doc"] / CPD[(ds_name, best_ev)]}
    held["pairs"][f"{ds_name} {cheap}->{exp}"] = pair
    print(f"   {ds_name} {cheap}->{exp}: calib gold={pair['gold_calibration']} eval docs={len(ev)} gold={pair['gold_eval']}")
    for T in held["thresholds"]:
        c = pair["field"]["table"][str(T)]["calibration"]; e = pair["field"]["table"][str(T)]["eval"]
        print(f"      field T{T}: calib F1={c['f1']:.3f} esc={c['doc_esc_rate']:.3f} ${c['cost_per_doc']:.4f} | "
              f"eval F1={e['f1']:.3f} esc={e['doc_esc_rate']:.3f} (${e['n_doc_esc']}/{len(ev)}) ${e['cost_per_doc']:.4f}")
    print(f"      CHOSEN field T={pair['field']['chosen_T']} (tied {pair['field']['tied_T_at_best_calib_f1']}) "
          f"eval F1={ch['f1']:.3f} esc={ch['doc_esc_rate']:.3f} ${ch['cost_per_doc']:.4f}/doc | "
          f"cheap solo eval={solos_ev[cheap]['f1']:.3f} exp solo eval={solos_ev[exp]['f1']:.3f} "
          f"best solo eval={best_ev} {solos_ev[best_ev]['f1']:.3f} (${CPD[(ds_name,best_ev)]:.4f}) "
          f"best-exp eval={best_exp_ev} {solos_ev[best_exp_ev]['f1']:.3f} | "
          f"doc-level chosen T={pair['doc']['chosen_T']} eval F1={pair['doc']['chosen_eval']['f1']:.3f} "
          f"esc={pair['doc']['chosen_eval']['doc_esc_rate']:.3f} ${pair['doc']['chosen_eval']['cost_per_doc']:.4f}")
    print(f"      solo eval F1: " + " ".join(f"{m}={solos_ev[m]['f1']:.3f}" for m in off.MODELS))
out["heldout_cascade"] = held

# ------------------------------------------------------------ 3. unlocated
unl = {}
print("\n== 3. Unlocated gold (strata-consistent occ==0)")
for ds_name in off.DATASETS:
    ds = data[ds_name]
    by = defaultdict(lambda: {"gold": 0, "unlocated": 0, "unlocated_literal": 0,
                              "occ_0": 0, "occ_1": 0, "occ_ge2": 0,
                              "empty_or_len_lt2_norm": 0})
    n_pairs = 0; keys_seen = set()
    for d in ds.docs:
        nt = norm(d["text"])
        for k, v in d["gold"]:
            n_pairs += 1; keys_seen.add((d["doc_id"], k))
            s = ds.gold_stratum[(d["doc_id"], k)]
            nv = norm(v)
            occ = nt.count(nv) if nv and len(nv) >= 2 else 0
            b = by[s]; b["gold"] += 1
            b["unlocated"] += 1 if occ == 0 else 0
            b["unlocated_literal"] += 1 if nv and nt.count(nv) == 0 else 0
            b["occ_0" if occ == 0 else "occ_1" if occ == 1 else "occ_ge2"] += 1
            b["empty_or_len_lt2_norm"] += 1 if not nv or len(nv) < 2 else 0
    for s, b in by.items():
        b["unlocated_frac"] = b["unlocated"] / b["gold"] if b["gold"] else None
        b["unlocated_literal_frac"] = b["unlocated_literal"] / b["gold"] if b["gold"] else None
    tot_g = sum(b["gold"] for b in by.values()); tot_u = sum(b["unlocated"] for b in by.values())
    tot_ul = sum(b["unlocated_literal"] for b in by.values())
    short_vals = Counter()
    short_literal_present = 0
    for d in ds.docs:
        nt = norm(d["text"])
        for k, v in d["gold"]:
            nv = norm(v)
            if not nv or len(nv) < 2:
                short_vals[repr(v)] += 1
                if nv and nt.count(nv) > 0:
                    short_literal_present += 1
    unl[ds_name] = {"gold_pairs": n_pairs, "unique_doc_key": len(keys_seen),
                    "ngold_ds": ds.ngold, "gold_by_stratum_ds": dict(ds.gold_s),
                    "by_stratum": dict(by),
                    "overall": {"gold": tot_g, "unlocated": tot_u,
                                "unlocated_frac": tot_u / tot_g,
                                "unlocated_literal": tot_ul,
                                "unlocated_literal_frac": tot_ul / tot_g},
                    "short_norm_gold_values": dict(short_vals.most_common(20)),
                    "short_norm_literal_present_in_text": short_literal_present}
    print(f"   {ds_name}: pairs={n_pairs} unique={len(keys_seen)} overall unlocated "
          f"{tot_u}/{tot_g}={tot_u/tot_g:.3f} (literal {tot_ul}/{tot_g}={tot_ul/tot_g:.3f}; "
          f"short-norm gold={sum(short_vals.values())} of which literal-present="
          f"{short_literal_present}, values={dict(short_vals.most_common(8))})")
    for s in off.STRATA:
        if s in by:
            b = by[s]
            print(f"      {s:22s} {b['unlocated']}/{b['gold']}={b['unlocated_frac']:.3f} "
                  f"(literal {b['unlocated_literal']}, occ0/1/>=2={b['occ_0']}/{b['occ_1']}/{b['occ_ge2']}, "
                  f"short-norm={b['empty_or_len_lt2_norm']})")
        else:
            print(f"      {s:22s} (no such stratum)")
out["unlocated_gold"] = unl

# ------------------------------------------------------------ 4. carryover
carry = {}
print("\n== 4. Carryover checks")

# (a) Flash ExtractBench exact ranking
eb = data["extractbench"]
rank_rows = {}
for m in off.MODELS:
    rows = eb.raw[m]; tp = sum(1 for r in rows if r["correct"])
    raw_f1 = off.f1(tp, len(rows), eb.ngold)[2]
    ded = eb.score(eb.pred[m])
    rank_rows[m] = {"raw_f1": raw_f1, "raw_tp": tp, "raw_rows": len(rows),
                    "deduped_f1": ded["f1"], "deduped_tp": ded["tp"],
                    "deduped_attempted": ded["attempted"]}
for key in ("raw_f1", "deduped_f1"):
    order = sorted(off.MODELS, key=lambda m: -rank_rows[m][key])
    for i, m in enumerate(order, 1):
        rank_rows[m][f"rank_{key}"] = i
    rank_rows[f"order_{key}"] = order
carry["a_flash_extractbench_exact"] = rank_rows
print("   (a) EB exact raw order: " + " > ".join(
    f"{m} {rank_rows[m]['raw_f1']:.3f}" for m in rank_rows["order_raw_f1"]))
print("       EB exact deduped order: " + " > ".join(
    f"{m} {rank_rows[m]['deduped_f1']:.3f}" for m in rank_rows["order_deduped_f1"]))

# (b) cost ratios
def ratio(ds_name, a, b):
    r = CPD[(ds_name, a)] / CPD[(ds_name, b)]
    return {"dataset": ds_name, "cheap": a, "expensive": b,
            "cpd_cheap": CPD[(ds_name, a)], "cpd_expensive": CPD[(ds_name, b)],
            "ratio_cheap_over_expensive": r, "expensive_over_cheap": 1 / r,
            "as_1_over_x": 1 / r}
b_out = {
    "qwen_vs_sonnet_cuad": ratio("cuad", "qwen", "sonnet"),
    "flash_vs_sonnet_kleister": ratio("kleister", "flash", "sonnet"),
    "flash_vs_sonnet_extractbench": ratio("extractbench", "flash", "sonnet"),
    "flash_vs_sonnet_cuad": ratio("cuad", "flash", "sonnet"),
    "flash_vs_all_expensive_kleister_extractbench": [
        ratio(ds_name, "flash", e) for ds_name in ("kleister", "extractbench")
        for e in off.EXPENSIVE],
}
xs = [r["as_1_over_x"] for r in b_out["flash_vs_all_expensive_kleister_extractbench"]]
b_out["flash_vs_all_expensive_range_1_over_x"] = [min(xs), max(xs)]
carry["b_cost_ratios"] = b_out
for name in ("qwen_vs_sonnet_cuad", "flash_vs_sonnet_kleister",
             "flash_vs_sonnet_extractbench", "flash_vs_sonnet_cuad"):
    r = b_out[name]
    print(f"   (b) {name}: ${r['cpd_cheap']:.6f} vs ${r['cpd_expensive']:.6f} "
          f"ratio={r['ratio_cheap_over_expensive']:.4f} = 1/{r['as_1_over_x']:.2f}")
print("       flash vs all expensive (Kleister+EB): " + "; ".join(
    f"{r['dataset']}/{r['expensive']} 1/{r['as_1_over_x']:.2f}"
    for r in b_out["flash_vs_all_expensive_kleister_extractbench"]) +
    f" | range 1/{min(xs):.2f}-1/{max(xs):.2f}")

# (c) Kleister identical vs conflicting
kle = data["kleister"]; c_out = {}
for m in list(off.MODELS) + ["sonnet_alias"]:
    sc = kle.score(kle.pred[m])["by_stratum"]
    ident, confl = sc["repeated-identical"], sc["repeated-conflicting"]
    c_out[m] = {"identical": ident, "conflicting": confl,
                "conflicting_minus_identical_f1": confl["f1"] - ident["f1"],
                "higher": "conflicting" if confl["f1"] > ident["f1"] else
                          "identical" if ident["f1"] > confl["f1"] else "tie"}
carry["c_kleister_identical_vs_conflicting"] = c_out
print("   (c) Kleister F1 identical vs conflicting (gold "
      f"{c_out['flash']['identical']['gold']} vs {c_out['flash']['conflicting']['gold']}):")
for m, v in c_out.items():
    print(f"       {m:12s} ident={v['identical']['f1']:.3f} ({v['identical']['tp']}/{v['identical']['attempted']}) "
          f"conf={v['conflicting']['f1']:.3f} ({v['conflicting']['tp']}/{v['conflicting']['attempted']}) "
          f"diff={v['conflicting_minus_identical_f1']:+.3f} higher={v['higher']}")

# (d) CUAD overlap overall (review_fixes2 replication + deduped variant)
d_out = {}
for m in off.MODELS:
    entry = {}
    for mode in ("jaccard_gold", "jaccard_any", "any_annotated_exact"):
        gold = {k: list(v) for k, v in all_ans.items()}; tp = 0
        for r in cuad.raw[m]:
            k = (r["doc"], r["key"]); cands = gold.get(k, [])
            if mode == "any_annotated_exact":
                hit = [c for c in cands if norm(r.get("pred", "")) == norm(c)]
            elif mode == "jaccard_any":
                hit = [c for c in cands if jac(r.get("pred", ""), c) >= 0.5]
            else:
                g = cuad.gold_val.get(k)
                hit = [g] if g and jac(r.get("pred", ""), g) >= 0.5 and g in cands else []
            if hit:
                tp += 1; gold[k].remove(hit[0])
        entry[mode] = {"tp": tp, "rows": len(cuad.raw[m]), "gold": cuad.ngold,
                       "f1": off.f1(tp, len(cuad.raw[m]), cuad.ngold)[2]}
    # deduped variant: att = all deduped predictions, gold = ngold
    for mode in ("deduped_jaccard_gold", "deduped_jaccard_any"):
        tp = 0
        for k, r in cuad.pred[m].items():
            if mode == "deduped_jaccard_gold":
                g = cuad.gold_val.get(k)
                tp += 1 if g and jac(r.get("pred", ""), g) >= 0.5 else 0
            else:
                tp += 1 if any(jac(r.get("pred", ""), c) >= 0.5
                               for c in all_ans.get(k, [])) else 0
        entry[mode] = {"tp": tp, "attempted": len(cuad.pred[m]), "gold": cuad.ngold,
                       "f1": off.f1(tp, len(cuad.pred[m]), cuad.ngold)[2]}
    d_out[m] = entry
for mode in ("jaccard_gold", "jaccard_any", "any_annotated_exact",
             "deduped_jaccard_gold", "deduped_jaccard_any"):
    order = sorted(off.MODELS, key=lambda m: -d_out[m][mode]["f1"])
    d_out[f"order_{mode}"] = order
    print(f"   (d) CUAD {mode} order: " + " > ".join(
        f"{m} {d_out[m][mode]['f1']:.3f}" for m in order))
carry["d_cuad_overlap_overall"] = d_out

# (e) any-annotated excl Parties conflicting (+ exact for context)
e_out = {}
for m in off.MODELS:
    tp_any = tp_ex = att = 0
    for k in nonp:
        r = cuad.pred[m].get(k)
        if r is None: continue
        att += 1
        tp_any += 1 if norm(r.get("pred", "")) in {norm(v) for v in all_ans.get(k, [])} else 0
        tp_ex += 1 if norm(r.get("pred", "")) == norm(cuad.gold_val[k]) else 0
    e_out[m] = {"any_annotated": {"tp": tp_any, "attempted": att, "gold": len(nonp),
                                  "f1": off.f1(tp_any, att, len(nonp))[2]},
                "exact_first_span": {"tp": tp_ex, "attempted": att, "gold": len(nonp),
                                     "f1": off.f1(tp_ex, att, len(nonp))[2]}}
carry["e_any_annotated_excl_parties_conflicting"] = e_out
print("   (e) any-annotated excl-Parties conflicting (gold=55): " + "; ".join(
    f"{m} F1={e_out[m]['any_annotated']['f1']:.3f} tp={e_out[m]['any_annotated']['tp']}/{e_out[m]['any_annotated']['attempted']}att"
    for m in off.MODELS))

# (f) human routing T80 + (g) conf>=95 error, all datasets/models
f_out, g_out = {}, {}
for ds_name in off.DATASETS:
    ds = data[ds_name]
    models = list(off.MODELS) + (["sonnet_alias"] if ds_name == "kleister" else [])
    f_out[ds_name], g_out[ds_name] = {}, {}
    for m in models:
        hf = off.human_field(ds, m, 80); hd = off.human_doc(ds, m, 80)
        f_out[ds_name][m] = {"field_rate": hf["human_rate"], "n_routed": hf["n_routed"],
                             "n_attempted": hf["n_attempted"], "field_f1": hf["f1"],
                             "doc_rate": hd["doc_rate"], "n_routed_docs": hd["n_routed_docs"],
                             "n_docs": len(ds.doc_ids), "doc_f1": hd["f1"]}
        rows = list(ds.pred[m].values())
        def err(sel):
            sub = [r for r in rows if sel(off.conf_of(r))]
            wrong = sum(1 for r in sub if not r["correct"])
            return {"n": len(sub), "wrong": wrong,
                    "error_rate": wrong / len(sub) if sub else None}
        gold_keys = set(ds.gold_val.keys())
        sub_gold = [r for k, r in ds.pred[m].items()
                    if k in gold_keys and off.conf_of(r) >= 95]
        wrong_gold = sum(1 for r in sub_gold if not r["correct"])
        g_out[ds_name][m] = {
            "conf_ge95": err(lambda c: c >= 95), "conf_gt95": err(lambda c: c > 95),
            "conf_eq100": err(lambda c: c == 100),
            "conf_95_to_99": err(lambda c: 95 <= c < 100),
            "conf_ge95_gold_keys_only": {"n": len(sub_gold), "wrong": wrong_gold,
                                         "error_rate": wrong_gold / len(sub_gold) if sub_gold else None},
            "n_attempted_deduped": len(rows),
            "frac_attempted_ge95": (sum(1 for r in rows if off.conf_of(r) >= 95) / len(rows)),
            "n_wrong_total": sum(1 for r in rows if not r["correct"]),
        }
carry["f_human_routing_t80"] = f_out
carry["g_auto_approve_conf_ge95_error"] = g_out
for ds_name in off.DATASETS:
    print(f"   (f) human T80 field rate {ds_name}: " + "; ".join(
        f"{m} {f_out[ds_name][m]['field_rate']:.3f} ({f_out[ds_name][m]['n_routed']}/{f_out[ds_name][m]['n_attempted']})"
        for m in off.MODELS))
for ds_name in off.DATASETS:
    print(f"   (g) conf>=95 error {ds_name}: " + "; ".join(
        f"{m} {g_out[ds_name][m]['conf_ge95']['error_rate']:.3f} "
        f"({g_out[ds_name][m]['conf_ge95']['wrong']}/{g_out[ds_name][m]['conf_ge95']['n']})"
        if g_out[ds_name][m]['conf_ge95']['n'] else f"{m} n=0"
        for m in off.MODELS))
out["carryover"] = carry

# replication checks vs prior JSONs (drift alarm, not new results)
checks = {}
r2 = json.load(open("results/review_fixes2_2026-12-13.json"))
checks["cuad_overlap_jaccard_any_max_abs_diff_vs_review_fixes2"] = max(
    abs(d_out[m]["jaccard_any"]["f1"] - r2["cuad_overlap"][m]["jaccard_any"])
    for m in off.MODELS)
r1 = json.load(open("results/review_fixes_2026-12-13.json"))
checks["any_excl_max_abs_diff_vs_review_fixes"] = max(
    abs(e_out[m]["any_annotated"]["f1"] - r1["cuad_parties"][m]["conf_excl_any_annotated"][0])
    for m in off.MODELS)
checks["human_t80_max_abs_diff_vs_offline_json"] = max(
    abs(f_out[ds][m]["field_rate"] - oj["human"][ds][m]["field"]["80"]["human_rate"])
    for ds in off.DATASETS for m in off.MODELS)
out["replication_checks"] = checks
print("\nreplication checks:", checks)
assert max(checks.values()) < 1e-9, checks

json.dump(out, open("results/review4_analyses_2026-12-14.json", "w"), indent=1)
print("wrote results/review4_analyses_2026-12-14.json")
