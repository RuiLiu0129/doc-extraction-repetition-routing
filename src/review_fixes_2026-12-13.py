#!/usr/bin/env python3
"""Offline verification + fixes for external review (2026-12-13). $0, no API."""
import importlib.util, json, os, re, sys
from collections import Counter, defaultdict
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src")); os.chdir(BASE)
import numpy as np
spec = importlib.util.spec_from_file_location(
    "off", os.path.join(BASE, "src", "offline_analyses_schema_2026-12-13.py"))
off = importlib.util.module_from_spec(spec); spec.loader.exec_module(off)
from step1_multipage_smoke import norm, CUAD_SHORT_LABELS
from score_two_tier import canon, NONE, load_gold, score_file

out = {}
data = {n: off.DS(n) for n in off.DATASETS}
data["kleister"].add_alias_sonnet()

# ---- 1. Table 2 audit: exact/semantic raw rows all legs ----
tab2 = {}
for ds_name in off.DATASETS:
    gold_by_doc, stratum_counts, ngold = load_gold(ds_name)
    for m, stem in off.MODELS.items():
        path = f"results/{stem}_{off.SPLIT[ds_name]}_fulltext_schema.jsonl"
        r = score_file(path, ds_name, "fulltext", gold_by_doc, stratum_counts, ngold)
        tab2[f"{ds_name}/{m}"] = {"exact": r["exact"]["f1"], "semantic": r["semantic"]["f1"],
                                  "rows": r["rows"], "docs_seen": r["docs_seen"]}
        print(f"tab2 {ds_name:13s} {m:7s} exact={r['exact']['f1']:.3f} sem={r['semantic']['f1']:.3f}")
out["table2_audit"] = tab2
# sonnet kleister semantic as-is (no alias) + alias semantic
print("sonnet kleister sem as-is", tab2["kleister/sonnet"])

# ---- 2. CUAD conflicting / Parties ----
cuad = data["cuad"]
conf_gold = [(d, k) for (d, k), s in cuad.gold_stratum.items() if s == "repeated-conflicting"]
by_label = Counter(k for d, k in conf_gold)
print("conflicting gold", len(conf_gold), dict(by_label))
# all annotated answers per (doc,label) from raw CUAD json
raw = json.load(open("data/test.json"))
all_ans = {}
for i, entry in enumerate(raw["data"][:102]):
    for para in entry["paragraphs"]:
        for qa in para["qas"]:
            mm = re.search(r'related to "([^"]+)"', qa["question"])
            if not mm or mm.group(1) not in CUAD_SHORT_LABELS:
                continue
            vals = [a["text"] for a in qa.get("answers") or [] if a.get("text")]
            if vals:
                all_ans.setdefault((f"cuad-test-{i}", mm.group(1)), []).extend(vals)

def stratum_f1(pred, keys):
    gold_n = len(keys); att = tp = 0
    for k in keys:
        r = pred.get(k)
        if r is not None:
            att += 1; tp += 1 if r["correct"] else 0
    return off.f1(tp, att, gold_n)[2], tp, att, gold_n

parties = {}
for m in off.MODELS:
    pred = cuad.pred[m]
    excl = [k for k in conf_gold if k[1] != "Parties"]
    only = [k for k in conf_gold if k[1] == "Parties"]
    f_all = stratum_f1(pred, conf_gold); f_ex = stratum_f1(pred, excl); f_pa = stratum_f1(pred, only)
    # any-annotated-value: pred correct if norm matches ANY distinct annotated value
    tp_any = att_any = 0; tp_any_ex = att_any_ex = 0
    for k in conf_gold:
        r = pred.get(k)
        if r is None: continue
        att_any += 1
        ok = norm(r.get("pred", "")) in {norm(v) for v in all_ans.get(k, [])}
        tp_any += 1 if ok else 0
        if k[1] != "Parties":
            att_any_ex += 1; tp_any_ex += 1 if ok else 0
    f_any = off.f1(tp_any, att_any, len(conf_gold))[2]
    f_any_ex = off.f1(tp_any_ex, att_any_ex, len(excl))[2]
    parties[m] = {"conf_all": f_all, "conf_excl_parties": f_ex, "parties_only": f_pa,
                  "conf_any_annotated": [f_any, tp_any, att_any],
                  "conf_excl_any_annotated": [f_any_ex, tp_any_ex, att_any_ex]}
    print(f"parties {m:7s} all={f_all[0]:.3f}({f_all[1]}/{f_all[3]}) excl={f_ex[0]:.3f}({f_ex[1]}/{f_ex[3]}) "
          f"parties={f_pa[0]:.3f}({f_pa[1]}/{f_pa[3]}) any={f_any:.3f}({tp_any}) any_excl={f_any_ex:.3f}({tp_any_ex})")
out["cuad_conflicting_by_label"] = dict(by_label)
out["cuad_parties"] = parties
# gold selection: first answer; distinct counts for Parties
pd = [len({norm(v) for v in all_ans.get(k, [])}) for k in conf_gold if k[1] == "Parties"]
print("Parties distinct annotated values: mean", np.mean(pd), "max", max(pd))

# ---- 3. Cascade escalation fractions (doc vs field) at headline points ----
def esc_fracs(ds_name, cheap, T):
    ds = data[ds_name]; ndoc_esc = 0; nfield_esc = 0; nfield = 0
    for d in ds.doc_ids:
        rows = ds.by_doc[cheap].get(d, {})
        low = [k for k, r in rows.items() if off.conf_of(r) < T]
        nfield += len(rows); nfield_esc += len(low)
        if not rows or low: ndoc_esc += 1
    return {"doc_esc_frac": ndoc_esc / len(ds.doc_ids), "n_doc_esc": ndoc_esc,
            "field_esc_frac": nfield_esc / nfield if nfield else 0, "n_field_esc": nfield_esc, "n_field": nfield}
casc = {}
for ds_name, cheap, exp, T in [("cuad","qwen","sonnet",95), ("cuad","haiku","sonnet",95),
                               ("extractbench","flash","sonnet",90), ("extractbench","flash","gemini",95),
                               ("kleister","flash","sonnet",100)]:
    e = esc_fracs(ds_name, cheap, T)
    e["cost_doc_level"] = off.CPD[(ds_name, cheap)] + e["doc_esc_frac"] * off.CPD[(ds_name, exp)]
    e["cost_field_prorated_wrong"] = off.CPD[(ds_name, cheap)] + e["field_esc_frac"] * off.CPD[(ds_name, exp)]
    casc[f"{ds_name} {cheap}->{exp} T{T}"] = e
    print("cascade", ds_name, cheap, exp, T, {k: round(v,4) if isinstance(v,float) else v for k,v in e.items()})
out["cascade_esc"] = casc

# ---- 4. Paired doc-level bootstrap ----
rng = np.random.default_rng(20261213)
def doc_counts(ds, pred):
    tp = Counter(); att = Counter()
    for (d, k), r in pred.items():
        att[d] += 1; tp[d] += 1 if r["correct"] else 0
    return (np.array([tp[d] for d in ds.doc_ids], float),
            np.array([att[d] for d in ds.doc_ids], float),
            np.array([ds.gold_per_doc[d] for d in ds.doc_ids], float))
def f1_from(tp, att, gold):
    p = tp/att if att else 0; r = tp/gold if gold else 0
    return 2*p*r/(p+r) if p+r else 0.0
def boot_diff(ds, pred_a, pred_b, B=10000):
    ta, aa, g = doc_counts(ds, pred_a); tb, ab, _ = doc_counts(ds, pred_b)
    n = len(g); diffs = np.empty(B); fa = np.empty(B); fb = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        fa[b] = f1_from(ta[idx].sum(), aa[idx].sum(), g[idx].sum())
        fb[b] = f1_from(tb[idx].sum(), ab[idx].sum(), g[idx].sum())
        diffs[b] = fa[b] - fb[b]
    q = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    return {"f1_a": f1_from(ta.sum(), aa.sum(), g.sum()), "ci_a": q(fa),
            "f1_b": f1_from(tb.sum(), ab.sum(), g.sum()), "ci_b": q(fb),
            "diff": f1_from(ta.sum(), aa.sum(), g.sum()) - f1_from(tb.sum(), ab.sum(), g.sum()),
            "ci_diff": q(diffs), "p_diff_le_0": float((diffs <= 0).mean())}
def cascade_pred(ds, cheap, exp, T):
    final = {}
    for d in ds.doc_ids:
        crows = ds.by_doc[cheap].get(d, {}); erows = ds.by_doc[exp].get(d, {})
        mc = min((off.conf_of(r) for r in crows.values()), default=None)
        chosen = dict(crows)
        if mc is None or mc < T:
            for k, er in erows.items():
                cr = crows.get(k)
                if cr is None or off.conf_of(cr) < T: chosen[k] = er
        for k, r in chosen.items(): final[(d, k)] = r
    return final
boot = {}
comparisons = [
    ("cuad sonnet vs qwen", "cuad", lambda ds: ds.pred["sonnet"], lambda ds: ds.pred["qwen"]),
    ("cuad qwen->sonnet T95 vs sonnet", "cuad", lambda ds: cascade_pred(ds,"qwen","sonnet",95), lambda ds: ds.pred["sonnet"]),
    ("cuad haiku->sonnet T95 vs sonnet", "cuad", lambda ds: cascade_pred(ds,"haiku","sonnet",95), lambda ds: ds.pred["sonnet"]),
    ("kleister flash vs gemini", "kleister", lambda ds: ds.pred["flash"], lambda ds: ds.pred["gemini"]),
    ("kleister sonnet_alias vs flash", "kleister", lambda ds: ds.pred["sonnet_alias"], lambda ds: ds.pred["flash"]),
    ("extractbench sonnet vs flash", "extractbench", lambda ds: ds.pred["sonnet"], lambda ds: ds.pred["flash"]),
    ("extractbench flash->sonnet T90 vs sonnet", "extractbench", lambda ds: cascade_pred(ds,"flash","sonnet",90), lambda ds: ds.pred["sonnet"]),
    ("extractbench flash->gemini T95 vs sonnet", "extractbench", lambda ds: cascade_pred(ds,"flash","gemini",95), lambda ds: ds.pred["sonnet"]),
]
for name, ds_name, fa_, fb_ in comparisons:
    ds = data[ds_name]
    boot[name] = boot_diff(ds, fa_(ds), fb_(ds))
    b = boot[name]
    print(f"boot {name}: {b['f1_a']:.3f} vs {b['f1_b']:.3f} diff={b['diff']:+.3f} CI[{b['ci_diff'][0]:+.3f},{b['ci_diff'][1]:+.3f}] p={b['p_diff_le_0']:.3f}")
out["bootstrap"] = boot
json.dump(out, open("results/review_fixes_2026-12-13.json", "w"), indent=1, default=str)
print("wrote results/review_fixes_2026-12-13.json")
