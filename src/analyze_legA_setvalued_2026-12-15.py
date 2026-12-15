#!/usr/bin/env python3
"""Leg A set-valued rescoring (2026-12-15). Offline, $0, no API.

Replicates analyze_legAB_2026-12-15.py exactly for gold/strata/prediction
loading (glob results/legA_fulllabel_{model}*.jsonl sorted, first row per
(doc,key) wins via setdefault -- this merges the _s1/_s2/_s3 supplements
for mini/qwen), and reviewW_offline_2026-12-15.py for set-valued scoring:
  first-span exact : norm(pred) == norm(first gold)
  set-valued exact : any(norm(pred) == norm(c) for c in all annotated spans)
  set-valued norm2 : any(norm2(pred) == norm2(c) ...), norm2 copied verbatim
                     from reviewW (NFKC/punct/quote/section-number tolerant)
  overlap          : any(token-set Jaccard(pred,c) >= 0.5 ...)
norm is imported from step1_multipage_smoke (same as both prior scripts).
Micro P/R/F1: P=TP/attempted, R=TP/n_gold, F1=2TP/(attempted+n_gold);
attempted = non-empty pred present; missing/unparseable docs count as
missed (in n_gold, not attempted) -- Haiku covers 99/102 docs.

Sanity gate: subset sizes and every first-span/overlap TP+attempted count
must reproduce results/legAB_analyses_2026-12-15.json exactly, else abort
before writing any new numbers.

Bootstrap: document resample over docs containing clean-367 keys, 10,000
reps, fresh random.Random(20261215) per model, percentile CI at sorted
indices 250/9750 (same convention as analyze_legAB). Gap CI: paired doc
resample over docs in clean-367 union single-same-labels, same seed/reps.
Writes results/legA_setvalued_2026-12-15.json."""
import glob, importlib.util, json, os, random, re, sys, unicodedata
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE); sys.path.insert(0, os.path.join(BASE, "src"))
spec = importlib.util.spec_from_file_location("ab", "src/run_legAB_2026-12-15.py")
ab = importlib.util.module_from_spec(spec); spec.loader.exec_module(ab)
from step1_multipage_smoke import norm, stratum, count_occurrences

# norm2 copied verbatim from reviewW_offline_2026-12-15.py
def norm2(s):
    """NFKC + punctuation/quote/section-number tolerant."""
    t = unicodedata.normalize("NFKC", str(s)).lower()
    t = t.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    t = re.sub(r"^\s*(section|article|clause|§)?\s*\d+(\.\d+)*[.):\-]?\s+", "", t)  # leading sec no
    t = re.sub(r"[^a-z0-9]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()

def toks(s): return set(re.findall(r"[a-z0-9]+", str(s).lower()))
def jac(a, b):
    A, B = toks(a), toks(b); return len(A & B) / len(A | B) if A and B else 0

# gold/strata: identical construction to analyze_legAB
docs = ab.load_all(); gold = {}; strat = {}; allans = {}
for d in docs:
    for lab, val in d["gold"]:
        k = (d["doc_id"], lab); gold[k] = val
        allans[k] = d["all_answers"].get(lab, [val])
        strat[k] = stratum(count_occurrences(val, d["text"]),
                           len({norm(v) for v in allans[k]}), len(allans[k]))

def load(path):
    """Identical to analyze_legAB.load: sorted glob, first row wins."""
    rows = {}; files = sorted(glob.glob(path.replace(".jsonl", "*.jsonl")))
    for fn in files:
        for line in open(fn):
            if line.strip():
                r = json.loads(line); rows.setdefault((r["doc"], r["key"]), r)
    return rows, files

METRICS = ("first_exact", "set_exact", "set_norm2", "overlap")
def hits(pred, k):
    r = pred.get(k)
    if r is None or not str(r.get("pred", "")).strip():
        return None
    p = str(r["pred"]); cands = allans[k]
    return {
        "first_exact": norm(p) == norm(gold[k]),
        "set_exact": any(norm(p) == norm(c) for c in cands),
        "set_norm2": any(norm2(p) == norm2(c) for c in cands),
        "overlap": any(jac(p, c) >= 0.5 for c in cands),
    }

def prf(tp, att, g):
    return {"tp": tp,
            "precision": round(tp / att, 4) if att else 0.0,
            "recall": round(tp / g, 4) if g else 0.0,
            "f1": round(2 * tp / (att + g), 4) if att + g else 0.0}

def score(pred, keys):
    att = 0; tp = Counter()
    for k in keys:
        h = hits(pred, k)
        if h is None: continue
        att += 1
        for m in METRICS: tp[m] += h[m]
    return {"n_gold": len(keys), "attempted": att,
            **{m: prf(tp[m], att, len(keys)) for m in METRICS}}

allk = list(gold)
subsets = {
    "all": allk,
    "single": [k for k in allk if strat[k] == "single"],
    "identical": [k for k in allk if strat[k] == "repeated-identical"],
    "conflicting_as_annotated": [k for k in allk if strat[k] == "repeated-conflicting"],
    "conflicting_clean_excl_parties_effdate": [k for k in allk if strat[k] == "repeated-conflicting" and k[1] not in ("Parties", "Effective Date")],
    "conflicting_excl_parties": [k for k in allk if strat[k] == "repeated-conflicting" and k[1] != "Parties"],
}
clean_labels = sorted({k[1] for k in subsets["conflicting_clean_excl_parties_effdate"]})
subsets["single_same_clean_labels"] = [k for k in allk if strat[k] == "single" and k[1] in clean_labels]

# ---------- sanity gate vs legAB json ----------
ref = json.load(open("results/legAB_analyses_2026-12-15.json"))
expected_sizes = {"all": 1244, "single": 652, "identical": 110,
                  "conflicting_as_annotated": 482,
                  "conflicting_clean_excl_parties_effdate": 367,
                  "conflicting_excl_parties": 381,
                  "single_same_clean_labels": 507}
problems = []
for name, exp in expected_sizes.items():
    if len(subsets[name]) != exp or ref["subset_sizes"][name] != exp:
        problems.append(f"subset {name}: got {len(subsets[name])}, legAB {ref['subset_sizes'][name]}, expected {exp}")

preds, files_used = {}, {}
for m in ["qwen", "mini", "flash", "haiku"]:
    preds[m], files_used[m] = load(f"results/legA_fulllabel_{m}.jsonl")

results = {}
for m, pred in preds.items():
    results[m] = {name: score(pred, keys) for name, keys in subsets.items()}
    for name in expected_sizes:
        got, want = results[m][name], ref["legA"][m][name]
        if got["attempted"] != want["attempted"]:
            problems.append(f"{m}/{name} attempted {got['attempted']} != legAB {want['attempted']}")
        if got["first_exact"]["tp"] != want["exact_tp"] or abs(got["first_exact"]["f1"] - want["exact_f1"]) > 5e-5:
            problems.append(f"{m}/{name} first_exact tp/f1 {got['first_exact']} != legAB tp={want['exact_tp']} f1={want['exact_f1']}")
        if got["overlap"]["tp"] != want["overlap_tp"] or abs(got["overlap"]["f1"] - want["overlap_f1"]) > 5e-5:
            problems.append(f"{m}/{name} overlap tp/f1 {got['overlap']} != legAB tp={want['overlap_tp']} f1={want['overlap_f1']}")
    # single stratum has exactly 1 annotated span by construction: set == first
    for name in ("single", "single_same_clean_labels"):
        if results[m][name]["set_exact"]["tp"] != results[m][name]["first_exact"]["tp"]:
            problems.append(f"{m}/{name} set_exact tp != first_exact tp (unexpected)")

if problems:
    print("SANITY CHECK FAILED -- not presenting new numbers:")
    for p in problems: print(" -", p)
    raise SystemExit(1)
print("sanity OK: subset sizes", {k: len(v) for k, v in subsets.items()},
      "| first-span + overlap reproduce legAB json for all 4 models x 7 subsets")

# ---------- bootstrap CIs ----------
def doc_counts(pred, keys):
    bydoc = defaultdict(list)
    for k in keys: bydoc[k[0]].append(k)
    per = {}
    for d, ks in bydoc.items():
        att = tp = 0
        for k in ks:
            h = hits(pred, k)
            if h is None: continue
            att += 1; tp += h["set_exact"]
        per[d] = (tp, att, len(ks))
    return per

def boot_f1(per, doclist, rng, reps=10000):
    vals = []
    for _ in range(reps):
        s = [doclist[rng.randrange(len(doclist))] for _ in doclist]
        tp = sum(per[d][0] for d in s); att = sum(per[d][1] for d in s); g = sum(per[d][2] for d in s)
        vals.append(2 * tp / (att + g) if att + g else 0.0)
    vals.sort()
    return [round(vals[250], 4), round(vals[9750], 4)]

clean_keys = subsets["conflicting_clean_excl_parties_effdate"]
single_keys = subsets["single_same_clean_labels"]
out = {"meta": {"date": "2026-12-15", "api_calls": 0,
                "scoring": "first/set/norm2/overlap as reviewW; norm from step1_multipage_smoke; micro F1=2TP/(att+gold)",
                "bootstrap": "document resample, 10000 reps, fresh random.Random(20261215) per model, percentile idx 250/9750",
                "files": files_used,
                "subset_sizes": {k: len(v) for k, v in subsets.items()},
                "clean_labels_n": len(clean_labels), "clean_labels": clean_labels,
                "sanity": "subset sizes + first-span/overlap TP, attempted, F1 reproduce legAB_analyses_2026-12-15.json exactly"},
       "models": {}}
for m, pred in preds.items():
    entry = {"docs_covered": len({k[0] for k in pred}),
             "subsets": results[m]}
    # clean-367 set_exact CI
    per_clean = doc_counts(pred, clean_keys)
    entry["clean367_set_exact_ci95"] = boot_f1(per_clean, sorted(per_clean), random.Random(20261215))
    entry["clean367_n_docs"] = len(per_clean)
    # matched-label gap: single_same (set=first) minus clean367 set_exact, paired doc bootstrap
    per_single = doc_counts(pred, single_keys)
    union_docs = sorted(set(per_clean) | set(per_single))
    rng = random.Random(20261215); gaps = []
    for _ in range(10000):
        s = [union_docs[rng.randrange(len(union_docs))] for _ in union_docs]
        def f1(per):
            tp = sum(per[d][0] for d in s if d in per); att = sum(per[d][1] for d in s if d in per)
            g = sum(per[d][2] for d in s if d in per)
            return 2 * tp / (att + g) if att + g else 0.0
        gaps.append(f1(per_single) - f1(per_clean))
    gaps.sort()
    gap_point = round(results[m]["single_same_clean_labels"]["set_exact"]["f1"]
                      - results[m]["conflicting_clean_excl_parties_effdate"]["set_exact"]["f1"], 4)
    entry["matched_label_gap_single_minus_clean367_set_exact"] = {
        "gap_f1": gap_point, "ci95": [round(gaps[250], 4), round(gaps[9750], 4)],
        "n_docs_union": len(union_docs)}
    # per-label clean367 + single-same-label (tiny-n caveats)
    entry["per_label"] = {}
    for lab in clean_labels:
        ck = [k for k in clean_keys if k[1] == lab]
        sk = [k for k in single_keys if k[1] == lab]
        entry["per_label"][lab] = {"clean367": score(pred, ck), "single_same_label": score(pred, sk)}
    out["models"][m] = entry

json.dump(out, open("results/legA_setvalued_2026-12-15.json", "w"), indent=1)
for m, e in out["models"].items():
    c = e["subsets"]["conflicting_clean_excl_parties_effdate"]
    s = e["subsets"]["single_same_clean_labels"]
    print(m, "docs", e["docs_covered"],
          "| clean367 att", c["attempted"],
          "first", c["first_exact"]["tp"], c["first_exact"]["f1"],
          "set", c["set_exact"]["tp"], c["set_exact"]["f1"], e["clean367_set_exact_ci95"],
          "norm2", c["set_norm2"]["tp"], c["set_norm2"]["f1"],
          "overlap", c["overlap"]["tp"], c["overlap"]["f1"],
          "| singleSame att", s["attempted"], "set", s["set_exact"]["tp"], s["set_exact"]["f1"],
          "| gap", e["matched_label_gap_single_minus_clean367_set_exact"],
          "| conf482 set", e["subsets"]["conflicting_as_annotated"]["set_exact"],
          "| exclParties381 set", e["subsets"]["conflicting_excl_parties"]["set_exact"])
print("wrote results/legA_setvalued_2026-12-15.json")
