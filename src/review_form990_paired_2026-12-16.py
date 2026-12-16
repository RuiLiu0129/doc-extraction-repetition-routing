#!/usr/bin/env python3
"""W4 Form 990 paired analysis (offline, $0; Dec 16 2026).

Paired unlabelled (prior/beginning line first, year labels stripped) vs
swapped (same label-stripped text, adjacent prior/current and
beginning/end pairs swapped so current/end is first) on the SAME first
170 filings, cheap-4. Exact + prior/competing-value pick rate, overall,
conflicting-only, and by field group. Paired transitions + exact
McNemar (binomial) on discordant exact outcomes.

Field groups, mapped from prepare_form990.py (LABELS / build_gold):
  part_I      Part I summary CY-vs-PY money fields (lines 8, 9, 12, 18):
              contributions, program service revenue, total revenue,
              total expenses. Competing value = prior-year line.
  part_X      Balance sheet EOY-vs-BOY (Part I lines 20-22, sourced from
              Part X lines 16/26/32): total assets, total liabilities,
              net assets. Competing value = beginning-of-year line.
  schedule_J  top_officer_reportable_compensation (Part VII max
              reportable comp); competing value = Schedule J max total
              compensation (prepare_form990.py schj_max_total_comp,
              reconstructed here as max 'Total Compensation Filing Org'
              / 'Total Compensation' line in the Schedule J section;
              reconstruction validated against field_stats distinct on
              all 200 docs). NOT swapped by the swapped leg (no adjacent
              prior/current pair) -> negative control.
  other       No competing value in build_gold (distinct=1 always):
              organization_name, ein, tax_period_end,
              total_fundraising_expenses (Part I 16b, CY only),
              employee_count (Part I line 5). Also not swapped in any
              gold-relevant pair -> negative control.

Occurrence counts: norm() substring counts (step1_multipage_smoke.norm,
the paper's count_occurrences method) of the current/end (gold) value
vs the prior/beginning (competing) value in the rendered UNLABELLED
text (run_form990_unlabelled_2026-12-15.unlabel applied to the original
rendered text; values/order untouched by unlabelling). Primary set =
prior-pick-eligible fields (competing value present and != gold).
Sensitivity: digit-boundary counts on the normalised text, to check
substring artefacts (e.g. '1000' inside '10000') do not drive the result.

Flash reconciliation: every Flash exact rate (labelled / unlabelled /
swapped x 170 / 200 filings x all / conflicting) with tp/gold, so the
0.998 vs 0.999 figures can be traced to subset + denominator.

Exact = norm(pred) == norm(gold) per (doc, key); verified against the
stored 'correct' flag. Attempted == gold in these legs (checked), so
exact rate == the F1 reported Dec 15.
"""
import importlib.util, json, math, os, re, statistics, sys
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE); sys.path.insert(0, os.path.join(BASE, "src"))
from step1_multipage_smoke import norm  # noqa: E402

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod
fu = _load("fu", "src/run_form990_unlabelled_2026-12-15.py")  # unlabel()

MODELS = ["qwen", "mini", "flash", "haiku"]
N = 170

GROUPS = {
    "part_I": ["contributions_and_grants_current_year",
               "program_service_revenue_current_year",
               "total_revenue_current_year",
               "total_expenses_current_year"],
    "part_X_balance": ["total_assets_end_of_year",
                       "total_liabilities_end_of_year",
                       "net_assets_end_of_year"],
    "schedule_J": ["top_officer_reportable_compensation"],
    "other": ["organization_name", "ein", "tax_period_end",
              "total_fundraising_expenses", "employee_count"],
}
FIELD_GROUP = {f: g for g, fs in GROUPS.items() for f in fs}
assert len(FIELD_GROUP) == 13

# gold field -> competing (prior/beginning) line label in original text
# (same map as analyze_form990_unlabelled_2026-12-15.py)
COMPETING_LABEL = {
    "contributions_and_grants_current_year": "8 Contributions and grants (Part VIII, line 1h) prior year",
    "program_service_revenue_current_year": "9 Program service revenue (Part VIII, line 2g) prior year",
    "total_revenue_current_year": "12 Total revenue (add lines 8 through 11) prior year",
    "total_expenses_current_year": "18 Total expenses (add lines 13-17) prior year",
    "total_assets_end_of_year": "20 Total assets (Part X, line 16) beginning of year",
    "total_liabilities_end_of_year": "21 Total liabilities (Part X, line 26) beginning of year",
    "net_assets_end_of_year": "22 Net assets or fund balances (Part X, line 32) beginning of year",
}
LABELLED = {
    "qwen": "results/openrouter_qwen_qwen3-235b-a22b-2507_form990_fulltext_schema.jsonl",
    "mini": "results/openrouter_openai_gpt-5-mini_form990_fulltext_schema.jsonl",
    "flash": "results/openrouter_google_gemini-3-flash-preview_form990_fulltext_schema.jsonl",
    "haiku": "results/openrouter_anthropic_claude-haiku-4.5_form990_fulltext_schema.jsonl",
}

all_docs = [json.loads(l) for l in open("data/form990/docs.jsonl")]
docs = all_docs[:N]
doc_ids = [d["doc_id"] for d in docs]
assert doc_ids == [f"form990-{i}" for i in range(N)]
gold = {d["doc_id"]: dict(d["gold"]) for d in all_docs}
distinct = {d["doc_id"]: {k: v["distinct"] for k, v in d["field_stats"].items()}
            for d in all_docs}

def competing_value(doc, field):
    """Prior/beginning (or Schedule J total) competing value, as printed."""
    if field in COMPETING_LABEL:
        for line in doc["text"].split("\n"):
            if ": " in line:
                k, v = line.split(": ", 1)
                if k == COMPETING_LABEL[field]:
                    return v
        return None
    if field == "top_officer_reportable_compensation":
        in_j, vals = False, []
        for line in doc["text"].split("\n"):
            if line.startswith("Schedule J (Form 990)"):
                in_j = True; continue
            if in_j and line.startswith("Schedule ") and "(Form 990)" in line:
                in_j = False
            if in_j and ": " in line:
                k, v = line.split(": ", 1)
                if k in ("Total Compensation Filing Org", "Total Compensation"):
                    try:
                        vals.append(int(v.replace(",", "")))
                    except ValueError:
                        pass
        return str(max(vals)) if vals else None
    return None

competing = {}
for d in all_docs:
    for field in gold[d["doc_id"]]:
        cv = competing_value(d, field)
        if cv is not None:
            competing[(d["doc_id"], field)] = cv

# Validate Schedule J reconstruction + distinct flags on all 200 docs:
# distinct==2 iff competing present and != gold (build_gold rule).
mismatch = []
for d in all_docs:
    for field, gv in gold[d["doc_id"]].items():
        cv = competing.get((d["doc_id"], field))
        pred_distinct = 2 if (cv is not None and norm(cv) != norm(gv)) else 1
        if pred_distinct != distinct[d["doc_id"]][field]:
            mismatch.append({"doc": d["doc_id"], "key": field, "gold": gv,
                             "competing": cv,
                             "distinct": distinct[d["doc_id"]][field]})
assert not mismatch, mismatch[:5]

def load_rows(path, n=N):
    keep = {f"form990-{i}" for i in range(n)}
    rows = {}
    for line in open(path):
        if line.strip():
            r = json.loads(line)
            if r["doc"] in keep and r.get("key"):
                assert (r["doc"], r["key"]) not in rows, (path, r)
                rows[(r["doc"], r["key"])] = r
    return rows

def is_exact(doc, key, row):
    return row is not None and norm(row["pred"]) == norm(gold[doc][key])

def is_prior_pick(doc, key, row):
    cv = competing.get((doc, key))
    return (row is not None and cv is not None
            and norm(cv) != norm(gold[doc][key])
            and norm(row["pred"]) == norm(cv))

def eligible(doc, key):
    cv = competing.get((doc, key))
    return cv is not None and norm(cv) != norm(gold[doc][key])

# Gold keys in scope, by subset
all_keys = [(d["doc_id"], k) for d in docs for k in gold[d["doc_id"]]]
subsets = {"all": all_keys,
           "conflicting": [k for k in all_keys if distinct[k[0]][k[1]] == 2]}
for g in GROUPS:
    subsets[g] = [k for k in all_keys if FIELD_GROUP[k[1]] == g]
    subsets[g + "_conflicting"] = [k for k in subsets[g]
                                   if distinct[k[0]][k[1]] == 2]

def rate(num, den):
    return round(num / den, 4) if den else None

def mcnemar_exact_p(b, c):
    """Two-sided exact binomial p for discordant pairs b vs c."""
    n = b + c
    if n == 0:
        return None
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)

paired = {}
flag_mismatches = 0
for m in MODELS:
    rows = {cond: load_rows(f"results/form990_{cond}_{m}_2026-12-15.jsonl")
            for cond in ("unlabelled", "swapped")}
    for cond, rr in rows.items():
        for (doc, key), r in rr.items():
            if bool(r["correct"]) != is_exact(doc, key, r):
                flag_mismatches += 1
    entry = {"docs": N, "gold_fields": len(all_keys), "subsets": {}}
    for name, keys in subsets.items():
        elig = [k for k in keys if eligible(*k)]
        s = {"gold": len(keys), "prior_eligible": len(elig)}
        for cond in ("unlabelled", "swapped"):
            att = sum(k in rows[cond] for k in keys)
            tp = sum(is_exact(k[0], k[1], rows[cond].get(k)) for k in keys)
            pp = sum(is_prior_pick(k[0], k[1], rows[cond].get(k)) for k in elig)
            s[cond] = {"attempted": att, "exact_tp": tp,
                       "exact": rate(tp, len(keys)),
                       "prior_picks": pp,
                       "prior_pick_rate": rate(pp, len(elig))}
        s["delta_exact_swapped_minus_unlabelled"] = (
            round(s["swapped"]["exact"] - s["unlabelled"]["exact"], 4)
            if keys else None)
        s["delta_prior_pick_swapped_minus_unlabelled"] = (
            round(s["swapped"]["prior_pick_rate"]
                  - s["unlabelled"]["prior_pick_rate"], 4)
            if elig else None)
        # paired transitions (exact)
        tr = Counter()
        for k in keys:
            u = is_exact(k[0], k[1], rows["unlabelled"].get(k))
            w = is_exact(k[0], k[1], rows["swapped"].get(k))
            tr[("both_correct" if u and w else
                "unlabelled_only" if u else
                "swapped_only" if w else "neither")] += 1
        s["transitions_exact"] = {t: tr[t] for t in
                                  ("both_correct", "unlabelled_only",
                                   "swapped_only", "neither")}
        s["mcnemar_exact_p"] = mcnemar_exact_p(tr["unlabelled_only"],
                                               tr["swapped_only"])
        # paired transitions (prior pick, eligible only)
        trp = Counter()
        for k in elig:
            u = is_prior_pick(k[0], k[1], rows["unlabelled"].get(k))
            w = is_prior_pick(k[0], k[1], rows["swapped"].get(k))
            trp[("both_prior" if u and w else
                 "unlabelled_only_prior" if u else
                 "swapped_only_prior" if w else "neither_prior")] += 1
        s["transitions_prior_pick"] = {t: trp[t] for t in
                                       ("both_prior", "unlabelled_only_prior",
                                        "swapped_only_prior", "neither_prior")}
        entry["subsets"][name] = s
    paired[m] = entry

# ---------- occurrence counts in rendered unlabelled text ----------
def boundary_count(value, norm_text):
    v = norm(value)
    if len(v) < 2:
        return 0
    return len(re.findall(r"(?<![0-9-])" + re.escape(v) + r"(?![0-9])",
                          norm_text))

occ_rows = []  # one per eligible (doc, field) in first 170
for d in docs:
    text_unlab, _ = fu.unlabel(d["text"])
    nt = norm(text_unlab)
    for field, gv in gold[d["doc_id"]].items():
        if not eligible(d["doc_id"], field):
            continue
        cv = competing[(d["doc_id"], field)]
        occ_rows.append({
            "doc": d["doc_id"], "key": field, "group": FIELD_GROUP[field],
            "gold_current": gv, "competing_prior": cv,
            "n_current": nt.count(norm(gv)) if len(norm(gv)) >= 2 else 0,
            "n_prior": nt.count(norm(cv)) if len(norm(cv)) >= 2 else 0,
            "n_current_boundary": boundary_count(gv, nt),
            "n_prior_boundary": boundary_count(cv, nt),
        })

def occ_summary(rows, cur="n_current", pri="n_prior"):
    n = len(rows)
    if not n:
        return {"n": 0}
    more = sum(r[cur] > r[pri] for r in rows)
    equal = sum(r[cur] == r[pri] for r in rows)
    less = sum(r[cur] < r[pri] for r in rows)
    return {
        "n": n,
        "mean_current": round(statistics.mean(r[cur] for r in rows), 4),
        "mean_prior": round(statistics.mean(r[pri] for r in rows), 4),
        "median_current": statistics.median(r[cur] for r in rows),
        "median_prior": statistics.median(r[pri] for r in rows),
        "mean_diff_current_minus_prior": round(
            statistics.mean(r[cur] - r[pri] for r in rows), 4),
        "pct_current_more_frequent": round(100 * more / n, 2),
        "pct_equal": round(100 * equal / n, 2),
        "pct_prior_more_frequent": round(100 * less / n, 2),
        "counts": {"current_more": more, "equal": equal, "prior_more": less},
    }

occurrence = {"eligible_fields_170": len(occ_rows),
              "overall": occ_summary(occ_rows),
              "overall_boundary_sensitivity": occ_summary(
                  occ_rows, "n_current_boundary", "n_prior_boundary"),
              "by_group": {}, "by_field": {}}
for g in ("part_I", "part_X_balance", "schedule_J"):
    gr = [r for r in occ_rows if r["group"] == g]
    occurrence["by_group"][g] = occ_summary(gr)
    occurrence["by_group"][g]["boundary"] = occ_summary(
        gr, "n_current_boundary", "n_prior_boundary")
for f in sorted({r["key"] for r in occ_rows}):
    occurrence["by_field"][f] = occ_summary(
        [r for r in occ_rows if r["key"] == f])

# Does the frequency cue line up with unlabelled/swapped correctness?
occ_by_key = {(r["doc"], r["key"]): r for r in occ_rows}
freq_vs_exact = {}
for m in MODELS:
    freq_vs_exact[m] = {}
    for cond in ("unlabelled", "swapped"):
        rows = load_rows(f"results/form990_{cond}_{m}_2026-12-15.jsonl")
        buckets = {}
        for name, pred in (("current_more_frequent",
                            lambda r: r["n_current"] > r["n_prior"]),
                           ("equal", lambda r: r["n_current"] == r["n_prior"]),
                           ("prior_more_frequent",
                            lambda r: r["n_current"] < r["n_prior"])):
            ks = [k for k, r in occ_by_key.items() if pred(r)]
            tp = sum(is_exact(k[0], k[1], rows.get(k)) for k in ks)
            buckets[name] = {"n": len(ks), "exact_tp": tp,
                             "exact": rate(tp, len(ks))}
        freq_vs_exact[m][cond] = buckets

# ---------- Flash 0.998 vs 0.999 reconciliation ----------
def exact_rate(path, n, conflicting_only):
    rows = load_rows(path, n)
    keys = [(d["doc_id"], k) for d in all_docs[:n] for k in gold[d["doc_id"]]
            if not conflicting_only or distinct[d["doc_id"]][k] == 2]
    tp = sum(is_exact(k[0], k[1], rows.get(k)) for k in keys)
    return {"tp": tp, "gold": len(keys), "attempted": len(rows),
            "exact": rate(tp, len(keys)),
            "exact_3dp": round(tp / len(keys), 3) if keys else None}

flash = {}
for cond, path in (("labelled", LABELLED["flash"]),
                   ("unlabelled", "results/form990_unlabelled_flash_2026-12-15.jsonl"),
                   ("swapped", "results/form990_swapped_flash_2026-12-15.jsonl")):
    for n in (170, 200):
        if cond == "swapped" and n == 200:
            continue  # swapped leg ran first 170 only
        flash[f"{cond}_{n}"] = {
            "all": exact_rate(path, n, False),
            "conflicting": exact_rate(path, n, True)}

def flash_errors(path, lo, hi, conflicting_only=True):
    rows = load_rows(path, hi)
    errs = []
    for d in all_docs[lo:hi]:
        for k, gv in gold[d["doc_id"]].items():
            if conflicting_only and distinct[d["doc_id"]][k] != 2:
                continue
            r = rows.get((d["doc_id"], k))
            if not is_exact(d["doc_id"], k, r):
                errs.append({"doc": d["doc_id"], "key": k,
                             "group": FIELD_GROUP[k], "gold": gv,
                             "competing": competing.get((d["doc_id"], k)),
                             "pred": None if r is None else r["pred"]})
    return errs

flash["unlabelled_conflicting_errors_first170"] = flash_errors(
    "results/form990_unlabelled_flash_2026-12-15.jsonl", 0, 170)
flash["unlabelled_conflicting_errors_last30"] = flash_errors(
    "results/form990_unlabelled_flash_2026-12-15.jsonl", 170, 200)
flash["labelled_conflicting_errors_first170"] = flash_errors(
    LABELLED["flash"], 0, 170)
flash["labelled_conflicting_errors_last30"] = flash_errors(
    LABELLED["flash"], 170, 200)
flash["swapped_conflicting_errors_170"] = flash_errors(
    "results/form990_swapped_flash_2026-12-15.jsonl", 0, 170)

# Prior-pick clustering by doc (doc-level mode vs per-field coin flip)
clustering = {}
for m in MODELS:
    clustering[m] = {}
    for cond in ("unlabelled", "swapped"):
        rows = load_rows(f"results/form990_{cond}_{m}_2026-12-15.jsonl")
        per_doc = Counter(k[0] for k in occ_by_key
                          if is_prior_pick(k[0], k[1], rows.get(k)))
        clustering[m][cond] = {
            "prior_picks": sum(per_doc.values()),
            "docs_with_prior_pick": len(per_doc),
            "max_picks_one_doc": max(per_doc.values(), default=0),
            "docs_with_ge3_prior_picks": sum(v >= 3 for v in per_doc.values()),
            "picks_in_ge3_docs": sum(v for v in per_doc.values() if v >= 3),
        }

out = {
    "meta": {
        "date": "2026-12-16", "offline": True, "cost_usd": 0,
        "task": "W4 Form 990 paired unlabelled vs swapped, same 170 filings",
        "docs": "form990-0..169 (first 170 of data/form990/docs.jsonl)",
        "models": MODELS,
        "groups": GROUPS,
        "group_mapping_source": "prepare_form990.py LABELS/build_gold; "
            "part_I=Part I lines 8/9/12/18 CY vs PY; part_X_balance="
            "Part I 20-22 from Part X 16/26/32 EOY vs BOY; schedule_J="
            "Part VII top-officer reportable vs Schedule J max total; "
            "other=no competing value (distinct=1)",
        "prior_pick": "pred == competing (prior/beginning, or Schedule J "
            "total) value under norm(); denominator = eligible fields "
            "(competing present and != gold). Dec 15 analyses excluded "
            "Schedule J from prior-pick eligibility (997); here eligible "
            "= 1044 incl. 47 Schedule J.",
        "exact": "norm(pred)==norm(gold); attempted==gold checked per "
            "subset, so exact == Dec 15 F1",
        "stored_correct_flag_mismatches_170": flag_mismatches,
        "competing_reconstruction_validated": "distinct flag reproduced "
            "for every gold field on all 200 docs (incl. Schedule J max)",
        "occurrence_method": "norm() substring count in rendered "
            "unlabelled text (unlabel() applied); boundary sensitivity "
            "also reported",
        "swapped_scope_note": "swap_pairs swaps every adjacent "
            "prior/current and beginning/end pair in the whole text; "
            "Schedule J and other gold fields have no such pair, so "
            "they are negative controls",
    },
    "paired_170": paired,
    "occurrence_unlabelled_170": occurrence,
    "frequency_vs_exact_eligible": freq_vs_exact,
    "prior_pick_doc_clustering": clustering,
    "flash_reconciliation": flash,
}
with open("results/review_form990_paired_2026-12-16.json", "w") as fh:
    json.dump(out, fh, indent=1)

# ---------- print ----------
print(f"gold fields 170 docs: {len(all_keys)}  conflicting: "
      f"{len(subsets['conflicting'])}  prior-eligible: {len(occ_rows)}")
for name in ("all", "conflicting", "part_I", "part_X_balance",
             "schedule_J", "other"):
    print(f"\n== {name} (gold={len(subsets[name])}) ==")
    for m in MODELS:
        s = paired[m]["subsets"][name]
        u, w, t = s["unlabelled"], s["swapped"], s["transitions_exact"]
        print(f"{m:6s} exact unlab {u['exact']:.4f} ({u['exact_tp']}/{s['gold']}) "
              f"swap {w['exact']:.4f} ({w['exact_tp']}/{s['gold']}) "
              f"d={s['delta_exact_swapped_minus_unlabelled']:+.4f} | "
              f"prior-pick unlab {u['prior_picks']}/{s['prior_eligible']} "
              f"swap {w['prior_picks']}/{s['prior_eligible']} | "
              f"trans both{t['both_correct']} uOnly{t['unlabelled_only']} "
              f"sOnly{t['swapped_only']} neither{t['neither']} "
              f"McNemar p={s['mcnemar_exact_p'] if s['mcnemar_exact_p'] is None else format(s['mcnemar_exact_p'], '.3g')}")
print("\n== occurrence (eligible, unlabelled text) ==")
for name, s in [("overall", occurrence["overall"])] + \
               [(g, occurrence["by_group"][g]) for g in
                ("part_I", "part_X_balance", "schedule_J")]:
    print(f"{name:15s} n={s['n']} mean cur {s['mean_current']} prior "
          f"{s['mean_prior']} diff {s['mean_diff_current_minus_prior']} "
          f"med {s['median_current']}/{s['median_prior']} "
          f"curMore {s['pct_current_more_frequent']}% eq {s['pct_equal']}% "
          f"priorMore {s['pct_prior_more_frequent']}%")
b = occurrence["overall_boundary_sensitivity"]
print(f"boundary sens.  n={b['n']} mean cur {b['mean_current']} prior "
      f"{b['mean_prior']} curMore {b['pct_current_more_frequent']}% "
      f"eq {b['pct_equal']}% priorMore {b['pct_prior_more_frequent']}%")
print("\n== Flash reconciliation (exact, 3dp) ==")
for cond in ("labelled_170", "labelled_200", "unlabelled_170",
             "unlabelled_200", "swapped_170"):
    f = flash[cond]
    print(f"{cond:15s} all {f['all']['tp']}/{f['all']['gold']}="
          f"{f['all']['exact_3dp']}  conflicting "
          f"{f['conflicting']['tp']}/{f['conflicting']['gold']}="
          f"{f['conflicting']['exact_3dp']}")
print("flash unlab conf errors first170:",
      flash["unlabelled_conflicting_errors_first170"])
print("flash unlab conf errors last30:",
      flash["unlabelled_conflicting_errors_last30"])
print("\nwrote results/review_form990_paired_2026-12-16.json")
