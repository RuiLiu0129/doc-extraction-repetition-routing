#!/usr/bin/env python3
"""Offline batch analyses for Paper 3 (2026-12-16). $0, no API, no tex edits.

Tasks:
 1. Boundary stability across the 3 CUAD cheap runs (10-label schema/full-text
    seed1=main, seed2, seed3): exact-string agreement, multi vs single.
 2. Flash Form 990 swapped Part X score + inspection of rendered Form 990
    text for non-frequency cues (Part I detail corroboration, Part X detail
    groups, Part XI reconciliation arithmetic).
 3. LLM scores on the same 48 fields as the CUAD-trained RoBERTa run.
 4. Few-shot label-standardised single + gap bootstrap CIs (method identical
    to dec16_expensive_standardised_2026-12-16.py).
 5. Merge overshoot offsets vs 200-char merged gold (clean367, cheap-4).
 6. Calibration + STP excluding Parties + Effective Date (CUAD 10-label
    7 models primary; 41-label cheap-4 secondary).
 7. List-of-spans character-coverage P/R (doc-offset primary;
    norm-containment secondary, mirroring review_extent_2026-12-15.py).
 8. Holm correction for neutral-probe Haiku (+ all cheap-4); official-overlap
    GLMM odds-ratio CI from stored coefficients.
 9. Span-level official micro-F1, multi vs overall, verified against
    results/review_official_2026-12-16.json.

Writes results/dec16_offline_analyses_batch_2026-12-16.json and .md
Run: .venv/bin/python src/dec16_offline_analyses_batch_2026-12-16.py
"""
import glob, importlib.util, json, math, os, random, re, statistics, sys
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE); sys.path.insert(0, os.path.join(BASE, "src"))
spec = importlib.util.spec_from_file_location("ab", "src/run_legAB_2026-12-15.py")
ab = importlib.util.module_from_spec(spec); spec.loader.exec_module(ab)
from step1_multipage_smoke import norm, stratum, count_occurrences, CUAD_SHORT_LABELS

def r4(x): return round(float(x), 4) if x is not None else None
def _load(name, path):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
fu = _load("fu", "src/run_form990_unlabelled_2026-12-15.py")      # unlabel()
ls = _load("ls", "src/run_listspans_form990_2026-12-15.py")      # swap_pairs()

# ---------------- CUAD gold / strata / spans ----------------
docs = ab.load_all(); gold, strat, allans, doctext = {}, {}, {}, {}
for d in docs:
    doctext[d["doc_id"]] = d["text"]
    for lab, val in d["gold"]:
        k = (d["doc_id"], lab); gold[k] = val
        allans[k] = d["all_answers"].get(lab, [val])
        strat[k] = stratum(count_occurrences(val, d["text"]),
                           len({norm(v) for v in allans[k]}), len(allans[k]))
raw = json.load(open("data/test.json")); spans_pos = {}
for i, entry in enumerate(raw["data"]):
    ctx = entry["paragraphs"][0]["context"]
    assert ctx == doctext[f"cuad-test-{i}"]
    for qa in entry["paragraphs"][0]["qas"]:
        m = re.search(r'related to "([^"]+)"', qa["question"])
        if not m or not qa.get("answers"): continue
        lst = []
        for a in qa["answers"]:
            s = a["answer_start"]; assert ctx[s:s+len(a["text"])] == a["text"]
            lst.append((s, a["text"]))
        spans_pos[(f"cuad-test-{i}", m.group(1))] = lst
assert set(spans_pos) == set(gold)

def distinct_spans(k):
    best = {}
    for s, t in spans_pos[k]:
        n = norm(t)
        if n not in best or s < best[n][0]: best[n] = (s, t)
    return sorted(best.values())

def paper_tokset(s): return set(re.findall(r"[a-z0-9]+", str(s).lower()))
def paper_jac(a, b):
    A, B = paper_tokset(a), paper_tokset(b)
    return len(A & B) / len(A | B) if A and B else 0.0
def official_jac(gt, pred):
    gt, pred = str(gt), str(pred)
    for token in [".", ",", ";", ":"]:
        gt = gt.replace(token, ""); pred = pred.replace(token, "")
    gt, pred = gt.lower().replace("/", " "), pred.lower().replace("/", " ")
    gw, pw = set(gt.split(" ")), set(pred.split(" "))
    return len(gw & pw) / len(gw | pw)
def official_match(ans, pred, label):
    return official_jac(ans, pred) >= 0.5 or (label == "Parties" and str(ans) in str(pred))

CHEAP = ["qwen", "mini", "flash", "haiku"]
PREFIX = {"qwen": "openrouter_qwen_qwen3-235b-a22b-2507",
          "mini": "openrouter_openai_gpt-5-mini",
          "flash": "openrouter_google_gemini-3-flash-preview",
          "haiku": "openrouter_anthropic_claude-haiku-4.5",
          "sonnet": "openrouter_anthropic_claude-sonnet-4.5",
          "gpt5": "openrouter_openai_gpt-5",
          "gemini": "openrouter_google_gemini-3.1-pro-preview"}
def load_first(paths):
    rows = {}
    for fn in paths:
        for line in open(fn):
            if line.strip():
                r = json.loads(line); rows.setdefault((r["doc"], r["key"]), r)
    return rows
def pred_of(pred, k):
    r = pred.get(k)
    if r is None or not str(r.get("pred", "")).strip(): return None
    return str(r["pred"])

allk = list(gold)
k10 = [k for k in allk if k[1] in CUAD_SHORT_LABELS]
clean367 = [k for k in allk if strat[k] == "repeated-conflicting"
            and k[1] not in ("Parties", "Effective Date")]
clean_labels = sorted({k[1] for k in clean367})
single_same = [k for k in allk if strat[k] == "single" and k[1] in clean_labels]
multi_by_lab = {lab: [k for k in clean367 if k[1] == lab] for lab in clean_labels}
single_by_lab = {lab: [k for k in allk if strat[k] == "single" and k[1] == lab]
                 for lab in clean_labels}
both_labels = [lab for lab in clean_labels if single_by_lab[lab]]
multi_both = [k for lab in both_labels for k in multi_by_lab[lab]]
single_both = [k for lab in both_labels for k in single_by_lab[lab]]
assert (len(allk), len(k10), len(clean367), len(multi_both), len(single_both)) == \
       (1244, 605, 367, 366, 507)

predA = {m: load_first(sorted(glob.glob(f"results/legA_fulllabel_{m}*.jsonl"))) for m in CHEAP}
pred10 = {m: load_first([f"results/{PREFIX[m]}_test102_fulltext_schema.jsonl"]) for m in PREFIX}
pred_few = {m: load_first(sorted(glob.glob(f"results/dec16_fewshot_{m}*.jsonl"))) for m in CHEAP}
pred_exp41 = {m: load_first(sorted(glob.glob(f"results/dec16_cuad41_{m}*.jsonl")))
              for m in ("sonnet", "gpt5", "geminipro")}

out = {"meta": {"date": "2026-12-16", "api_calls": 0, "cost_usd": 0,
                "script": "src/dec16_offline_analyses_batch_2026-12-16.py",
                "subset_sizes": {"all41": len(allk), "k10": len(k10),
                                 "clean367": len(clean367), "multi_both366": len(multi_both),
                                 "single_both507": len(single_both)}}}
md = ["# Paper 3 offline batch analyses — 2026-12-16", "",
      "Offline only ($0, no API, no tex edits). Script: "
      "`src/dec16_offline_analyses_batch_2026-12-16.py`; numbers: "
      "`results/dec16_offline_analyses_batch_2026-12-16.json`.", ""]

# ================= 1. boundary stability across 3 cheap runs =================
SUB1 = {"overall_10label": k10,
        "single": [k for k in k10 if strat[k] == "single"],
        "identical": [k for k in k10 if strat[k] == "repeated-identical"],
        "multi_all156": [k for k in k10 if strat[k] == "repeated-conflicting"],
        "multi_excl_parties55": [k for k in k10 if strat[k] == "repeated-conflicting"
                                 and k[1] != "Parties"],
        "clean41": [k for k in k10 if strat[k] == "repeated-conflicting"
                    and k[1] not in ("Parties", "Effective Date")],
        "parties_multi101": [k for k in k10 if strat[k] == "repeated-conflicting"
                             and k[1] == "Parties"]}
def agree_stats(triples, keys):
    """triples: list of 3 pred dicts (per model) or pooled list of (preds3,k)."""
    n = len(keys); att = [0, 0, 0]; all3 = raw_id = norm_id = 0
    pair_num = pair_den = 0; jac_sum = jac_n = 0
    incl_missing_id = 0
    for preds, k in triples:
        ps = [pred_of(p, k) for p in preds]
        for i, p in enumerate(ps): att[i] += p is not None
        incl_missing_id += len({p or "" for p in ps}) == 1
        if all(p is not None for p in ps):
            all3 += 1; raw_id += len(set(ps)) == 1
            norm_id += len({norm(p) for p in ps}) == 1
        for i, j in ((0, 1), (0, 2), (1, 2)):
            if ps[i] is not None and ps[j] is not None:
                pair_den += 1; pair_num += ps[i] == ps[j]
                jac_sum += paper_jac(ps[i], ps[j]); jac_n += 1
    return {"n_fields": n, "attempted_per_run": att, "all3_attempted": all3,
            "all3_raw_identical": raw_id,
            "all3_raw_identical_rate_of_all3_attempted": r4(raw_id / all3) if all3 else None,
            "all3_norm_identical_rate_of_all3_attempted": r4(norm_id / all3) if all3 else None,
            "all3_identical_incl_missing_as_empty_rate_of_fields": r4(incl_missing_id / n),
            "pairwise_raw_agreement": r4(pair_num / pair_den) if pair_den else None,
            "pairwise_pairs": pair_den,
            "mean_pairwise_token_jaccard": r4(jac_sum / jac_n) if jac_n else None}
sec1 = {"definition": "3 CUAD cheap runs = 10-label schema/full-text seed1 (main "
        "*_test102_fulltext_schema.jsonl), seed2, seed3 (cheap-4 only; expensive "
        "tier has one run). Exact-string (raw pred) agreement = identical span "
        "boundaries + wording. Primary denominator: fields attempted in all 3 "
        "runs. Missing/empty also reported as its own category.",
        "files": {}, "models": {}, "pooled_cheap4": {}}
for m in CHEAP:
    files = [f"results/{PREFIX[m]}_test102_fulltext_schema{s}.jsonl"
             for s in ("", "_seed2", "_seed3")]
    sec1["files"][m] = files
    preds = [load_first([f]) for f in files]
    sec1["models"][m] = {name: agree_stats([(preds, k) for k in keys], keys)
                         for name, keys in SUB1.items()}
for name, keys in SUB1.items():
    triples = []
    for m in CHEAP:
        preds = [load_first([f]) for f in sec1["files"][m]]
        triples += [(preds, k) for k in keys]
    sec1["pooled_cheap4"][name] = agree_stats(triples, keys * 4)
out["1_boundary_stability_3runs"] = sec1
md += ["## 1. Boundary stability across 3 CUAD cheap runs (10-label, seed1/2/3)", "",
       "Exact raw-string agreement among fields attempted in all 3 runs "
       "(identical boundaries+wording).", "",
       "| model | subset | n | all-3 attempted | all-3 identical | rate | pairwise agree | mean pair Jac |",
       "|---|---|---|---|---|---|---|---|"]
for m in CHEAP + ["pooled_cheap4"]:
    src = sec1["models"][m] if m != "pooled_cheap4" else sec1["pooled_cheap4"]
    for name in ("clean41", "multi_all156", "single", "identical", "overall_10label"):
        e = src[name]
        md.append(f"| {m} | {name} | {e['n_fields']} | {e['all3_attempted']} | "
                  f"{e['all3_raw_identical']} | {e['all3_raw_identical_rate_of_all3_attempted']} | "
                  f"{e['pairwise_raw_agreement']} | {e['mean_pairwise_token_jaccard']} |")
md.append("")

# ================= 2. Flash swapped Part X + Form 990 cues =================
fdocs = [json.loads(l) for l in open("data/form990/docs.jsonl")]
fgold = {d["doc_id"]: dict(d["gold"]) for d in fdocs}
COMPETING_LABEL = {
    "contributions_and_grants_current_year": "8 Contributions and grants (Part VIII, line 1h) prior year",
    "program_service_revenue_current_year": "9 Program service revenue (Part VIII, line 2g) prior year",
    "total_revenue_current_year": "12 Total revenue (add lines 8 through 11) prior year",
    "total_expenses_current_year": "18 Total expenses (add lines 13-17) prior year",
    "total_assets_end_of_year": "20 Total assets (Part X, line 16) beginning of year",
    "total_liabilities_end_of_year": "21 Total liabilities (Part X, line 26) beginning of year",
    "net_assets_end_of_year": "22 Net assets or fund balances (Part X, line 32) beginning of year"}
GROUPS = {"part_I": ["contributions_and_grants_current_year",
                     "program_service_revenue_current_year",
                     "total_revenue_current_year", "total_expenses_current_year"],
          "part_X_balance": ["total_assets_end_of_year", "total_liabilities_end_of_year",
                             "net_assets_end_of_year"],
          "schedule_J": ["top_officer_reportable_compensation"],
          "other": ["organization_name", "ein", "tax_period_end",
                    "total_fundraising_expenses", "employee_count"]}
def line_map(text):
    lines = {}
    for line in text.split("\n"):
        if ": " in line:
            k, v = line.split(": ", 1); lines.setdefault(k, []).append(v)
    return lines
competing = {}
for d in fdocs:
    lm = line_map(d["text"])
    for field, label in COMPETING_LABEL.items():
        if label in lm: competing[(d["doc_id"], field)] = lm[label][0]
def f990_score(pred, fields, ndocs):
    tp = att = g = picks = elig = 0
    for d in fdocs[:ndocs]:
        for f in fields:
            if f not in fgold[d["doc_id"]]: continue
            g += 1; r = pred.get((d["doc_id"], f))
            if r is None or not str(r.get("pred", "")).strip(): continue
            att += 1; tp += norm(r["pred"]) == norm(fgold[d["doc_id"]][f])
            cv = competing.get((d["doc_id"], f))
            if cv is not None and norm(cv) != norm(fgold[d["doc_id"]][f]):
                elig += 1; picks += norm(r["pred"]) == norm(cv)
    return {"tp": tp, "attempted": att, "gold": g,
            "exact_rate": r4(tp / g) if g else None,
            "f1": r4(2 * tp / (att + g)) if att + g else None,
            "competing_picks": picks, "competing_eligible": elig,
            "competing_pick_rate": r4(picks / elig) if elig else None}
flash_swapped = load_first(["results/form990_swapped_flash_2026-12-15.jsonl"])
flash_swapped_glob = load_first(sorted(glob.glob("results/form990_swapped_flash*_2026-12-15.jsonl")))
flash_unlab = load_first(["results/form990_unlabelled_flash_2026-12-15.jsonl"])
flash_lab = load_first([f"results/{PREFIX['flash']}_form990_fulltext_schema.jsonl"])
sec2 = {"definition": "Part X = balance-sheet EOY fields (Part I lines 20-22, "
        "sourced from Part X lines 16/26/32): total assets/liabilities/net "
        "assets end-of-year. Exact = norm(pred)==norm(gold).",
        "flash_swapped_files": sorted(glob.glob("results/form990_swapped_flash*_2026-12-15.jsonl")),
        "flash_swapped_main_vs_shard_glob_identical_preds":
            all(pred_of(flash_swapped, k) == pred_of(flash_swapped_glob, k)
                for k in flash_swapped),
        "flash": {}}
for cond, pred in (("labelled", flash_lab), ("unlabelled", flash_unlab),
                   ("swapped", flash_swapped)):
    sec2["flash"][cond] = {}
    for ndocs in (170, 200):
        sec2["flash"][cond][f"n{ndocs}"] = {
            grp: f990_score(pred, fields, ndocs) for grp, fields in GROUPS.items()}
        sec2["flash"][cond][f"n{ndocs}"]["all13"] = f990_score(
            pred, [f for fs in GROUPS.values() for f in fs], ndocs)
        sec2["flash"][cond][f"n{ndocs}"]["per_field_partX"] = {
            f: f990_score(pred, [f], ndocs) for f in GROUPS["part_X_balance"]}
# cue inspection on rendered text (data/form990/docs.jsonl; no raw XML on disk)
def num(v):
    try: return int(str(v).replace(",", "").strip())
    except ValueError: return None
CUE_LABELS = {
    "contributions_and_grants_current_year": ["Total Contributions"],
    "program_service_revenue_current_year": ["Total Program Service Revenue"],
    "total_revenue_current_year": ["Gross Receipts", "Total Revenue Column",
                                   "Total Revenue Per Form990"],
    "total_expenses_current_year": ["Total Expenses Per Form990"],
    "total_assets_end_of_year": [], "total_liabilities_end_of_year": [],
    "net_assets_end_of_year": []}
cue = {}
for field in COMPETING_LABEL:
    n_elig = gold_lines = comp_lines = gold_more = equal_ct = 0
    cue_present = cue_identifies = 0; label_counter = Counter()
    for d in fdocs:
        if field not in fgold[d["doc_id"]]: continue
        gv, cv = fgold[d["doc_id"]][field], competing.get((d["doc_id"], field))
        if cv is None or norm(cv) == norm(gv): continue
        n_elig += 1
        # line-value equality counts in the rendered (labelled) text; values and
        # counts are unchanged by unlabelling/swapping, only labels/order change
        gl = cl = 0; grp = None
        for line in d["text"].split("\n"):
            if line.startswith("["): grp = line
            if ": " not in line: continue
            lab, val = line.split(": ", 1)
            if norm(val) == norm(gv):
                gl += 1; label_counter[f"{grp} {lab}" if lab in
                        ("beginning of year", "end of year") else lab] += 1
            elif norm(val) == norm(cv):
                cl += 1
        gold_lines += gl; comp_lines += cl
        gold_more += gl > cl; equal_ct += gl == cl
        lm = line_map(d["text"]); hit = ident = False
        for clab in CUE_LABELS[field]:
            for v in lm.get(clab, []):
                hit = True
                if norm(v) == norm(gv): ident = True
        cue_present += hit; cue_identifies += ident
    cue[field] = {"eligible_docs_competing_differs": n_elig,
                  "mean_lines_value_equals_gold": r4(gold_lines / n_elig),
                  "mean_lines_value_equals_competing": r4(comp_lines / n_elig),
                  "docs_gold_value_more_frequent": gold_more,
                  "docs_equal_frequency": equal_ct,
                  "docs_gold_more_frequent_rate": r4(gold_more / n_elig),
                  "singleton_cue_labels_checked": CUE_LABELS[field],
                  "docs_singleton_cue_present": cue_present,
                  "docs_singleton_cue_equals_gold": cue_identifies,
                  "top_labels_on_gold_value_lines": label_counter.most_common(8)}
# arithmetic identities available in rendered text
ident = Counter(); ident_n = Counter()
for d in fdocs:
    lm = line_map(d["text"]); g = fgold[d["doc_id"]]
    def first(label):
        v = lm.get(label, [None])[0]; return num(v) if v is not None else None
    boy = {f: num(competing.get((d["doc_id"], f), "")) for f in GROUPS["part_X_balance"]}
    eoy = {f: num(g.get(f, "")) for f in GROUPS["part_X_balance"]}
    if None not in eoy.values():
        ident_n["assets_eoy=liab_eoy+net_eoy"] += 1
        ident["assets_eoy=liab_eoy+net_eoy"] += \
            eoy["total_assets_end_of_year"] == eoy["total_liabilities_end_of_year"] + eoy["net_assets_end_of_year"]
    if boy["total_assets_end_of_year"] is not None and boy["net_assets_end_of_year"] is not None:
        liab_boy = boy["total_liabilities_end_of_year"] or 0
        ident_n["assets_boy=liab_boy+net_boy(liab missing=0)"] += 1
        ident["assets_boy=liab_boy+net_boy(liab missing=0)"] += \
            boy["total_assets_end_of_year"] == liab_boy + boy["net_assets_end_of_year"]
    recon = first("Reconcilation Revenue Expnss")
    if recon is not None and num(g.get("total_revenue_current_year", "")) is not None \
            and num(g.get("total_expenses_current_year", "")) is not None:
        ident_n["recon=rev_cy-exp_cy"] += 1
        ident["recon=rev_cy-exp_cy"] += recon == \
            num(g["total_revenue_current_year"]) - num(g["total_expenses_current_year"])
    if recon is not None and boy["net_assets_end_of_year"] is not None \
            and eoy["net_assets_end_of_year"] is not None:
        extra = sum(first(l) or 0 for l in
                    ("Net Unrlzd Gains Losses Invst", "Donated Services And Use Fclts",
                     "Donated Services Use Fclts", "Investment Expenses Not Incld",
                     "Prior Period Adjustments", "Other Changes In Net Assets"))
        # Part XI: EOY = BOY + recon + unrealised + donated - investment exp
        #          + prior-period + other changes (signs as printed vary);
        # test both investment-expense signs
        base = boy["net_assets_end_of_year"] + recon + \
            (first("Net Unrlzd Gains Losses Invst") or 0) + \
            (first("Donated Services And Use Fclts") or 0) + \
            (first("Donated Services Use Fclts") or 0) + \
            (first("Prior Period Adjustments") or 0) + \
            (first("Other Changes In Net Assets") or 0)
        inv = first("Investment Expenses Not Incld") or 0
        ident_n["net_eoy=net_boy+PartXI_lines"] += 1
        ident["net_eoy=net_boy+PartXI_lines"] += \
            eoy["net_assets_end_of_year"] in (base - inv, base + inv)
    # swap coverage: adjacent pairs swapped in this doc
    _, nswap = ls.swap_pairs(d["text"])
    ident_n["docs"] += 1; ident["adjacent_pairs_swapped_total"] += nswap
sec2["cue_inspection"] = {
    "data_files": {"rendered_text_and_gold": "data/form990/docs.jsonl (200 docs)",
                   "manifest": "data/form990/manifest.json",
                   "candidates": "data/form990/candidates.json (EIN/object_id pool only)",
                   "raw_xml_on_disk": False,
                   "note": "No IRS XML files are stored locally; text was rendered "
                           "from XML by src/prepare_form990.py (humanised element "
                           "names, XML order, no Part VIII/IX/X/XI headings except "
                           "'Part I Summary' header + schedule titles)."},
    "per_field_frequency_and_singleton_cues": cue,
    "arithmetic_identities_in_rendered_text": {
        k: {"holds": ident[k], "n_checked": ident_n[k],
            "rate": r4(ident[k] / ident_n[k]) if ident_n[k] else None}
        for k in ident_n if k != "docs"},
    "adjacent_pairs_swapped_per_doc_mean": r4(ident["adjacent_pairs_swapped_total"] / ident_n["docs"]),
    "qualitative": [
        "Part XI has NO separate rendered lines repeating total revenue, total "
        "expenses, BOY or EOY net assets (those Part XI lines 1/2/4/10 are not "
        "distinct e-file XML elements). Rendered Part XI content is only "
        "'Reconcilation Revenue Expnss' (200/200 docs) plus, when present, "
        "'Net Unrlzd Gains Losses Invst', 'Other Changes In Net Assets', "
        "'Donated Services...', 'Prior Period Adjustments', 'Investment "
        "Expenses Not Incld'. The reconciliation cue is therefore arithmetic "
        "(net_EOY = net_BOY + recon + ...; recon = rev_CY - exp_CY), not a "
        "labelled repeat.",
        "Part X detail DOES repeat the balance-sheet totals under group headers "
        "[Total Assets] / [Total Liabilities] / [Total Net Assets Fund Balance] / "
        "[Tot Liab Net Assets Fund Balance], each with bare 'beginning of year:' / "
        "'end of year:' sublines (200/200 docs each). Unlabelling turns the "
        "sublines into 'Amount:' under the retained group header; swapping swaps "
        "these adjacent pairs too, consistently with Part I lines 20-22. So "
        "position is reversed everywhere, but group semantics + the identity "
        "assets = liabilities + net assets (both years) + Part XI arithmetic "
        "still identify EOY.",
        "Part I CY money fields are corroborated by current-year-only detail "
        "singletons that are NOT swapped (no adjacent PY/CY pair): 'Total "
        "Contributions' (Part VIII), 'Total Program Service Revenue' (Part VIII), "
        "'Total Revenue Column' totals + 'Gross Receipts' + Schedule D 'Total "
        "Revenue/Expenses Per Form990'. These identify the CY value semantically, "
        "beyond frequency/position.",
        "Frequency: for Part I CY fields the gold value is on more lines than "
        "the PY value in 95-99% of eligible docs (median 3 vs 2; means skewed "
        "by coincidental small-number matches). For Part X, gold and BOY "
        "values are equally frequent in most docs (assets 179/188 equal, net "
        "assets 173/188; median 3 vs 3), so frequency does NOT identify EOY "
        "there. Flash's swapped Part X robustness (510/528) therefore cannot "
        "be attributed to position or frequency; group-header semantics and "
        "arithmetic identities remain available in the swapped text."]}
out["2_flash_swapped_partX_and_form990_cues"] = sec2
fx = sec2["flash"]["swapped"]["n200"]["part_X_balance"]
fx170 = sec2["flash"]["swapped"]["n170"]["part_X_balance"]
md += ["## 2. Flash Form 990 swapped Part X + non-frequency cues", "",
       f"Flash swapped Part X (assets/liabilities/net assets EOY): "
       f"**{fx['tp']}/{fx['gold']} exact = {fx['exact_rate']}** (200 filings; "
       f"competing BOY picks {fx['competing_picks']}/{fx['competing_eligible']}); "
       f"170 filings: {fx170['tp']}/{fx170['gold']} = {fx170['exact_rate']}. "
       f"Unlabelled 200 Part X: {sec2['flash']['unlabelled']['n200']['part_X_balance']['tp']}/"
       f"{sec2['flash']['unlabelled']['n200']['part_X_balance']['gold']}; labelled 200: "
       f"{sec2['flash']['labelled']['n200']['part_X_balance']['tp']}/"
       f"{sec2['flash']['labelled']['n200']['part_X_balance']['gold']}.", "",
       "| field | eligible docs | mean lines = gold | mean lines = competing | gold more frequent | singleton cue = gold |",
       "|---|---|---|---|---|---|"]
for f, c in cue.items():
    md.append(f"| {f} | {c['eligible_docs_competing_differs']} | "
              f"{c['mean_lines_value_equals_gold']} | {c['mean_lines_value_equals_competing']} | "
              f"{c['docs_gold_value_more_frequent']} ({c['docs_gold_more_frequent_rate']}) | "
              f"{c['docs_singleton_cue_equals_gold']}/{c['docs_singleton_cue_present']} present |")
md += ["", "Arithmetic identities in rendered text: " +
       "; ".join(f"{k} {v['holds']}/{v['n_checked']} ({v['rate']})"
                 for k, v in sec2["cue_inspection"]["arithmetic_identities_in_rendered_text"].items()),
       ""] + [f"- {q}" for q in sec2["cue_inspection"]["qualitative"]] + [""]

# ================= 3. LLM scores on the 48 RoBERTa fields =================
rob_rows = [json.loads(l) for l in open("results/dec16_cuad_trained_roberta.jsonl") if l.strip()]
rob_keys = [(r["doc"], r["key"]) for r in rob_rows]
def rob_stratum(k):
    distinct = len({norm(v) for v in allans[k]})
    if distinct >= 2 and k[1] not in ("Parties", "Effective Date"): return "multi_clean"
    return "single" if distinct == 1 else "multi_excluded_label"
rob_sub = {"all48": rob_keys,
           "multi24": [k for k in rob_keys if rob_stratum(k) == "multi_clean"],
           "single24": [k for k in rob_keys if rob_stratum(k) == "single"]}
def score_fields(pred, keys):
    att = tp_set = tp_first = tp_off = tp_paper = 0
    for k in keys:
        p = pred_of(pred, k)
        if p is None: continue
        att += 1
        tp_set += any(norm(p) == norm(c) for c in allans[k])
        tp_first += norm(p) == norm(gold[k])
        tp_off += any(official_match(c, p, k[1]) for c in allans[k])
        tp_paper += any(paper_jac(p, c) >= 0.5 for c in allans[k])
    g = len(keys)
    f = lambda tp: r4(2 * tp / (att + g)) if att + g else 0.0
    return {"n_gold": g, "attempted": att,
            "set_exact_tp": tp_set, "set_exact_f1": f(tp_set),
            "first_exact_tp": tp_first, "first_exact_f1": f(tp_first),
            "official_jac_tp": tp_off, "official_jac_f1": f(tp_off),
            "paper_jac_tp": tp_paper, "paper_jac_f1": f(tp_paper)}
sec3 = {"definition": "Same 48 doc-labels as results/dec16_cuad_trained_roberta.jsonl "
        "(24 multi_clean + 24 single, 5 labels). LLM preds from 41-label runs "
        "(legA zero-shot cheap, dec16 few-shot cheap, dec16 cuad41 expensive); "
        "10-label main run added for cheap/expensive context. F1=2tp/(att+gold).",
        "roberta_fields_by_label_stratum": dict(Counter(
            f"{k[1]}|{rob_stratum(k)}" for k in rob_keys)),
        "models": {}}
rob_pred = {(r["doc"], r["key"]): r for r in rob_rows}
sec3["models"]["roberta_trained"] = {n: score_fields(rob_pred, ks) for n, ks in rob_sub.items()}
for m in CHEAP:
    sec3["models"][f"zeroshot41_{m}"] = {n: score_fields(predA[m], ks) for n, ks in rob_sub.items()}
    sec3["models"][f"fewshot41_{m}"] = {n: score_fields(pred_few[m], ks) for n, ks in rob_sub.items()}
    sec3["models"][f"main10_{m}"] = {n: score_fields(pred10[m], ks) for n, ks in rob_sub.items()}
for m in ("sonnet", "gpt5", "geminipro"):
    sec3["models"][f"expensive41_{m}"] = {n: score_fields(pred_exp41[m], ks)
                                          for n, ks in rob_sub.items()}
for m in ("sonnet", "gpt5", "gemini"):
    sec3["models"][f"main10_{m}"] = {n: score_fields(pred10[m], ks) for n, ks in rob_sub.items()}
rob_ref = json.load(open("results/dec16_cuad_trained_roberta_analysis.json"))["forced_span"]
sec3["roberta_verification_vs_stored"] = {
    "stored_multi_set_exact_f1": rob_ref["multi_clean"]["set_exact"]["f1"],
    "recomputed_multi_set_exact_f1": sec3["models"]["roberta_trained"]["multi24"]["set_exact_f1"],
    "stored_single_set_exact_f1": rob_ref["single"]["set_exact"]["f1"],
    "recomputed_single_set_exact_f1": sec3["models"]["roberta_trained"]["single24"]["set_exact_f1"]}
out["3_llm_on_roberta48"] = sec3
md += ["## 3. LLM scores on the same 48 RoBERTa fields (24 multi + 24 single)", "",
       "| model | multi set-exact F1 (tp/att) | single set-exact F1 (tp/att) | all48 set F1 | multi official-Jac F1 | single official-Jac F1 |",
       "|---|---|---|---|---|---|"]
for m, e in sec3["models"].items():
    md.append(f"| {m} | {e['multi24']['set_exact_f1']} ({e['multi24']['set_exact_tp']}/{e['multi24']['attempted']}) | "
              f"{e['single24']['set_exact_f1']} ({e['single24']['set_exact_tp']}/{e['single24']['attempted']}) | "
              f"{e['all48']['set_exact_f1']} | {e['multi24']['official_jac_f1']} | {e['single24']['official_jac_f1']} |")
md.append("")

# ================= 4. few-shot label-standardised single + gap CIs =================
MATCHERS = {"paper_tok_jac05": lambda p, k: any(paper_jac(p, a) >= 0.5 for a in allans[k]),
            "official_tok_jac05": lambda p, k: any(official_match(a, p, k[1]) for a in allans[k]),
            "set_exact_ref": lambda p, k: any(norm(p) == norm(a) for a in allans[k])}
W = {lab: len(multi_by_lab[lab]) for lab in both_labels}; N_W = sum(W.values())
def standardised(per_lab):
    labs = [l for l in both_labels if per_lab[l][2] > 0]
    wsum = sum(W[l] for l in labs)
    tp = sum(W[l] * per_lab[l][0] / per_lab[l][2] for l in labs) * N_W / wsum
    att = sum(W[l] * per_lab[l][1] / per_lab[l][2] for l in labs) * N_W / wsum
    return tp, att, float(N_W), len(labs)
def field_counts(pred, keys, matcher):
    tp = att = 0
    for k in keys:
        p = pred_of(pred, k)
        if p is None: continue
        att += 1; tp += matcher(p, k)
    return tp, att, len(keys)
def standardised_analysis(pred):
    entry = {}
    for name, matcher in MATCHERS.items():
        per_lab_s = {l: field_counts(pred, single_by_lab[l], matcher) for l in both_labels}
        tp_s, att_s, g_s, _ = standardised(per_lab_s)
        tp_m, att_m, g_m = field_counts(pred, multi_both, matcher)
        tp_mf, att_mf, g_mf = field_counts(pred, clean367, matcher)
        tp_u, att_u, g_u = field_counts(pred, single_both, matcher)
        keys_by_doc = defaultdict(lambda: {"multi": [], "single": []})
        for k in multi_both: keys_by_doc[k[0]]["multi"].append(k)
        for k in single_both: keys_by_doc[k[0]]["single"].append(k)
        doclist = sorted(keys_by_doc); doc_single, doc_multi = {}, {}
        for d in doclist:
            by = defaultdict(lambda: [0, 0, 0])
            for k in keys_by_doc[d]["single"]:
                by[k[1]][2] += 1
                p = pred_of(pred, k)
                if p is not None:
                    by[k[1]][1] += 1; by[k[1]][0] += matcher(p, k)
            doc_single[d] = dict(by)
            doc_multi[d] = field_counts(pred, keys_by_doc[d]["multi"], matcher)
        rng = random.Random(20261215); gaps = []; dropped = 0
        for _ in range(10000):
            sample = [doclist[rng.randrange(len(doclist))] for _ in doclist]
            agg = {l: [0, 0, 0] for l in both_labels}; mtp = matt = mg = 0
            for d in sample:
                t, a, g = doc_multi[d]; mtp += t; matt += a; mg += g
                for l, (t, a, g) in doc_single[d].items():
                    agg[l][0] += t; agg[l][1] += a; agg[l][2] += g
            stp, satt, sg, nl = standardised({l: tuple(v) for l, v in agg.items()})
            if nl < len(both_labels): dropped += 1
            gaps.append(2 * stp / (satt + sg) - (2 * mtp / (matt + mg) if matt + mg else 0))
        gaps.sort()
        def prf(tp, att, g):
            return {"tp": r4(tp), "attempted": r4(att), "n_gold": g,
                    "precision": r4(tp / att) if att else 0.0,
                    "recall": r4(tp / g) if g else 0.0,
                    "f1": r4(2 * tp / (att + g)) if att + g else 0.0}
        entry[name] = {"standardised_single": prf(tp_s, att_s, g_s),
                       "multi_both366": prf(tp_m, att_m, g_m),
                       "multi_full_clean367": prf(tp_mf, att_mf, g_mf),
                       "unstandardised_single507": prf(tp_u, att_u, g_u),
                       "gap_std_single_minus_multi_f1":
                           r4(2 * tp_s / (att_s + g_s) - 2 * tp_m / (att_m + g_m)),
                       "gap_ci95": [r4(gaps[250]), r4(gaps[9750])],
                       "bootstrap_docs": len(doclist),
                       "bootstrap_reps_dropped_label": dropped}
    return entry
sec4 = {"definition": "Identical to dec16_expensive_standardised_2026-12-16.py: "
        "direct standardisation of single to clean-multi label distribution "
        "(34 both-labels, multi_both n=366, single n=507), field-level "
        "any-reference TP, F1=2tp/(att+gold), paired document bootstrap "
        "10000 reps seed 20261215, percentile 250/9750.",
        "files": {m: sorted(glob.glob(f"results/dec16_fewshot_{m}*.jsonl")) for m in CHEAP},
        "fewshot": {m: standardised_analysis(pred_few[m]) for m in CHEAP}}
dec16 = json.load(open("results/dec16_analyses.json"))["cuad"]
sec4["verification_vs_dec16_analyses"] = {}
for m in CHEAP:
    want = dec16[f"fewshot_{m}"]["clean_multi367"]
    got = sec4["fewshot"][m]["set_exact_ref"]["multi_full_clean367"]
    sec4["verification_vs_dec16_analyses"][m] = {
        "stored_clean367_set_tp_att_f1": [want["set_exact_tp"], want["attempted"],
                                          want["set_exact_f1"]],
        "recomputed": [got["tp"], got["attempted"], got["f1"]],
        "match": got["tp"] == want["set_exact_tp"] and
                 got["attempted"] == want["attempted"] and got["f1"] == want["set_exact_f1"]}
out["4_fewshot_label_standardised"] = sec4
md += ["## 4. Few-shot label-standardised single + gap bootstrap CIs", "",
       "| model | matcher | std-single F1 | multi366 F1 | gap | gap 95% CI |",
       "|---|---|---|---|---|---|"]
for m in CHEAP:
    for name in MATCHERS:
        e = sec4["fewshot"][m][name]
        md.append(f"| fewshot_{m} | {name} | {e['standardised_single']['f1']} | "
                  f"{e['multi_both366']['f1']} | {e['gap_std_single_minus_multi_f1']} | "
                  f"[{e['gap_ci95'][0]}, {e['gap_ci95'][1]}] |")
md.append("")

# ================= 5. merge overshoot offsets vs 200-char merged gold =================
def merged_intervals(k, X=200):
    frags = sorted((s, s + len(t)) for s, t in distinct_spans(k))
    merged = []
    for s, e in frags:
        if merged and s - merged[-1][1] <= X:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [(s, e) for s, e in merged]
def locate(pred_str, doc_id, intervals):
    """All exact occurrences; pick max overlap with intervals (tie: closest)."""
    text = doctext[doc_id]; occ = []; start = 0
    p = pred_str.strip()
    if not p: return None
    while True:
        i = text.find(p, start)
        if i < 0: break
        occ.append((i, i + len(p))); start = i + 1
        if len(occ) > 200: break
    if not occ: return None
    def keyfn(iv):
        ov = max((min(iv[1], e) - max(iv[0], s) for s, e in intervals), default=-10**9)
        return ov
    return max(occ, key=keyfn)
def dist_stats(vals):
    if not vals: return {"n": 0}
    vs = sorted(vals)
    q = lambda f: vs[min(len(vs) - 1, int(f * len(vs)))]
    return {"n": len(vs), "mean": r4(statistics.mean(vs)), "median": statistics.median(vs),
            "p75": q(0.75), "p90": q(0.90), "min": vs[0], "max": vs[-1],
            "pct_gt0": r4(100 * sum(v > 0 for v in vs) / len(vs)),
            "pct_eq0": r4(100 * sum(v == 0 for v in vs) / len(vs)),
            "pct_lt0": r4(100 * sum(v < 0 for v in vs) / len(vs)),
            "pct_abs_le10": r4(100 * sum(abs(v) <= 10 for v in vs) / len(vs)),
            "pct_abs_le50": r4(100 * sum(abs(v) <= 50 for v in vs) / len(vs))}
def overshoot(pred, keys, merged=True):
    att = located = overlapping = 0
    start_ov, end_ov, total_ov = [], [], []
    jac_start, jac_end = [], []
    for k in keys:
        p = pred_of(pred, k)
        if p is None: continue
        att += 1
        intervals = merged_intervals(k, 200) if merged else \
            [(s, s + len(t)) for s, t in distinct_spans(k)]
        loc = locate(p, k[0], intervals)
        if loc is None: continue
        located += 1
        # best-overlap interval
        best = max(intervals, key=lambda iv: min(loc[1], iv[1]) - max(loc[0], iv[0]))
        if min(loc[1], best[1]) - max(loc[0], best[0]) <= 0: continue
        overlapping += 1
        so, eo = best[0] - loc[0], loc[1] - best[1]
        start_ov.append(so); end_ov.append(eo); total_ov.append(so + eo)
        prov_text = doctext[k[0]][best[0]:best[1]]
        if paper_jac(p, prov_text) >= 0.5:
            jac_start.append(so); jac_end.append(eo)
    return {"attempted": att, "located_exact_in_doc": located,
            "located_rate": r4(located / att) if att else None,
            "overlapping_gold": overlapping,
            "start_overshoot_chars": dist_stats(start_ov),
            "end_overshoot_chars": dist_stats(end_ov),
            "total_excess_chars": dist_stats(total_ov),
            "jac05_subset_n": len(jac_start),
            "jac05_start_overshoot_chars": dist_stats(jac_start),
            "jac05_end_overshoot_chars": dist_stats(jac_end)}
sec5 = {"definition": "Clean367 multi fields, cheap-4 legA single-value preds. "
        "Merged gold = distinct annotated fragments merged when interval gap "
        "<=200 chars (review_official sec.4 definition); provision interval = "
        "[first fragment start, last fragment end]. Pred located by exact "
        "substring search in doc (occurrence with max overlap chosen); "
        "start_overshoot = provision_start - pred_start (>0 pred starts early), "
        "end_overshoot = pred_end - provision_end (>0 pred ends late); "
        "negative = undershoot (pred inside provision). Stats over located, "
        "overlapping preds. Single comparator: single_same507 vs its (single) "
        "annotated span interval.",
        "models": {}}
for m in CHEAP:
    sec5["models"][m] = {"multi_clean367_vs_merged200": overshoot(predA[m], clean367, True),
                         "single_same507_vs_span": overshoot(predA[m], single_same, False)}
out["5_merge_overshoot_offsets"] = sec5
md += ["## 5. Merge overshoot offsets vs 200-char merged gold (clean367, legA)", "",
       "Chars; >0 = pred extends beyond merged provision, <0 = undershoot. "
       "Located+overlapping preds only.", "",
       "| model | att | located | overlap | start median (mean, p90, %eq0) | end median (mean, p90, %eq0) | single start med | single end med |",
       "|---|---|---|---|---|---|---|---|"]
for m in CHEAP:
    e = sec5["models"][m]["multi_clean367_vs_merged200"]
    s = sec5["models"][m]["single_same507_vs_span"]
    md.append(f"| {m} | {e['attempted']} | {e['located_exact_in_doc']} | {e['overlapping_gold']} | "
              f"{e['start_overshoot_chars']['median']} ({e['start_overshoot_chars']['mean']}, "
              f"{e['start_overshoot_chars']['p90']}, {e['start_overshoot_chars']['pct_eq0']}%) | "
              f"{e['end_overshoot_chars']['median']} ({e['end_overshoot_chars']['mean']}, "
              f"{e['end_overshoot_chars']['p90']}, {e['end_overshoot_chars']['pct_eq0']}%) | "
              f"{s['start_overshoot_chars']['median']} | {s['end_overshoot_chars']['median']} |")
md.append("")

# ================= 6. calibration / STP excl Parties + Effective Date =================
BINS = [(0, 50), (50, 70), (70, 80), (80, 90), (90, 95), (95, 99), (99, 100), (100, 101)]
def auc_mw(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg: return None
    neg_sorted = sorted(neg); wins = 0.0
    import bisect
    for s in pos:
        lo = bisect.bisect_left(neg_sorted, s); hi = bisect.bisect_right(neg_sorted, s)
        wins += lo + 0.5 * (hi - lo)
    return wins / (len(pos) * len(neg))
def calibration(rows):
    """rows: list of (confidence, correct_bool). Mirrors offline_analyses sec.4."""
    if not rows: return {"n": 0}
    corr = [c for c, y in rows if y]; wrong = [c for c, y in rows if not y]
    c100 = [(c, y) for c, y in rows if c == 100]
    bins = []; ece = 0.0
    for lo, hi in BINS:
        brs = [(c, y) for c, y in rows if lo <= c < hi]
        if not brs:
            bins.append({"bin": f"{lo}-{hi-1 if hi <= 100 else 100}", "n": 0}); continue
        acc = sum(y for _, y in brs) / len(brs)
        mc = sum(c for c, _ in brs) / len(brs)
        ece += len(brs) / len(rows) * abs(acc - mc / 100.0)
        bins.append({"bin": f"{lo}-{hi-1 if hi <= 100 else 100}", "n": len(brs),
                     "mean_conf": r4(mc), "accuracy": r4(acc)})
    return {"n": len(rows), "n_correct": len(corr),
            "accuracy": r4(len(corr) / len(rows)),
            "mean_conf": r4(sum(c for c, _ in rows) / len(rows)),
            "mean_conf_correct": r4(statistics.mean(corr)) if corr else None,
            "mean_conf_wrong": r4(statistics.mean(wrong)) if wrong else None,
            "separation": r4(statistics.mean(corr) - statistics.mean(wrong))
                          if corr and wrong else None,
            "conf_auc": r4(auc_mw([c for c, _ in rows], [y for _, y in rows])),
            "n_conf100": len(c100),
            "frac_conf100_wrong": r4(sum(not y for _, y in c100) / len(c100)) if c100 else None,
            "frac_wrong_ge90": r4(sum(c >= 90 for c in wrong) / len(wrong)) if wrong else None,
            "ece_8bin": r4(ece), "bins": bins}
EXCL = ("Parties", "Effective Date")
def calib_stp(pred, gold_keys, label):
    # calibration primary: all deduped pred rows excl labels, stored/recomputed
    # exact-first correct (mirrors offline_analyses: rows=pred.values())
    rows_all, rows_gold = [], []
    for k, r in pred.items():
        if k[1] in EXCL: continue
        conf = r.get("confidence") or 0
        if "correct" in r:
            y = bool(r["correct"])
        else:
            y = k in gold and norm(r.get("pred", "")) == norm(gold[k])
        rows_all.append((conf, y))
        if k in gold: rows_gold.append((conf, y))
    # STP: doc fully correct on gold fields (missing=wrong), exact-first + set
    def stp(keys, set_exact):
        by_doc = defaultdict(list)
        for k in keys: by_doc[k[0]].append(k)
        ok = 0
        for d, ks in by_doc.items():
            good = True
            for k in ks:
                p = pred_of(pred, k)
                if p is None: good = False; break
                hit = any(norm(p) == norm(c) for c in allans[k]) if set_exact \
                    else norm(p) == norm(gold[k])
                if not hit: good = False; break
            ok += good
        return {"stp_docs": ok, "n_docs_with_gold": len(by_doc),
                "stp_rate": r4(ok / len(by_doc)) if by_doc else None}
    keys_excl = [k for k in gold_keys if k[1] not in EXCL]
    return {"scope": label,
            "calibration_pred_rows_excl": calibration(rows_all),
            "calibration_gold_rows_excl": calibration(rows_gold),
            "stp_exact_first_excl": stp(keys_excl, False),
            "stp_set_exact_excl": stp(keys_excl, True),
            "stp_exact_first_all_labels": stp(gold_keys, False),
            "stp_set_exact_all_labels": stp(gold_keys, True),
            "gold_fields_excl": len(keys_excl), "gold_fields_all": len(gold_keys)}
sec6 = {"definition": "Excluding Parties + Effective Date. Calibration mirrors "
        "offline_analyses_schema_2026-12-13.py sec.4 (8 bins, ECE, conf AUC, "
        "conf-100 error; correct = exact-first vs gold; confidence None->0). "
        "Primary rows = all deduped pred rows with key not excluded (as prior); "
        "gold-rows sensitivity also given. STP = docs with every gold field "
        "correct (missing=wrong), exact-first and set-exact variants.",
        "cuad10_7models": {m: calib_stp(pred10[m], k10, "10-label") for m in PREFIX},
        "cuad41_cheap4": {m: calib_stp(predA[m], allk, "41-label legA") for m in CHEAP}}
out["6_calibration_stp_excl_parties_effdate"] = sec6
md += ["## 6. Calibration / STP excl. Parties + Effective Date (CUAD 10-label)", "",
       "| model | n rows | acc | mean conf | ECE | AUC | conf100 wrong | STP exact-first excl | STP set-exact excl | STP exact-first all |",
       "|---|---|---|---|---|---|---|---|---|---|"]
for m in PREFIX:
    e = sec6["cuad10_7models"][m]; c = e["calibration_pred_rows_excl"]
    md.append(f"| {m} | {c['n']} | {c['accuracy']} | {c['mean_conf']} | {c['ece_8bin']} | "
              f"{c['conf_auc']} | {c['frac_conf100_wrong']} ({c['n_conf100']}) | "
              f"{e['stp_exact_first_excl']['stp_docs']}/{e['stp_exact_first_excl']['n_docs_with_gold']} | "
              f"{e['stp_set_exact_excl']['stp_docs']}/{e['stp_set_exact_excl']['n_docs_with_gold']} | "
              f"{e['stp_exact_first_all_labels']['stp_docs']}/{e['stp_exact_first_all_labels']['n_docs_with_gold']} |")
md += ["", "41-label cheap-4 (legA) excl.: " + "; ".join(
    f"{m} ECE {sec6['cuad41_cheap4'][m]['calibration_pred_rows_excl']['ece_8bin']}, "
    f"AUC {sec6['cuad41_cheap4'][m]['calibration_pred_rows_excl']['conf_auc']}, "
    f"STP set-exact {sec6['cuad41_cheap4'][m]['stp_set_exact_excl']['stp_docs']}/102"
    for m in CHEAP), ""]

# ================= 7. list-of-spans char coverage P/R =================
def union_len_intervals(intervals):
    if not intervals: return 0
    iv = sorted(intervals); tot = 0; cs, ce = iv[0]
    for s, e in iv[1:]:
        if s > ce: tot += ce - cs; cs, ce = s, e
        else: ce = max(ce, e)
    return tot + ce - cs
def intersect_len(a_intervals, b_intervals):
    tot = 0
    for s, e in a_intervals:
        for s2, e2 in b_intervals:
            tot += max(0, min(e, e2) - max(s, s2))
    # a_intervals may overlap each other; caller passes union-merged a
    return tot
def merge_intervals(intervals):
    if not intervals: return []
    iv = sorted(intervals); out_ = [list(iv[0])]
    for s, e in iv[1:]:
        if s > out_[-1][1]: out_.append([s, e])
        else: out_[-1][1] = max(out_[-1][1], e)
    return [(s, e) for s, e in out_]
def list_pred(pred, k):
    r = pred.get(k)
    if not r: return []
    return [str(v) for v in (r.get("pred_list") or []) if str(v).strip()]
def coverage_docoffset(pred, keys):
    pred_chars = covered = gold_chars = att_fields = pred_spans = located_spans = 0
    for k in keys:
        gold_iv = merge_intervals([(s, s + len(t)) for s, t in distinct_spans(k)])
        gold_chars += union_len_intervals(gold_iv)
        plist = list_pred(pred, k)
        if plist: att_fields += 1
        pred_iv = []; unlocated_chars = 0
        for p in plist:
            pred_spans += 1
            loc = locate(p, k[0], gold_iv)
            if loc is None:
                unlocated_chars += len(p.strip())
            else:
                located_spans += 1; pred_iv.append(loc)
        pred_merged = merge_intervals(pred_iv)
        pred_chars += union_len_intervals(pred_merged) + unlocated_chars
        covered += intersect_len(pred_merged, gold_iv)
    P = covered / pred_chars if pred_chars else 0
    R = covered / gold_chars if gold_chars else 0
    return {"n_fields": len(keys), "fields_attempted": att_fields,
            "pred_spans": pred_spans, "located_pred_spans": located_spans,
            "pred_chars_union_plus_unlocated": pred_chars,
            "covered_chars": covered, "gold_chars_union": gold_chars,
            "char_precision": r4(P), "char_recall": r4(R),
            "char_f1": r4(2 * P * R / (P + R)) if P + R else 0.0,
            "_sums": [pred_chars, covered, gold_chars]}
def distinct_norm_spans(k):
    seen, o = set(), []
    for v in allans[k]:
        nv = norm(v)
        if nv and nv not in seen: seen.add(nv); o.append(nv)
    return o
def coverage_norm(pred, keys):
    pc = cp = ug = cg = 0
    for k in keys:
        spans = distinct_norm_spans(k)
        keep = [s for s in spans if not any(s != t and s in t for t in spans)]
        ulen = sum(len(s) for s in keep); ug += ulen
        covered_gold_spans = set()
        for p in list_pred(pred, k):
            np_ = norm(p); pc += len(np_)
            intervals = []
            for idx, s in enumerate(spans):
                i = np_.find(s)
                if i >= 0:
                    intervals.append((i, i + len(s))); covered_gold_spans.add(idx)
            if not intervals and any(np_ and np_ in s for s in spans):
                intervals = [(0, len(np_))]
                # credit gold chars = pred length (capped per field below)
                covered_gold_spans.add(("partial", len(np_)))
            cp += union_len_intervals(intervals)
        cg_field = sum(len(spans[i]) for i in covered_gold_spans if isinstance(i, int))
        cg_field += sum(i[1] for i in covered_gold_spans if isinstance(i, tuple))
        cg += min(cg_field, ulen)
    P = cp / pc if pc else 0; R = cg / ug if ug else 0
    return {"pred_chars_norm": pc, "covered_pred_chars": cp,
            "union_gold_chars_norm": ug, "covered_gold_chars": cg,
            "char_precision": r4(P), "char_recall": r4(R),
            "char_f1": r4(2 * P * R / (P + R)) if P + R else 0.0}
sec7 = {"definition": "List-of-spans cheap-4 (listspans_*_2026-12-15). Primary "
        "doc-offset: gold = union of distinct annotated span intervals "
        "(answer_start); each pred span located by exact substring search "
        "(max gold-overlap occurrence); pred chars = union of located pred "
        "intervals + raw chars of unlocated spans; covered = intersection "
        "chars. Secondary norm-containment mirrors review_extent coverage "
        "(gold span fully inside pred span, or pred inside gold).",
        "models": {}}
for m in CHEAP:
    pred = load_first(sorted(glob.glob(f"results/listspans_{m}*_2026-12-15.jsonl")))
    entry = {}
    for name, keys in (("multi_clean367", clean367), ("single_same507", single_same),
                       ("all41", allk)):
        entry[name] = {"doc_offset": coverage_docoffset(pred, keys),
                       "norm_containment": coverage_norm(pred, keys)}
    # label-standardised single (doc-offset sums scaled per label)
    pc = cp = ug = 0.0
    for lab in both_labels:
        a = coverage_docoffset(pred, single_by_lab[lab])["_sums"]
        w = len(multi_by_lab[lab]) / len(single_by_lab[lab])
        pc += w * a[0]; cp += w * a[1]; ug += w * a[2]
    P, R = cp / pc if pc else 0, cp / ug if ug else 0
    entry["single_label_standardised_doc_offset"] = {
        "char_precision": r4(P), "char_recall": r4(R),
        "char_f1": r4(2 * P * R / (P + R)) if P + R else 0.0,
        "gold_pseudo_fields": 366}
    for name in entry:
        if isinstance(entry[name], dict) and "doc_offset" in entry[name]:
            entry[name]["doc_offset"].pop("_sums", None)
    sec7["models"][m] = entry
out["7_listspans_char_coverage"] = sec7
md += ["## 7. List-of-spans char-coverage P/R (doc-offset)", "",
       "| model | multi367 P | multi367 R | multi F1 | single507 P | single507 R | std-single P | std-single R | norm-containment multi P/R |",
       "|---|---|---|---|---|---|---|---|---|"]
for m in CHEAP:
    e = sec7["models"][m]
    md.append(f"| {m} | {e['multi_clean367']['doc_offset']['char_precision']} | "
              f"{e['multi_clean367']['doc_offset']['char_recall']} | "
              f"{e['multi_clean367']['doc_offset']['char_f1']} | "
              f"{e['single_same507']['doc_offset']['char_precision']} | "
              f"{e['single_same507']['doc_offset']['char_recall']} | "
              f"{e['single_label_standardised_doc_offset']['char_precision']} | "
              f"{e['single_label_standardised_doc_offset']['char_recall']} | "
              f"{e['multi_clean367']['norm_containment']['char_precision']}/"
              f"{e['multi_clean367']['norm_containment']['char_recall']} |")
md.append("")

# ================= 8. Holm neutral Haiku + official OR CI =================
def mcnemar_p(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i)
                                               for i in range(min(b, c) + 1)) / 2**n)
def holm(tests):
    """tests: [(name,p)] -> {name: holm-adjusted p} (step-down, monotone)."""
    order = sorted(tests, key=lambda x: x[1]); m = len(order)
    adj = {}; running = 0.0
    for i, (name, p) in enumerate(order):
        running = max(running, (m - i) * p)
        adj[name] = min(1.0, running)
    return adj
probe = json.load(open("results/dec16_remaining_analyses.json"))["probe_neutral"]
tests_all = []
for m in CHEAP:
    for subset in ("all50", "agreement41"):
        for contrast in ("mcnemar_control_vs_neutral", "mcnemar_restated_vs_neutral"):
            e = probe[m][subset][contrast]
            tests_all.append((f"{m}/{subset}/{contrast.replace('mcnemar_', '')}",
                              mcnemar_p(e["b"], e["c"]), e["b"], e["c"]))
families = {
    "A_control_vs_neutral_all50_4tests":
        [t for t in tests_all if "/all50/control_vs_neutral" in t[0]],
    "B_all50_both_contrasts_8tests":
        [t for t in tests_all if "/all50/" in t[0]],
    "C_all50_plus_agreement41_16tests": tests_all,
    "D_restated_vs_neutral_all50_4tests":
        [t for t in tests_all if "/all50/restated_vs_neutral" in t[0]]}
sec8 = {"definition": "Exact two-sided McNemar p recomputed from stored b/c in "
        "dec16_remaining_analyses.json probe_neutral (unrounded); Holm "
        "step-down within each family definition. Haiku highlighted; all "
        "cheap-4 given. OR CI: exp(coef +/- 1.96*se) from stored GLMM "
        "coefficients in review_official_2026-12-16.json "
        "W_mixed_effects_logistic (cheap-4 pooled, multi vs single, label+model "
        "FE, doc random intercept).",
        "raw_tests": [{"name": n, "b": b, "c": c, "p_exact": p}
                      for n, p, b, c in tests_all],
        "holm_families": {}, "haiku_summary": {}}
for fam, ts in families.items():
    adj = holm([(n, p) for n, p, _, _ in ts])
    sec8["holm_families"][fam] = {n: {"p_raw": p, "p_holm": r4(adj[n])}
                                  for n, p, _, _ in ts}
for fam in families:
    sec8["haiku_summary"][fam] = {
        n: v for n, v in sec8["holm_families"][fam].items() if n.startswith("haiku/")}
glmm = json.load(open("results/review_official_2026-12-16.json"))["W_mixed_effects_logistic"]
sec8["glmm_multi_or_ci"] = {}
for name in ("official_overlap_outcome", "primary_set_exact_all_gold",
             "attempted_only", "primary_prior_sd2.5"):
    c = glmm[name]["coefficients"]["multi"]
    sec8["glmm_multi_or_ci"][name] = {
        "coef": c["coef"], "se": c["se"], "p": c["p"],
        "or": r4(math.exp(c["coef"])),
        "or_ci95": [r4(math.exp(c["coef"] - 1.96 * c["se"])),
                    r4(math.exp(c["coef"] + 1.96 * c["se"]))],
        "sigma_doc": glmm[name]["sigma_doc"], "n_rows": glmm[name]["n_rows"]}
cr = glmm["cluster_robust_logistic_crosscheck"]["coefficients"]["multi"]
sec8["glmm_multi_or_ci"]["cluster_robust_set_exact"] = {
    "coef": cr["coef"], "se_cluster_doc": cr["se_cluster_doc"], "p": cr["p"],
    "or": r4(math.exp(cr["coef"])),
    "or_ci95": [r4(math.exp(cr["coef"] - 1.96 * cr["se_cluster_doc"])),
                r4(math.exp(cr["coef"] + 1.96 * cr["se_cluster_doc"]))]}
sec8["per_model_official_or"] = ("not stored (per-model GLMMs were fit only for "
    "set-exact outcome); pooled official-overlap OR CI above is from stored data")
out["8_holm_neutral_and_official_or"] = sec8
md += ["## 8. Holm (neutral probe) + official-overlap OR CI", "",
       "Haiku control-vs-neutral: all50 b/c=9/0 raw p=" +
       f"{mcnemar_p(9,0):.4f}, agreement41 b/c=8/0 raw p={mcnemar_p(8,0):.4f}; "
       "restated-vs-neutral b/c=2/3 raw p=1.0.", "",
       "| family | Haiku test | raw p | Holm p |", "|---|---|---|---|"]
for fam, entries in sec8["haiku_summary"].items():
    for n, v in entries.items():
        md.append(f"| {fam} | {n} | {v['p_raw']:.4f} | {v['p_holm']} |")
md += ["", "GLMM multi-vs-single ORs (pooled cheap-4): " + "; ".join(
    f"{k} OR {v['or']} [{v['or_ci95'][0]}, {v['or_ci95'][1]}] p={v['p']:.3g}"
    for k, v in sec8["glmm_multi_or_ci"].items()), ""]

# ================= 9. span-level official micro-F1 multi vs overall =================
def official_score(pred, keys):
    tp = fp = fn = att = 0
    for k in keys:
        ans = allans[k]; p = pred_of(pred, k)
        if p is None:
            fn += len(ans); continue
        att += 1
        matched = [official_match(a, p, k[1]) for a in ans]
        tp += sum(matched); fn += len(ans) - sum(matched)
        fp += 0 if any(matched) else 1
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    return {"n_fields": len(keys), "n_gold_spans": sum(len(allans[k]) for k in keys),
            "attempted": att, "tp": tp, "fp": fp, "fn": fn,
            "precision": r4(P), "recall": r4(R),
            "f1": r4(2 * P * R / (P + R)) if P + R else 0.0}
SUB10 = {"overall_10label": k10,
         "single": SUB1["single"], "identical": SUB1["identical"],
         "multi_all156": SUB1["multi_all156"],
         "multi_excl_parties55": SUB1["multi_excl_parties55"],
         "clean41": SUB1["clean41"],
         "parties_all": [k for k in k10 if k[1] == "Parties"],
         "parties_multi": SUB1["parties_multi101"]}
SUB41 = {"overall_41label": allk,
         "single_all": [k for k in allk if strat[k] == "single"],
         "identical": [k for k in allk if strat[k] == "repeated-identical"],
         "multi_as_annotated482": [k for k in allk if strat[k] == "repeated-conflicting"],
         "multi_excl_parties381": [k for k in allk if strat[k] == "repeated-conflicting"
                                   and k[1] != "Parties"],
         "clean367": clean367, "multi_both366": multi_both,
         "single_same507": single_same,
         "parties_all": SUB10["parties_all"], "parties_multi": SUB10["parties_multi"]}
sec9 = {"definition": "Official span-level micro P/R/F1 (Atticus evaluate.py): "
        "TP=#gold answers matched (official Jaccard>=0.5 or Parties raw "
        "containment) by the single stored pred; FN=#gold answers unmatched; "
        "FP=pred matching no gold answer. Verified against "
        "review_official_2026-12-16.json W_official_scorer.",
        "ten_label_7models": {m: {n: official_score(pred10[m], ks)
                                  for n, ks in SUB10.items()} for m in PREFIX},
        "fortyone_cheap4": {m: {n: official_score(predA[m], ks)
                                for n, ks in SUB41.items()} for m in CHEAP}}
ref = json.load(open("results/review_official_2026-12-16.json"))["W_official_scorer"]
mismatches = []
for m in PREFIX:
    for n in SUB10:
        got = sec9["ten_label_7models"][m][n]
        want = ref["ten_label_7models"][m][n]["official_span"]
        if (got["tp"], got["fp"], got["fn"], got["f1"]) != \
           (want["tp"], want["fp"], want["fn"], want["f1"]):
            mismatches.append(f"10label {m}/{n} got {got} want {want}")
for m in CHEAP:
    for n in SUB41:
        got = sec9["fortyone_cheap4"][m][n]
        want = ref["fortyone_label_cheap4"][m][n]["official_span"]
        if (got["tp"], got["fp"], got["fn"], got["f1"]) != \
           (want["tp"], want["fp"], want["fn"], want["f1"]):
            mismatches.append(f"41label {m}/{n} got {got} want {want}")
sec9["verification"] = {"compared_cells": 7 * len(SUB10) + 4 * len(SUB41),
                        "mismatches": mismatches,
                        "exact_match_all": not mismatches}
out["9_official_span_micro_f1"] = sec9
md += ["## 9. Span-level official micro-F1: multi vs overall (verified)", "",
       f"Verification vs review_official_2026-12-16.json: "
       f"{sec9['verification']['compared_cells']} cells, "
       f"exact match all = {sec9['verification']['exact_match_all']}.", "",
       "| scope/model | overall F1 (P/R) | multi F1 (P/R) | single F1 |",
       "|---|---|---|---|"]
for m in PREFIX:
    e = sec9["ten_label_7models"][m]
    md.append(f"| 10-label {m} | {e['overall_10label']['f1']} ({e['overall_10label']['precision']}/{e['overall_10label']['recall']}) | "
              f"multi156 {e['multi_all156']['f1']} ({e['multi_all156']['precision']}/{e['multi_all156']['recall']}); "
              f"clean41 {e['clean41']['f1']} | {e['single']['f1']} |")
for m in CHEAP:
    e = sec9["fortyone_cheap4"][m]
    md.append(f"| 41-label {m} | {e['overall_41label']['f1']} ({e['overall_41label']['precision']}/{e['overall_41label']['recall']}) | "
              f"clean367 {e['clean367']['f1']} ({e['clean367']['precision']}/{e['clean367']['recall']}); "
              f"multi482 {e['multi_as_annotated482']['f1']} | single507 {e['single_same507']['f1']} |")
md.append("")

json.dump(out, open("results/dec16_offline_analyses_batch_2026-12-16.json", "w"),
          indent=1, ensure_ascii=False)
open("results/dec16_offline_analyses_batch_2026-12-16.md", "w").write("\n".join(md) + "\n")
print("wrote results/dec16_offline_analyses_batch_2026-12-16.json/.md")
print("sec9 verification:", sec9["verification"])
print("sec4 verification:", sec4["verification_vs_dec16_analyses"])
