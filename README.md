# Paper 3: Document extraction — repetition-first routing

Comparing cheap vs expensive models on **long multi-page documents**,
especially where a field value **repeats** — identical or conflicting —
and learning when to use which model.

Author: Rui Liu / Independent Researcher / RL2987@columbia.edu (no Meta affiliation).
First draft goal: Dec 31, 2026.

## Locked datasets (2026-11-21, multi-page only)

| Dataset | Role | Size |
|---|---|---|
| Kleister Charity | Primary | 2,778 docs, 8 fields, mean 22.19 pp/doc |
| CUAD | Second | 510 contracts, 41 labels (use ~10 short-value labels) |
| ExtractBench | Test-only | 370 docs, T2 needle-in-haystack (39 docs) is the repetition stress test |
| Full Form 990 | Second-domain, test-only (~200 docs, tax year 2023) | Value-only GT from IRS e-file XML; no annotated dataset exists |

One-page datasets (CORD, SROIE, FUNSD, DocILE as primary) are **excluded**:
saturated and the wrong shape for this paper. See `doc-extraction-design-v2.md` §4.

## What is in this repo

- `doc-extraction-design-v2.md` — experiment design v2 (supersedes the other-AI v1)
- `docs/doc-extraction-related-work-v2.md` — related-work scan v2
- `docs/*-OTHER-AI-ORIGINAL.md` — the other AI's v1 files, kept for audit only. **Do not follow them.** In particular, `step1-setup-v1-OTHER-AI-ORIGINAL.md` tells you to run τ²-bench / SWE-bench — a different project.
- `step1-setup-v2.md` — Step 1: OpenRouter key, dataset downloads, smoke test
- `src/check_keys.py` — check the OpenRouter key against 5 models
- `src/step1_multipage_smoke.py` — multi-page smoke test (CUAD / Kleister / ExtractBench), dry-run by default
- `src/measure_repetition.py` — Week 1 repetition-stratum measurement (CUAD now; Kleister after layout check)

## Quick start

```bash
pip install -r requirements.txt
# .env with OPENROUTER_API_KEY=... (never commit it)
python src/check_keys.py
python src/step1_multipage_smoke.py --dry-run --dataset cuad --n 5
python src/step1_multipage_smoke.py --run-llm --dataset cuad --n 5
```

## Budget

Hard cap **$500** total API spend. Start with $50 on OpenRouter and a
credit limit. Re-estimate in Week 1 from measured token counts —
multi-page docs cost more per doc than 1-page receipts.

## Status

- 2026-11-21: datasets locked (Kleister + CUAD + ExtractBench; 990 second-domain), design v2 written.
- Next: Week 1 (Dec 6–12) — repetition measurement, injected-conflict probe, token/cost estimate.

## Update 2026-12-15: multi-span reframing

Audit of CUAD repeated fields showed most "conflicting" fields are equally
valid multi-span clauses, not true conflicts. Paper reframed:
*Multi-Span Clauses Break Exact Contract Extraction* (ACL 2027 via ARR).
Set-valued gold (any annotated span) is the main CUAD score; Form 990
label-removal ablation provides labelled-vs-unlabelled conflict evidence.
New scripts in `src/`: full-label CUAD + enumerate-then-select (`run_legAB_*`),
set-valued rescoring, Form 990 unlabelled ablation (`*_form990_unlabelled_*`),
offline review analyses (`reviewW_*`, `review_latest_*`). Results, data, and
logs are not in this repo (see `.gitignore`).

## Update 2026-12-15b: list-of-spans + Form 990 swapped columns

List-of-spans prompt (cheap tier, CUAD 41 labels): multi-span list-F1
0.05–0.20 vs single 0.10–0.50 — the gap does not close under list output;
recall (under-reporting spans) dominates. Form 990 unlabelled completed to
200 filings; swapped-column variant shows Qwen/Haiku/Mini largely pick the
first value in the pair (position heuristic), while Gemini-Flash is largely
position-independent. New scripts: `run_listspans_form990_*`,
`analyze_listspans_form990_*`, offline extent/coverage analyses
(`review_extent_*`). Results, data, and logs remain outside this repo.

## Update 2026-12-16: official scorer, expensive tier, few-shot, trained extractor

CUAD official scoring (Jaccard >= 0.5 against any reference, Parties
containment) added as a primary metric: under official field-level matching
there is no multi-span penalty, while set-valued exact match still shows a
standardised gap. Expensive tier (Sonnet/GPT-5/Gemini-Pro) on the 41-label
CUAD run does not rescue exact match; few-shot segmentation examples raise
absolute exact scores but do not close the gap; a CUAD-trained RoBERTa
extractor scores much higher on exact match, suggesting part of the LLM gap
is annotation-convention mismatch. Form 990 swapped columns completed to a
paired 200 filings and a neutral-phrasing injected-conflict probe arm was
added. New scripts: `review_official_*`, `review_form990_paired_*`,
`review_routing2_*`, `run_dec16_expensive_fewshot.py`, `analyze_dec16.py`,
`run_dec16_cuad_trained_roberta.py`, `dec16_expensive_standardised_*`,
`run_dec16_remaining.py`, `analyze_dec16_remaining.py`. Results, data, and
logs remain outside this repo.

## Update 2026-12-16b: expensive Form 990 full 200 + offline batch

Expensive tier (Sonnet/GPT-5/Gemini-Pro) completed on the full 200
unlabelled Form 990 filings (pilot predictions reused, missing filings
completed; 200/200 docs each, 0 unparseable). Conflicting-field exact F1
(n=1,226): Sonnet 0.990, GPT-5 0.966, Gemini-Pro 0.997; prior-year picks
0.9% / 3.1% / 0% — the expensive tier is largely immune to label removal,
unlike three of the four cheap models. Offline P0–P3 review batch
(boundary stability, calibration/STP excluding Parties and Effective
Date, list-of-spans coverage, routing baselines) and the
field-count-normalised trigger / few-shot attempted-rate analyses were
added. New scripts: `dec16_offline_analyses_batch_2026-12-16.py`,
`dec16_fraction_trigger_fewshot_attempted.py`. Results, data, and logs
remain outside this repo.

## Update 2026-12-16c: expensive swapped + neutral arms; set-valued routing

The expensive tier's missing control arms were run. Form 990 swapped
columns (200 filings, conflicting-field exact F1, n=1,226): Sonnet
0.990 (unlabelled) -> 0.853 swapped, GPT-5 0.966 -> 0.909, Gemini-Pro
0.997 -> 0.943; prior-year picks rise to 15.3% / 9.2% / 5.7%. The
expensive tier's unlabelled ceiling partly reflects the template's
default column order, not pure conflict robustness. Neutral-phrasing
injected-conflict probe (expensive tier, 50 docs): GPT-5 25/50 correct
(3 conflict picks) vs 19/50 under "(As restated)" phrasing, so the
restated wording contributes to its capture; Sonnet 35/50 and
Gemini-Pro 38/50 (1 pick each) remain immune. (Neutral arm rerun
uncapped: Gemini-Pro 38/50, Sonnet 35/50, GPT-5 25/50.) Offline: routing /
cascade numbers recomputed under set-valued CUAD scoring (Qwen->Sonnet
0.528 vs Sonnet 0.525, escalating 53% of documents), and the strata
table gained a located-only single-field split for Kleister /
ExtractBench. New scripts: `run_w3_expensive_2026-12-16.py`,
`analyze_w3_2026-12-16.py`, `w346_offline_2026-12-16.py`. Results,
data, and logs remain outside this repo.
