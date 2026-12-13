# Paper 3 — Results Summary (measurement batches, Nov 22–23, 2026)

All numbers below were recomputed from the result files in `results/` on Nov 24, 2026
(micro P/R/F1; recall denominator = all gold fields in the split). Files:
`openrouter_*_test102.jsonl`, `openrouter_*_kleister-dev0.jsonl`,
`openrouter_*_extractbench-short.jsonl`, `openrouter_*_probe_*.jsonl`,
`cuad_train_repetition.jsonl`, `kleister_train_repetition.jsonl`.

## Method caveats (read first)

- Every run truncates documents to `max_chars=12000`; the median CUAD doc is ~25k
  chars, so absolute F1 is depressed by truncation, not only by model quality.
- Scoring is exact match, which punishes format differences (dates especially).
- Costs are OpenRouter list prices as reported Nov 22–23. Total spend $45.52 of the
  $50 top-up; **$4.48 remains**.

## RQ1 — Headline F1 by model and dataset

| Model | CUAD test (102 docs, 605 gold) | Kleister dev-0 (440 docs, 3,423 gold) | ExtractBench short (252 docs, 7,383 gold) |
|---|---:|---:|---:|
| gpt-5-mini | 0.310 | 0.514 | 0.322 |
| qwen3-235b-a22b-2507 | 0.334 | 0.506 | 0.307 |
| claude-haiku-4.5 | 0.353 | 0.548 | 0.348 |
| claude-sonnet-4.5 | 0.370 | 0.547 | **0.419** (Dec 9) |
| gpt-5 | 0.375 | 0.556 | **0.412** (Dec 9) |
| gemini-2.5-pro | 0.381 | 0.563 | — (not run; see Dec 9 note) |

Dec 10, 2026: gemini-2.5-flash results DROPPED from the paper — the model was delisted from OpenRouter and cannot be re-run. Flash will be reported as gemini-3-flash-preview on full-text data after the re-run now in progress (cheap-4 stage). The raw 2.5-flash result files are kept on disk for the record, not deleted.

Dec 9 update: on ExtractBench, Sonnet (0.419) edges out GPT-5 (0.412) — the
reverse of CUAD/Kleister, where GPT-5 led both. Both are well above the best
cheap model (haiku 0.348). ExtractBench detail (Dec 9, full 252 docs):
GPT-5 P 0.563 / R 0.325, attempted 4,271 fields; Sonnet P 0.517 / R 0.353,
attempted 5,038 fields. STP still 0/252 for both.

Cheap-vs-expensive gap nearly vanishes on Kleister (haiku 0.548 vs gemini-2.5-pro
0.563, gap 0.015). Qwen costs ~$0.00057/doc, ~42x cheaper than GPT-5 for 0.05
less F1 on Kleister.

## Straight-through processing (STP): 0 everywhere

A document counts as STP only if every gold field is found and correct.
Verified against gold counts per doc: **CUAD 0/102, Kleister 0/440, ExtractBench
0/252, probe arms 0/50** — for every model. No model ever produces a fully
correct document.

## Repetition strata (train shares)

| Dataset | single | repeated-identical | repeated-conflicting |
|---|---:|---:|---:|
| CUAD train (2,598 fields) | 56.5% | 18.3% | 25.2% |
| Kleister train (13,449 fields) | 53.0% | 40.3% | 6.7% |

CUAD conflicting is concentrated in Parties (407/407 conflicting); non-Parties
conflicting is 9.5%.

### How conflicting breaks models — and it differs by dataset

**CUAD test102** (attempted accuracy by stratum): conflicting 0.01–0.05 for every
model (0.06–0.19 excluding Parties); identical 0.88–0.94 except mini 0.70;
single 0.34–0.49. Failure mode: **wrong-mention picks** — the model answers,
with the wrong value.

**Kleister dev-0**: conflicting attempted accuracy 0.59–0.82, but only ~40% of
the 234 conflicting gold fields are even attempted (88–111 per model). Failure
mode: **omission**, not wrong picks. Conflicting recall is 0.26–0.34.

## RQ2 — Injected-conflict probe v2 (50 CUAD test docs per arm)

Target-field accuracy (date field; control = same docs+field in Batch 1):

| Model | control | identical arm | conflicting arm | picked injected value |
|---|---:|---:|---:|---:|
| gpt-5-mini | 18/50 | 16/50 | 12/50 | 0/50 |
| claude-haiku-4.5 | 34/50 | 33/50 | 32/50 | 0/50 |
| qwen3-235b-a22b-2507 | 35/50 | 33/50 | 15/50 | 14/50 |

Identical repetition ≈ control for every model: repetition alone does not hurt.
Under conflict the failure mode is model-specific — qwen collapses and picks
the injected value (14/50); haiku is nearly immune (34→32, 0 picks); mini
fails differently (18→12, 0 picks). Probe v1 was discarded (injections fell
outside the 12k truncation window).

Calibration note (5-doc smoke): mini's confidence barely separates right from
wrong (mean 95.9 correct vs 90.7 wrong; 11 wrong answers scored ≥90). GPT-5
separates better (97.1 vs 84.9).

## ExtractBench caveats

- **Text-coverage-capped**: 64.8% of gold fields never occur in the extracted
  text (42 docs scanned); nested fields are 100% unwinnable under exact match.
- **Mixed OCR text**: mini and qwen were restarted mid-run and resumed on
  OCR-improved text for docs 119–251, so the full-split numbers mix text
  versions. Apples-to-apples subset (docs 0–118, same old text for all models,
  micro-F1 with the same gold-counting as the full split): haiku **0.309**, mini **0.260**, qwen **0.232**.
- Correction note: the subset line reported in chat on Nov 23
  (0.310 / 0.279 / 0.260 / 0.259) mixed recall denominators across models and
  could not be reproduced from the final files. Recomputed consistently, the
  values are 0.309 / 0.260 / 0.232. The ranking is unchanged.

## Known artifacts (do not mistake for model effects)

- **Kleister `report_date`: 0 correct for all 7 models** (432–442 attempted
  each). ISO gold dates never match UK text dates — 12.9% of Kleister gold is
  unwinnable; max achievable recall is 87.1%.
- **Sonnet key bug**: 151 predictions used single-underscore address keys
  (`address_post_town` vs gold double underscore), 0 correct; ~0.03 precision lost.
- **Kleister income exact-match recall capped ~70–78%** by OCR variants.
- Kleister has **no LICENCE file** — verify before publication.

## Spend and what remains

- OpenRouter: $45.52 used of $50 through Nov 23; **$100 top-up Dec 9** (total
  credits $150). ExtractBench expensive tier (GPT-5 $13.69 + Sonnet $4.62 =
  **$18.31**) run Dec 9; **balance $86.15** (usage $63.85).
- Remaining: Gemini leg of the ExtractBench expensive tier — **blocked on a
  model-name decision**: `google/gemini-2.5-pro` and
  `google/gemini-2.5-pro-preview` both return "no longer available" on
  OpenRouter (verified Dec 9). Working replacement is
  `google/gemini-3.1-pro-preview` (verified OK Dec 9; $2/M in, $12/M out),
  which would make the Gemini row a newer generation on ExtractBench than the
  2.5-pro numbers on CUAD/Kleister — needs a one-line methods note. Also
  remaining: a clean cheap-tier re-run on uniform OCR text, fine-tuning,
  first draft before end of 2026.
- Dec 9 run note: the GPT-5 run was killed by a runtime restart after doc
  100; resumed with `--start 101 --append` on the same outfile, no docs
  re-run, no rows duplicated; analyzer numbers above are the authoritative
  full-252 results. Run logs in `logs/` (persistent; `/tmp` was wiped by the
  restart).

## RQ3 — Same spend, which routing wins? (offline simulation, Dec 10, 2026)

Simulated from the stored outputs only (no new API spend): post-confidence
cascade (escalate the doc if the cheap model's minimum field confidence < T;
T swept 0–100), field-level merge variant, two-cheap cross-check (haiku
primary), and a doc-level oracle, for every cheap→expensive pair. Costs are
reconstructed from OpenRouter list prices and measured text lengths (lower
bounds — see the cost note; GPT-5 legs underestimate most, ~9× on
ExtractBench, from hidden reasoning tokens). Script
`src/rq3_routing.py`; full tables `results/rq3_routing_2026-12-10.md/.json`.
Validation: the script reproduces all 20 headline F1s exactly and STP 0
everywhere before computing any routing number.

The cascade recovers 96–100% of the expensive model's F1 at roughly half its
cost: CUAD qwen→gempro T=50 reaches 0.379 (99.5% of gempro's 0.381) at
$0.00246/doc with 39% of docs escalated; Kleister qwen→gpt-5 T=95 reaches
0.537 (96.6% of 0.556) at $0.00268/doc, 48% escalated. On ExtractBench the
cascade beats always-expensive: haiku→sonnet T=85 gives 0.425 vs sonnet's
0.419 (bootstrap 95% CI [+0.001, +0.011] vs expensive), escalating 60% of
docs at $0.01390/doc anchor-calibrated vs sonnet's $0.01833. Field-level
merge is a wash (±0.004). Two-cheap cross-check is not competitive
(escalates 67–100% of docs). The doc-level oracle is vacuous (escalates
100% — every doc has a wrong field under every cheap model); the per-field
oracle ceiling is +0.054 on CUAD, +0.026 on Kleister, +0.010 on ExtractBench
above the best cascade.

**The cascade does not fix the conflicting stratum.** On CUAD its
conflicting F1 stays at ~0.03, the same as the expensive model (per-field
oracle ceiling 0.02–0.05); on Kleister it recovers the expensive level
(0.48) and no further (ceiling 0.48 — conflicting fails by omission there).
The gains come from the single and identical strata. Routing between two
models cannot fix a stratum where neither model is right — that is the open
problem for the routing half of the paper, not a solved one.

Cost note: $/doc figures are token-reconstruction lower bounds (Nov 22–23
implied total $16.22 vs actual $45.52). Escalation rates are price-free; the
ExtractBench conclusions were verified against the exact Dec 9 anchors
(sonnet $4.62/252, GPT-5 $13.69/252). Scoring artifact found during this run:
flash on ExtractBench is 0.318 deduped vs 0.284 headline — 88 duplicate rows
(many identical false rows) inflate the raw attempted count; routing used
first-row-per-(doc,key) dedup, the validation gate used raw rows.

## RQ3 — Pre-routing vs confidence cascade (offline, Dec 10, 2026)

Simplified Rajendran replication on the same multi-page data: a random-forest
pre-inference router (19 text-only features — length, layout proxies,
money/date/number repetition proxies; never gold or model outputs) predicts
P(doc needs the expensive model), label = expensive doc-F1 exceeds cheap
doc-F1 by > 0.02. Fit on one dataset, tested on another; thresholds selected
on out-of-fold train predictions only (Rajendran Sec V-F no-peek).
Logistic-regression and TF-IDF/LSA routers as baselines. No new API spend.
Script `src/rq3_prerouting.py`; full tables
`results/rq3_prerouting_2026-12-10.md/.json`. Validation: the script
reproduces the cascade point CUAD qwen→gempro T=50 = 0.379 exactly and all 20
deduped baselines to 3 decimals before computing any routing number.

The router does not transfer: cross-dataset AUC 0.47–0.54 (chance) across all
6 directions, vs within-dataset CV AUC ~0.59–0.60 — Rajendran's Sec V-J
non-transfer finding reproduced on multi-page data, and weaker in-domain than
their 0.71–0.91. At deployable (no-peek) thresholds the confidence cascade
meets the quality target genuinely in 26/56 pair-directions vs pre-routing RF
17/56 (LR 23, TF-IDF 9; "genuine" = escalates > 5% of docs and meets target —
hollow meets where always-cheap already meets the target are excluded: RF 4,
LR 3, TF-IDF 7, cascade 9). When pre-routing does meet it, it saves more
(median 25% vs 7%). At the achievable frontier the two tie (RF 25 vs 26 wins,
5 ties). Rajendran's Sec V-E(i) holds with zero exceptions on our data: at
the same signal, pre-routing is strictly cheaper than a same-signal cascade
(49/0/7), because the cascade pays the cheap call on escalated docs. Neither
method fixes the conflicting stratum (tied within ±0.007 at matched cost).

The routing result is therefore the transfer asymmetry — a confidence
threshold travels across datasets, a learned feature mapping does not — not a
cost saving. Limits: text-only features (no image/OCR-confidence features,
unlike Rajendran's 13); both methods evaluated on the same 3 test sets; costs
are token-reconstruction lower bounds.

## RQ3 — Human-in-the-loop routing (offline, Dec 10, 2026)

The industry practice, simulated from stored outputs: keep a prediction when
self-reported confidence is high, route everything below threshold T to a
human (assumed always correct — an upper bound). Two granularities:
field-level (route the field; a routed field is corrected, a spurious key
removed; gold fields never attempted are never surfaced) and doc-level
(route the whole doc; human re-reads it). Thresholds T = 0–100 plus T=101
(route all); routing rule confidence < T, as in the cascade run. Script
`src/rq3_human_routing.py`; full tables
`results/rq3_human_routing_2026-12-10.md/.json`. Validation: raw-row
headline F1s reproduced exactly (CUAD mini 0.310, Kleister flash 0.491,
ExtractBench haiku 0.348); T=0 equals the deduped baseline; at route-all
field-level precision is exactly 1.0 and F1 equals the attempt-coverage
ceiling 2R/(1+R).

At the suggested T=80, field-level review buys little (+0.00–0.17 F1; STP ~0
everywhere): most models almost never report confidence below 80 (mini floor
60, gempro 75 on CUAD), and 70–100% of wrong fields on CUAD/Kleister sit at
conf >= 80. The threshold is a cliff, not a dial — little happens T=50–85,
then a jump at T=90–95. The conflicting stratum is fixable by humans, unlike
by routing between models, but only at T≈95 and only for haiku/mini/gpt5
(CUAD conflicting haiku 0.028→0.632 at 69% routed); gempro/sonnet are
unfixable at any threshold (84%/43% of their CUAD wrong fields sit at
confidence 100). The binding constraint is attempt recall, not confidence:
models never attempt 13–32% of gold fields (CUAD/Kleister) and 22–53%
(ExtractBench), so F1 0.95 is unreachable for every model even at 100% human
review of the model's output, and F1 0.90 only for 6 of 20 combos, all at
100% review. Doc-level review crushes the model cascade at matched rates
(human-doc haiku 0.860/0.951/0.908 vs cascade best 0.386/0.558/0.425) but
costs 60–98% of docs human-reviewed to reach F1 0.90. Confidence quality
ranks models differently from accuracy: qwen (cheapest) has the most usable
signal; gempro (most accurate) the worst — mean confidence gap ~1 point,
35–52% of its confidence-100 rows wrong.

Limits: human-perfect assumption is an upper bound (real reviewers err;
conflicting "right" values can be ambiguous); human cost is time, not
dollars; confidence is self-reported, not calibrated.

## RQ3 — Why models output nothing: the unattempted-field decomposition (offline, Dec 10, 2026)

Across the three datasets, 13–53% of gold fields per model are never
attempted at all — but the cause is usually not the model failing to find a
visible value. Method: each unattempted gold value was matched against the
exact truncated text the model saw (levels: exact → case-insensitive →
normalised → date variants → gapped subsequence → digit-flexible numeric),
then against the full text. Script `src/analyze_unattempted.py`; full tables
`results/unattempted_decomposition_2026-12-10.md/.json`.

On CUAD (1,085 unattempted fields pooled over 7 models), 75.2% are
truncation: the value's first occurrence sits at a median of ~27–36k chars,
far past the 12k-char window; only 23.5% is a value the model saw and did not
emit (concentrated in dates — Expiration Date, Agreement Date, Minimum
Commitment, 72% of all CUAD model fault). On Kleister (4,005 unattempted),
58.3% is truncation, 32.2% is text coverage (the value is absent from the
extracted text entirely — ISO gold dates vs UK text dates, OCR-mangled money
amounts), and only 8.7% is model fault; the stratum split is sharp — the
single stratum fails on coverage (63.0%), while identical (76.7%) and
conflicting (98.2%) fail on truncation, and model fault concentrates in the
identical stratum (21.3%, mostly address sub-fields the model will not split
out of the address block). On ExtractBench (17,454 unattempted), only 6.3%
is model fault and 0.5% is truncation: 53.3% of unattempted fields are gold
values that are not text spans at all (booleans 43.5%, short values 5.5%,
nested dicts 4.3%), 25.0% is whole-doc no-output — 2,608 fields (14.9%) an
OCR-timing artifact (flash/haiku loaded before the wave-2 OCR fill, so those
docs still had near-empty text) and 1,759 fields (10.1%) docs with usable
text that mini/qwen returned nothing for, including 13 docs all four cheap
models fail on, whose cause cannot be recovered from stored data — and a
separate 2,594 fields (14.9%) is coverage. Explicit abstention (empty /
"n/a" prediction) is a property of attempted rows only (qwen ~19% on
CUAD/ExtractBench; GPT-5/gemini ~0) and explains none of the unattempted
fields. Sanity gates: unattempted rates reproduce the human-routing run
exactly (20/20), and 93.7–100% of correctly-attempted normal values are found
in the truncated text, bounding the model-fault undercount at ≤0.22pp.
Implication: on CUAD/Kleister the binding constraint is the 12k window
(raising it to ~32k would recover roughly half the truncated values); on
ExtractBench it is the extraction pipeline and the gold schema itself, not
the models.
