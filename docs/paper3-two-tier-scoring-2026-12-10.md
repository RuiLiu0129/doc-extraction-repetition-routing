# Two-tier scoring: exact vs semantic (Paper 3)

Date: 2026-12-10. Scorer: `src/score_two_tier.py` (new file; the existing
analyzers are untouched). Report: `results/two_tier_2026-12-10.json`.
Offline, $0. This note states both tier definitions precisely.

## Why two tiers

The user defined it: the prompt must state the schema and the answer
format, and the metric must report two tiers — 完全一模一样 (exact) and
语义一样 (semantic). The gap between them quantifies how much of the
failure is formatting vs real error.

## Tier 1 — exact (完全一模一样)

A prediction counts iff it matches gold under the run-time scorer's own
definition: `norm()` equality
(`src/step1_multipage_smoke.py`: lowercase; strip `$`/`£`/commas/
whitespace; a parenthesised number is negative, e.g. `(1,000)` ->
`-1000`; a trailing all-zero decimal is dropped, e.g. `103373.00` ->
`103373`), with per-doc multiset consumption — each gold value can be
matched once, predictions consumed in file order, exactly as `run_llm`
scores at run time.

Implementation: the exact tier uses the stored `correct` flags in the
result files (the run-time scorer's own judgments), so it reproduces the
published headline F1s by construction. An independent recomputation via
`norm()` consumption is reported as a cross-check (`recomp_tp` vs
`flag_tp`, `flag_mismatch` rows).

## Tier 2 — semantic (语义一样)

Same multiset-consumption matching, but gold and prediction are first
passed through `canon()` (same function both sides). A prediction counts
iff its canonical form equals a remaining gold canonical form.

Canonicalisation rules (`canon()`, in order):

- **Empty** — `None`, `""`, whitespace-only -> `("none",)`, which NEVER
  matches anything at the top level (a missing/blank prediction is not
  an answer). Inside a nested structure, `("none",)` equals `("none",)`
  (null/blank sub-keys match each other).
- **Nested values** — lists/dicts (or strings parseable as JSON /
  Python repr) are compared field-wise recursively. Lists are compared
  as ORDER-INSENSITIVE multisets of canonical elements, so a code/amount
  row list matches regardless of row order. Dicts are sorted by key.
  A single scalar NEVER matches a whole list: e.g. gold
  `[{"code": "A", "amount": -5307}, {"code": "C", "amount": 34199}]`
  vs pred `"5,307"` is incorrect under both tiers (no partial-row
  credit; a future refinement could score per-row recall, but that
  changes field-F1 into row-F1 and is not this metric).
- **Booleans** — `true/false/yes/no/checked/unchecked` and checkbox
  marks `X`, `✓`, `✔`, `☑` unify to True/False. Single letters `y`/`n`
  are deliberately NOT bool words (they occur as codes). Real case:
  gold `True`, pred `X` (checkbox mark) or `Yes` — semantic-correct,
  exact-wrong.
- **Dates** — parsed to ISO `YYYY-MM-DD`. Accepted: ISO `2024-07-02`;
  `MM/DD/YYYY`, `MM/DD/YY`, `MM-DD-YY`; `Month D, YYYY`
  (`June 5, 2024`); `D Month YYYY` (`31 March 2016`); ordinals and
  `day of` (`6th day of April, 1999`, `30 day of June 2016`); leading
  `the`/`this`; trailing sentence punctuation (`,` `.` `;` `:`) and a
  dangling open bracket from a truncated annotation span. Numeric dates
  are read MONTH-FIRST (US convention for these datasets); 2-digit
  years pivot at 30 (00–29 -> 20xx, 30–99 -> 19xx). Invalid dates
  (e.g. Feb 30) do not parse. Only the ENTIRE value may be a date: a
  long clause that merely contains a date does not parse, so a bare-date
  prediction never matches a full-clause gold (CUAD `Effective Date`
  gold is often a whole clause; pred `April 1, 1999` stays wrong).
- **Numbers / money** — strip `$`/`£`/`€`, commas, `%`, spaces;
  parenthesised negatives; Unicode minus normalised; trailing sentence
  period stripped; parsed to float, rounded to 2 decimals. So
  `$1,000` = `1000` = `1000.00`, `(1,000)` = `-1000`,
  `33.3333333%` = `33.3333333` (the computed-percentage case).
  A value that is not a whole number after stripping (e.g. EIN
  `26-1287244`, phone `(405) 552-6137`, well code `1W`) falls through
  to string comparison.
- **Strings** — lowercase, accents folded, ALL punctuation removed,
  whitespace collapsed. So `L.L.C.` = `LLC`,
  `Cheltenham Ladies' College` = `Cheltenham Ladies College`,
  `26-1287244` = `26 1287244` (hyphen vs space no longer matters).

## What the semantic tier does NOT do

- No fuzzy / edit-distance matching. OCR errors in the gold or the
  prediction stay wrong (e.g. pred `Archer County Reg.` vs gold
  `Arche4 County Reg.` — an OCR `r`/`4` confusion — is wrong under
  both tiers). A third "fuzzy" tier could be defined, but the user
  defined two.
- No partial credit inside a field (see nested rule above).
- No re-interpretation of the question: a date extracted from inside a
  clause is not the clause; a single amount is not the whole table.

## Matching mechanics (both tiers)

- One row per predicted field, in file order. A predicted `(key,
  canonical-value)` consumes one matching gold entry for that doc;
  a second identical prediction does not score again.
- A key the model hallucinated (not in gold) can never match.
- Micro-F1 per tier: P = TP / rows attempted, R = TP / ngold,
  F1 = harmonic mean. Per-stratum F1 uses stratum-attempted as the
  precision denominator and stratum gold as the recall denominator;
  strata are assigned exactly as `run_llm` assigns them (per
  (doc, key): max normalised occurrences over that key's gold values
  + `field_stats`).
- `rescued` = semantic TP − exact TP (rows the format fix saves);
  `lost` = exact-correct but semantic-incorrect rows (a canon-bug
  signal — should be 0 on clean data; see validation).

## Recall denominators (important)

- 12k-baseline files: CUAD 605, Kleister 3423, ExtractBench **7383**
  (the denominators the published F1s were computed against).
- `_fulltext` / `_fulltext_schema` files: CUAD 605, Kleister 3423,
  ExtractBench **7440** (the current loader total). Auto-detected from
  the filename (`_fulltext` in the name); override with `--ngold`.
- The 57-field difference is real and documented, not a bug in this
  scorer: the Nov 23 analyzer counted 7,383 ExtractBench gold fields;
  the loader as of Dec 10 counts 7,440, and the gold VALUES changed
  too — all 252 docs have rows in the 12k files, so no doc was skipped.
  Evidence from the flag-vs-recomputation cross-check (10–20 rows per
  ExtractBench leg): run-time gold `CASTLE HILL` vs current gold
  `CASTLEHILL`; run-time `12/13/09` vs current `12/18/09`; gold fields
  present at run time (`disposal_well_lease_and_well_no` on docs 77–79)
  absent from the current loader; and the reverse
  (`P.O.Box 1330`, `713-520-1555`, `XXX-XX-XXXX` match current gold
  but were incorrect at run time). The Nov 23 runs used loader code
  that predates the Nov 24 commit, so the run-time gold is not
  recoverable from the repo. Consequence: the exact tier (flag-based)
  is authoritative for the published numbers; the semantic tier on 12k
  files is computed against CURRENT gold, so its gap carries ~10–20
  rows/leg of gold-drift noise (bounded at ~±0.005 F1 — far smaller
  than the reported gaps). On `_fulltext` files there is no drift:
  recomputation agrees with the flags exactly (mismatch 0 on every
  leg scored so far).

## Validation (12k outputs, diagnostic only — NOT final results)

Exact-tier gate: all 19 legs reproduce their recorded F1 within
0.0004 (tolerance 0.001). The 7 gate values the task named:
CUAD mini 0.310 ✓, Kleister flash 0.491 ✓, ExtractBench haiku
0.348 ✓, CUAD gempro 0.381 ✓, Kleister gempro 0.563 ✓,
ExtractBench sonnet 0.419 ✓, ExtractBench gpt-5 0.412 ✓.
Recomputation cross-check: CUAD/Kleister mismatch 0 on every leg;
ExtractBench mismatch 10–20/leg, all explained by the gold drift
above (never a norm() discrepancy). `lost` = 0 on CUAD and Kleister
after two canon fixes found by auditing lost rows (trailing commas
breaking date parse; a dangling `(` from a truncated gold span);
ExtractBench `lost` 8–15/leg is the same gold drift, not a canon bug.

| dataset | model | exact F1 | semantic F1 | gap | rescued |
|---|---|---:|---:|---:|---:|
| CUAD | flash | 0.342 | 0.361 | +0.019 | 10 |
| CUAD | gempro | 0.381 | 0.412 | +0.030 | 16 |
| CUAD | gpt5 | 0.375 | 0.416 | +0.041 | 21 |
| CUAD | haiku | 0.353 | 0.375 | +0.022 | 12 |
| CUAD | mini | 0.310 | 0.360 | +0.050 | 26 |
| CUAD | qwen | 0.334 | 0.350 | +0.016 | 9 |
| CUAD | sonnet | 0.370 | 0.383 | +0.013 | 7 |
| ExtractBench | flash | 0.284 | 0.320 | +0.035 | 232 |
| ExtractBench | gpt5 | 0.412 | 0.462 | +0.049 | 287 |
| ExtractBench | haiku | 0.348 | 0.405 | +0.057 | 310 |
| ExtractBench | mini | 0.322 | 0.355 | +0.033 | 188 |
| ExtractBench | qwen | 0.307 | 0.350 | +0.043 | 282 |
| ExtractBench | sonnet | 0.419 | 0.489 | +0.070 | 433 |
| Kleister | flash | 0.491 | 0.610 | +0.119 | 379 |
| Kleister | gempro | 0.563 | 0.682 | +0.118 | 376 |
| Kleister | gpt5 | 0.556 | 0.679 | +0.123 | 382 |
| Kleister | haiku | 0.548 | 0.679 | +0.131 | 412 |
| Kleister | mini | 0.514 | 0.620 | +0.106 | 334 |
| Kleister | qwen | 0.506 | 0.630 | +0.124 | 397 |
| Kleister | sonnet | 0.547 | 0.677 | +0.130 | 413 |

Reading the gaps (12k diagnostic only):

- **Kleister, +0.11–0.13 everywhere** — the gap is almost entirely
  `report_date`: gold is ISO (`2018-07-31`), models output UK dates
  (`31st July 2018`), which exact-match scores 0/440. Semantic
  rescues ~330–410 rows/model. Stratum view (haiku): single-stratum
  F1 0.333 -> 0.583, while repeated-identical barely moves
  (0.825 -> 0.826) and conflicting does not move at all (0.456) —
  the format problem lives in single-occurrence fields, not in the
  repetition strata.
- **ExtractBench, +0.03–0.07** — booleans (`X`/`Yes` vs `True`),
  computed percentages (`33.3333333%` vs `33.3333333`), hyphen/space
  and punctuation variants. Sonnet gains most (+0.070). Stratum view
  (sonnet): single 0.353 -> 0.423, identical 0.745 -> 0.815.
- **CUAD, +0.01–0.05** — mostly date-format variants (`6th day of
  April, 1999` vs `this 6th day of April, 1999`, trailing commas).
  Conflicting barely moves (mini 0.014 -> 0.029): the conflicting
  failure is a real reasoning failure, not formatting.

## Usage

```
.venv/bin/python src/score_two_tier.py            # all 12k files + gate
.venv/bin/python src/score_two_tier.py --files results/<model>_<split>_fulltext.jsonl [...]
.venv/bin/python src/score_two_tier.py --files results/<model>_<split>_fulltext_schema.jsonl [...]
```

Dataset and variant are auto-detected from the filename
(`test102`/`kleister-dev0`/`extractbench-short`;
`_fulltext` in the name -> fulltext denominators); `--dataset` /
`--variant` / `--ngold` override. The real computation happens on
the schema-prompt full-text outputs when they land; the 12k numbers
above are a validation diagnostic only.
