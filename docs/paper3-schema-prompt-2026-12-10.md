# Schema prompt for Paper 3 extraction runs — design + validation note (Dec 10, 2026)

**Status: PREPARATION ONLY. No model was run, no API call was made ($0).
The schema re-run is NOT authorised yet — this note is the costing +
readiness record for the user's decision.**

## Why

The Nov runs use one prompt template (`src/step1_multipage_smoke.py`,
`PROMPT_TEMPLATE`) that lists only the FIELD KEY NAMES per doc and asks
for JSON `{key, value, confidence}`. It gives no per-field schema: no
value type, no expected shape, no example. The user decided (Dec 10)
this is a major reason scores are low — nested fields score 0, booleans
and unattempted fields suffer — and the prompt must carry the schema.

## What the schema may use — and the leak audit

**ExtractBench** ships a per-doc JSON Schema in the HF dataset column
`data_schema` (38 distinct per-form schemas; `properties` = field name
→ type + description; `$defs` = nested object shapes like `CodedEntry`,
`Party`, `Box12Entry`, `TransactionRow`). Only the TYPE structure is
used: property names, JSON types, `$ref` shapes.

**The descriptions are NOT copied.** Audit (Dec 10, offline, all 252
docs): **1,257 property-description `e.g. '...'` examples and 492
`$defs`-description examples ARE real gold values somewhere in the
split** (e.g. `partnership_ein` description gives `'26-3839121'`,
which is doc 5's gold EIN; `CodedEntry.code` gives `'A'`, `'C'`).
Descriptions are sanitised (all quoted spans stripped) and only two
keyword signals are read from them: the word "date" and the TWO-STATE
marker. `field_rules` is NEVER used: it carries per-field evidence
with the gold value verbatim (quote + value).

**CUAD / Kleister** have no per-field metadata, so their schemas are
fixed tables grounded in a gold-format survey (Dec 10):
- CUAD test102: most labels are full CLAUSE spans, not short values
  (Effective/Expiration Date, Governing Law, Minimum Commitment,
  Termination For Convenience are long clauses). Agreement Date is a
  short date span as printed; Document Name / Parties are short names.
  Minimum Commitment is a clause, NOT a dollar amount.
- Kleister dev-0: money fields are plain numbers (`10348000.00`);
  `report_date` is ISO `YYYY-MM-DD` in gold (440/440) while the printed
  text uses UK dates — so the schema tells the model to convert.

## Schema design (per dataset)

Every field line is `- <field>: <TYPE>. <format rule>`, followed by a
dummy-values-only JSON example (fake field names `example_*_field`,
dummy values `EXAMPLE` / `987654321` / `ZZ`, verified absent from all
gold in all three splits).

- **CUAD (10 fixed labels):** string = "full clause text exactly as
  printed — copy the whole clause, do not extract just the date inside
  it" (Effective/Expiration Date, Governing Law, Notice, Termination,
  Price Restrictions, Minimum Commitment); Agreement Date = "date
  (string) — copy exactly as printed, do not reformat"; Document
  Name / Parties = short string exactly as printed.
- **Kleister (8 fixed keys):** address / charity name / charity
  number = strings exactly as printed; money = "number — plain JSON
  number, no £ sign, no commas"; `report_date` = "date — output as
  YYYY-MM-DD, convert from the printed UK date".
- **ExtractBench (per-doc, from `data_schema`):** boolean → "true or
  false (JSON boolean, not a quoted string); true only if marked/stated,
  false otherwise, including blank" (+ "never return null" when the
  schema says TWO-STATE); string → "copy exactly as printed"; date-named
  strings → "date (string) — copy exactly as printed, do not reformat";
  number → "JSON number, no currency symbols or commas; negative if in
  parentheses or with a minus sign"; array/object `$ref` → "list of
  objects (<Def title>) — each item shaped `{"code": string, "amount":
  number}` (rendered recursively from `$defs`, depth ≤ 2); include every
  row in printed order, null for a blank sub-key.

## Implementation (new code path — in-flight run untouched)

- `src/schema_prompt.py` (new): `CUAD_SCHEMA` / `KLEISTER_SCHEMA`
  tables, `data_schema` type resolver (`_resolve`, `_shape`), per-doc
  `build_schema_block()`, `SCHEMA_PROMPT_TEMPLATE`,
  `build_schema_prompt()`, offline renderer CLI (`--dataset --n --out`).
- `src/step1_multipage_smoke.py`: `run_llm(..., schema=False)` — new
  optional parameter, default off; `PROMPT_TEMPLATE` NOT modified.
  `--schema` CLI flag. Verified: `--dry-run` works, signature shows
  `schema=False`, template contains no FIELD SCHEMA. The in-flight
  cheap-4 job (PID 7336, qwen/ExtractBench) never passes `schema=True`
  and was still running after these edits.
- `src/resume_fulltext.py`: `--schema` flag (default off), passed
  through to `run_llm`. Schema legs must use a `_fulltext_schema`
  `--out` file so the in-flight `_fulltext` files stay intact as the
  no-schema control arm — comparing the two arms isolates the prompt
  effect (same docs, same models, old prompt vs schema prompt).
- `src/validate_schema_prompt.py` (new): offline checks A/B/C (below).

## Validation (offline, $0)

`src/validate_schema_prompt.py` — sample mode (3 docs/dataset) and
`--full` (all 794 docs: CUAD test102 + Kleister dev-0 + ExtractBench
short). **Full run: 794 docs, 0 failures.**

- **A. No gold leak:** no gold VALUE in the schema RULE text or the
  dummy example. Field names, the labels list, `$defs` titles and
  JSON-shape spans are schema vocabulary and are excluded — the first
  full run flagged 3 false positives of exactly that class (gold "Well
  plugged" vs field `p2_date_well_plugged`; gold "owner" vs field
  `p2_adjacent_owners`; gold "Effective Date:" which IS its own field
  name — a degenerate CUAD annotation on doc 91), all resolved by
  scoping the check to rule text + example. Boolean fields: each line
  names BOTH true and false (no privileged value). Dummy tokens verified
  absent from every gold value in all three splits.
- **B. Schema correctness:** Kleister `report_date` → YYYY-MM-DD, money
  → plain JSON number; CUAD Effective Date → "full clause", Minimum
  Commitment → "not just a dollar amount"; ExtractBench nested fields →
  rendered shape equals the shape computed from the doc's `$defs`
  (checked for every array/object field in all 252 docs).
- **C. Dummy example:** present, labelled dummy, fake field names,
  dummy values only.

Schema block size (measured, full splits): CUAD 97,404 chars total
(median 977/doc); Kleister 487,767 (median 1,125/doc); ExtractBench
1,110,544 (median 3,704/doc, max 20,128).

## Cost estimate — schema-prompt full-text re-run

Base = no-truncation pricing note (calibrated); adder = schema-block
input tokens (chars/4 × in-price); max = + output growth if the schema
prompt lifted attempt recall to ~100% everywhere (upper bound, from the
Dec 10 unattempted headroom: CUAD ≤32%, Kleister ≤20%, ExtractBench
≤53% of gold unattempted).

| Model | Calibrated base | + schema input | Schema total | Max (100% attempt) |
|---|---|---|---|---|
| mini | $3.47 | $0.11 | $3.58 | $3.87 |
| qwen | $1.18 | $0.04 | $1.22 | $1.30 |
| flash (3-preview) | $6.70 | $0.21 | $6.91 | $7.44 |
| haiku | $12.26 | $0.42 | $12.68 | $13.18 |
| sonnet | $37.39 | $1.27 | $38.66 | $40.44 |
| gpt-5 | $89.57 | $0.53 | $90.10 | $97.02 |
| gempro (3.1-preview) | $22.18 | $0.29 | $22.47 | $22.84 |
| **Total** | **$172.75** | **$2.87** | **$175.62** | **$186.10** |

- **Cheap-4 schema stage: ~$24.39** (base $23.61 + $0.78 adder) —
  fits the OpenRouter balance remaining after the in-flight cheap-4 run
  finishes (~$86.15 − ~$24 ≈ $62).
- **Expensive-3 schema stage: ~$151.23** (base $149.14 + $2.09 adder,
  max ~$160.30) — needs the ~$100 top-up, same as the pricing note.
- Optional gempro-on-ExtractBench add-on with schema: ~$2.63
  (base ~$2.07 + $0.56 adder) — makes ExtractBench a 7-model table.
- The schema itself is cheap: the $2.87 adder is <2% of the bill. The
  cost is the re-run, not the schema.

## How to run (when authorised)

```
# cheap 4 first, full text, schema prompt, separate outputs:
python run_with_key.py .venv/bin/python src/resume_fulltext.py \
  --dataset cuad --split test --model openrouter/openai/gpt-5-mini --schema \
  --out results/openrouter_openai_gpt-5-mini_test102_fulltext_schema.jsonl
# ... same for qwen / haiku / gemini-3-flash-preview × cuad / kleister / extractbench
# expensive 3 after the top-up; gempro = gemini-3.1-pro-preview (decision pending)
```

Scoring: the existing scorer is unchanged (exact match on `str(value)`),
so nested-list comparison stays order-sensitive; the normalised-match
metric (dates→ISO, money→numeric, nested field-wise) is a separate
step the user chose to compute after the full-text run lands.
