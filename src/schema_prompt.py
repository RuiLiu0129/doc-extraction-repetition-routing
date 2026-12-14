"""Schema-aware prompt builder for Paper 3 extraction runs (Dec 10, 2026).

NEW code path. The Nov runs use a single prompt template
(step1_multipage_smoke.PROMPT_TEMPLATE) that lists only the FIELD KEY NAMES
for each doc and asks for JSON {key, value, confidence} — no per-field
schema: no value type, no expected shape, no example. The user decided
that is a major reason scores are low (nested fields score 0, booleans and
unattempted fields suffer) and the prompt must carry the schema.

This module adds the schema WITHOUT touching the existing template or the
default behaviour of run_llm:
  - run_llm(..., schema=False) is unchanged; pass schema=True (or the
    --schema CLI flag) to use build_schema_prompt() instead.
  - A cheap-4 full-text re-run is in flight using the current code; it
    never passes schema=True, so it is unaffected even if this module is
    re-imported mid-run.

Schema sources (types and shapes only — NEVER gold values):
  - CUAD: fixed 10-label table, grounded in the CUAD gold format survey
    (Dec 10): most labels are full CLAUSE spans, not short values;
    Agreement Date is a short date span as printed; Minimum Commitment
    is a clause, not a dollar amount.
  - Kleister: fixed 8-key table, grounded in the dev-0 gold survey:
    money fields are plain numbers, report_date is ISO YYYY-MM-DD in
    gold (440/440) while the printed text uses UK dates, so the schema
    tells the model to convert to YYYY-MM-DD.
  - ExtractBench: per-doc JSON Schema from the HF dataset's `data_schema`
    column (38 distinct per-form schemas). Only the TYPE structure is
    used: property names, JSON types, $ref object shapes. The schema
    `description` fields are NOT copied: an audit (Dec 10) found 1,257
    property-description `e.g. '...'` examples and 492 $defs-description
    examples that ARE real gold values somewhere in the split, so every
    description is sanitised (quoted examples stripped) and only
    keyword signals are read from it (the word "date", the TWO-STATE
    marker). `field_rules` is NEVER used: it carries per-field evidence
    with the gold value verbatim (quote + value).

Dummy values in the example block (EXAMPLE / 987654321 / ZZ) were
verified absent from every gold value in all three splits
(see src/validate_schema_prompt.py). The JSON example uses fake field
names (example_*_field) so no dummy value is ever associated with a
real field.
"""

import json
import os
import re

# ---------------------------------------------------------------------------
# Dummy values for the prompt's JSON example. Verified absent from all gold
# values in CUAD test102, Kleister dev-0 and ExtractBench short (see
# src/validate_schema_prompt.py). Never replace these with real values.
# ---------------------------------------------------------------------------
DUMMY_STRING = "EXAMPLE"
DUMMY_NUMBER = 987654321
DUMMY_CODE = "ZZ"

# ---------------------------------------------------------------------------
# Fixed schemas: CUAD (10 labels) and Kleister (8 keys).
# (type word, format rule) per field.
# ---------------------------------------------------------------------------
CUAD_SCHEMA = {
    "Document Name": (
        "string",
        "The document's title, exactly as printed.",
    ),
    "Parties": (
        "string",
        "The name(s) of the parties, exactly as printed.",
    ),
    "Agreement Date": (
        "date (string)",
        "The date exactly as printed in the document; do not reformat it.",
    ),
    "Effective Date": (
        "string",
        "The full clause text exactly as printed — copy the whole clause, "
        "do not extract just the date inside it.",
    ),
    "Expiration Date": (
        "string",
        "The full clause text exactly as printed — copy the whole clause, "
        "do not extract just the date inside it.",
    ),
    "Governing Law": (
        "string",
        "The full governing-law clause exactly as printed.",
    ),
    "Notice Period To Terminate Renewal": (
        "string",
        "The full clause text exactly as printed.",
    ),
    "Termination For Convenience": (
        "string",
        "The full clause text exactly as printed.",
    ),
    "Price Restrictions": (
        "string",
        "The full clause text exactly as printed.",
    ),
    "Minimum Commitment": (
        "string",
        "The full clause text exactly as printed — this is a clause, "
        "not just a dollar amount.",
    ),
}

KLEISTER_SCHEMA = {
    "address__post_town": (
        "string",
        "Town name, exactly as printed.",
    ),
    "address__postcode": (
        "string",
        "UK postcode, exactly as printed.",
    ),
    "address__street_line": (
        "string",
        "Street address, exactly as printed.",
    ),
    "charity_name": (
        "string",
        "Charity name, exactly as printed.",
    ),
    "charity_number": (
        "string",
        "Registration number, digits exactly as printed.",
    ),
    "income_annually_in_british_pounds": (
        "number",
        "Annual income in GBP. Output as a plain JSON number with no "
        "£ sign and no commas.",
    ),
    "spending_annually_in_british_pounds": (
        "number",
        "Annual spending in GBP. Output as a plain JSON number with no "
        "£ sign and no commas.",
    ),
    "report_date": (
        "date",
        "Output as YYYY-MM-DD. Convert from the date as printed in the "
        "document (UK day-month-year order) into YYYY-MM-DD.",
    ),
}

FORM990_SCHEMA = {
    "organization_name": (
        "string",
        "The organization's name, exactly as printed.",
    ),
    "ein": (
        "string",
        "Employer identification number, in the printed XX-XXXXXXX format.",
    ),
    "tax_period_end": (
        "date",
        "Output as YYYY-MM-DD. Convert from the tax-year ending date "
        "printed in the form header.",
    ),
    "contributions_and_grants_current_year": (
        "number",
        "Part I, line 8, CURRENT year column. Plain JSON number, no "
        "commas or $ sign. Do not return the prior-year column value.",
    ),
    "program_service_revenue_current_year": (
        "number",
        "Part I, line 9, CURRENT year column. Plain JSON number. "
        "Do not return the prior-year column value.",
    ),
    "total_revenue_current_year": (
        "number",
        "Part I, line 12, CURRENT year column. Plain JSON number. "
        "Do not return the prior-year column value.",
    ),
    "total_expenses_current_year": (
        "number",
        "Part I, line 18, CURRENT year column. Plain JSON number. "
        "Do not return the prior-year column value.",
    ),
    "total_assets_end_of_year": (
        "number",
        "Part I, line 20 / Part X, line 16, END of year column. Plain "
        "JSON number. Do not return the beginning-of-year value.",
    ),
    "total_liabilities_end_of_year": (
        "number",
        "Part I, line 21 / Part X, line 26, END of year column. Plain "
        "JSON number. Do not return the beginning-of-year value.",
    ),
    "net_assets_end_of_year": (
        "number",
        "Part I, line 22 / Part X, line 32, END of year column. Plain "
        "JSON number. Do not return the beginning-of-year value.",
    ),
    "total_fundraising_expenses": (
        "number",
        "Part I, line 16b (Part IX, column (D), line 25). Plain JSON number.",
    ),
    "employee_count": (
        "number",
        "Part I, line 5: total number of individuals employed. Plain JSON number.",
    ),
    "top_officer_reportable_compensation": (
        "number",
        "The largest reportable compensation from the organization "
        "(Part VII, Section A, column (D)) among listed officers. "
        "Plain JSON number; not the Schedule J total.",
    ),
}

# ---------------------------------------------------------------------------
# ExtractBench: render a schema line per field from the doc's data_schema.
# ---------------------------------------------------------------------------

_QUOTED_RE = re.compile(r"'[^']*'|\"[^\"]*\"")


def _sanitised_description(prop):
    """Description with every quoted span removed.

    The schema descriptions embed real gold values as `e.g. '...'` /
    `Example: '...'` examples (1,257 property + 492 $defs hits in the
    split audit), so no description text is ever copied into a prompt.
    What survives here is used only for keyword checks ("date",
    "TWO-STATE") — never for wording.
    """
    return _QUOTED_RE.sub(" ", prop.get("description") or "")


def _resolve(prop, defs):
    """Resolve a JSON-Schema property to (kind, ref_name).

    kind in: boolean, string, number, integer, array, object, unknown.
    ref_name is the $defs entry for array items / object refs, else None.
    `null` branches in anyOf are ignored (a missing value is handled by
    omitting the field, per the prompt's top-level rule).
    """
    if not isinstance(prop, dict):
        return "unknown", None
    if "$ref" in prop:
        name = prop["$ref"].rsplit("/", 1)[-1]
        return "object", name
    if "anyOf" in prop:
        kinds = []
        ref = None
        for opt in prop["anyOf"]:
            k, r = _resolve(opt, defs)
            if k == "unknown":
                continue
            if k == "null":
                continue
            kinds.append(k)
            ref = ref or r
        if not kinds:
            return "unknown", None
        if len(set(kinds)) == 1:
            return kinds[0], ref
        return kinds[0], ref
    t = prop.get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), "unknown")
    if t == "array":
        items = prop.get("items") or {}
        _, ref = _resolve(items, defs)
        return "array", ref
    if t == "object":
        return "object", None
    if t in ("boolean", "string", "number", "integer"):
        return t, None
    if t == "null":
        return "null", None
    return "unknown", None


def _shape(prop, defs, depth=0):
    """Compact JSON-shape string for a nested type, e.g.
    {"code": string, "amount": number}. Depth-capped at 2; deeper
    nesting renders as `object`. Unwraps anyOf/$ref first."""
    if isinstance(prop, dict) and "anyOf" in prop:
        nonnull = [o for o in prop["anyOf"] if o != {"type": "null"}]
        prop = nonnull[0] if nonnull else {}
    kind, ref = _resolve(prop, defs)
    if kind == "array":
        items = prop.get("items") or {}
        # anyOf-wrapped items
        if "anyOf" in items:
            items = next(
                (o for o in items["anyOf"] if "$ref" in o or o.get("type") == "object"),
                {},
            )
        inner = _shape(items, defs, depth + 1) if depth < 2 else "object"
        return f"[{inner}]"
    if kind == "object":
        target = None
        if ref and ref in defs:
            target = defs[ref]
        elif isinstance(prop.get("properties"), dict):
            target = prop
        if target is None or depth >= 2:
            return "object"
        parts = []
        for sub, subprop in (target.get("properties") or {}).items():
            skind, _ = _resolve(subprop, defs)
            if skind in ("array", "object"):
                parts.append(f'"{sub}": {_shape(subprop, defs, depth + 1)}')
            elif skind == "unknown":
                parts.append(f'"{sub}": string')
            elif skind == "string" and "date" in sub.lower():
                parts.append(f'"{sub}": date')
            else:
                parts.append(f'"{sub}": {skind}')
        return "{" + ", ".join(parts) + "}"
    return kind


def _extractbench_field_line(field, prop, defs):
    """One schema line for an ExtractBench field: `- name: TYPE. Rule`."""
    kind, ref = _resolve(prop, defs)
    desc = _sanitised_description(prop)
    if kind == "boolean":
        rule = (
            "boolean — output true or false (JSON boolean, not a quoted "
            "string). True only if the document marks or states it; false "
            "otherwise, including blank."
        )
        if "TWO-STATE" in (prop.get("description") or ""):
            rule += " This is a two-state checkbox: never return null."
        return f"- {field}: {rule}"
    if kind == "string":
        if "date" in field.lower() or "date" in desc.lower():
            return (
                f"- {field}: date (string) — copy the date exactly as "
                "printed in the document; do not reformat it."
            )
        return f"- {field}: string — copy the text exactly as printed in the document."
    if kind in ("number", "integer"):
        return (
            f"- {field}: number — output as a JSON number with no currency "
            "symbols or commas; negative if the printed amount is in "
            "parentheses or has a minus sign."
        )
    if kind == "array":
        shape = _shape(prop, defs)
        title = ""
        if ref and ref in defs and defs[ref].get("title"):
            title = f" ({defs[ref]['title']})"
        return (
            f"- {field}: list of objects{title} — output a JSON list; each "
            f"item is an object shaped {shape}. Include every row in the "
            "order printed; use null for a sub-key that is blank."
        )
    if kind == "object":
        shape = _shape(prop, defs)
        return (
            f"- {field}: object — output a JSON object shaped {shape}; "
            "use null for a sub-key that is blank."
        )
    return f"- {field}: string — copy the text exactly as printed in the document."


# ---------------------------------------------------------------------------
# ExtractBench data_schema loading (HF cache; offline).
# ---------------------------------------------------------------------------
_EXTRACTBENCH_SCHEMAS = None


def load_extractbench_schemas():
    """{doc_id: parsed data_schema} for the 252-doc short split.

    Loaded once per process from the cached HF dataset
    (llamaindex/ExtractBench, split short). Raises a clear error if a
    doc has no data_schema — a schema prompt cannot be built without it.
    """
    global _EXTRACTBENCH_SCHEMAS
    if _EXTRACTBENCH_SCHEMAS is not None:
        return _EXTRACTBENCH_SCHEMAS
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from datasets import load_dataset

    ds = load_dataset("llamaindex/ExtractBench", split="short")
    out = {}
    for i in range(len(ds)):
        raw = ds[i].get("data_schema") or ""
        if not raw:
            raise ValueError(f"extractbench-short-{i}: no data_schema in HF row")
        out[f"extractbench-short-{i}"] = json.loads(raw)
    _EXTRACTBENCH_SCHEMAS = out
    return out


# ---------------------------------------------------------------------------
# Block + prompt builders.
# ---------------------------------------------------------------------------

def get_dataset(doc):
    """Dataset for a doc dict, from its doc_id prefix (cuad- / kleister- /
    extractbench-), as set by the loaders in step1_multipage_smoke."""
    doc_id = doc.get("doc_id", "")
    for prefix, name in (
        ("cuad-", "cuad"),
        ("kleister-", "kleister"),
        ("extractbench-", "extractbench"),
        ("form990-", "form990"),
    ):
        if doc_id.startswith(prefix):
            return name
    raise ValueError(f"cannot infer dataset from doc_id {doc_id!r}")


def build_schema_block(doc, dataset=None):
    """FIELD SCHEMA block for one doc: one type+shape line per gold field,
    plus a dummy-values-only JSON example. Contains no gold values."""
    dataset = dataset or get_dataset(doc)
    labels = sorted({k for k, _ in doc["gold"]})
    if dataset == "cuad":
        table = CUAD_SCHEMA
        lines = [f"- {k}: {table[k][0]} — {table[k][1]}" for k in labels if k in table]
        missing = [k for k in labels if k not in table]
    elif dataset == "kleister":
        table = KLEISTER_SCHEMA
        lines = [f"- {k}: {table[k][0]} — {table[k][1]}" for k in labels if k in table]
        missing = [k for k in labels if k not in table]
    elif dataset == "form990":
        table = FORM990_SCHEMA
        lines = [f"- {k}: {table[k][0]} — {table[k][1]}" for k in labels if k in table]
        missing = [k for k in labels if k not in table]
    elif dataset == "extractbench":
        schema = load_extractbench_schemas()[doc["doc_id"]]
        defs = schema.get("$defs", {})
        props = schema.get("properties", {})
        lines, missing = [], []
        for k in labels:
            if k in props:
                lines.append(_extractbench_field_line(k, props[k], defs))
            else:
                missing.append(k)
                lines.append(
                    f"- {k}: string — copy the text exactly as printed in the document."
                )
    else:
        raise ValueError(f"unknown dataset {dataset!r}")
    if missing:
        # Fail loud in the log; the fallback line above keeps the run going.
        print(f"WARNING {doc['doc_id']}: {len(missing)} field(s) not in schema table: {missing}")
    example_rows = [
        '{"key": "example_string_field", "value": "%s", "confidence": 90}' % DUMMY_STRING,
        '{"key": "example_boolean_field", "value": true, "confidence": 90}',
        '{"key": "example_number_field", "value": %d, "confidence": 90}' % DUMMY_NUMBER,
    ]
    if dataset == "extractbench":
        example_rows.append(
            '{"key": "example_nested_field", "value": [{"code": "%s", "amount": %d}], "confidence": 90}'
            % (DUMMY_CODE, DUMMY_NUMBER)
        )
    example = '{"fields": [\n    ' + ",\n    ".join(example_rows) + "\n]}"
    block = (
        "FIELD SCHEMA — the value type and shape for each field "
        "(types only; no answers):\n"
        + "\n".join(lines)
        + "\n\nExample — DUMMY values only (made up; do NOT copy them; "
        "use the document's values):\n"
        + example
    )
    return block


SCHEMA_PROMPT_TEMPLATE = """Extract the following fields from this document text.
Return ONLY a JSON object: {{"fields": [{{"key": ..., "value": ..., "confidence": ...}}, ...]}}
- key: one of {labels}.
- value: the value for that field, in the shape given in the FIELD SCHEMA below. Omit a field entirely if it does not appear in the document.
- confidence: probability (0-100) that this value is exactly correct.
{schema_block}
Document text ({text_label}):
---
{text}
---
"""


def build_schema_prompt(doc, max_chars=1000000000, dataset=None):
    """Full schema prompt for one doc. max_chars=None or >= 1e8 means full
    text (no truncation), matching run_llm's convention."""
    dataset = dataset or get_dataset(doc)
    labels = sorted({k for k, _ in doc["gold"]})
    text_label = (
        "full document text"
        if max_chars is None or max_chars >= 10**8
        else f"truncated to {max_chars} characters"
    )
    return SCHEMA_PROMPT_TEMPLATE.format(
        labels=", ".join(labels),
        schema_block=build_schema_block(doc, dataset),
        text_label=text_label,
        text=doc["text"][:max_chars],
    )


def main():
    """Offline prompt renderer (no API calls): render schema prompts for
    the first N docs of a dataset and write them to --out for inspection.
    Usage: python src/schema_prompt.py --dataset extractbench --n 3
        --out /tmp/schema_prompts_extractbench.txt
    """
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cuad", "kleister", "extractbench"], default="extractbench")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--split", choices=["train", "test"], default="test")
    ap.add_argument("--max-chars", type=int, default=1000000000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import step1_multipage_smoke as s

    if args.dataset == "extractbench":
        docs = s.load_extractbench(args.n)
    elif args.dataset == "cuad":
        docs = s.load_cuad(args.n, split=args.split)
    else:
        docs = s.load_kleister(args.n, split=args.split)
    rendered = []
    for d in docs:
        rendered.append(f"===== {d['doc_id']} =====\n" + build_schema_prompt(d, max_chars=args.max_chars))
    text = "\n\n".join(rendered)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text)
        print(f"wrote {len(docs)} schema prompts -> {args.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
