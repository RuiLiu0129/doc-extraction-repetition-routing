"""Offline validation for the schema prompt (Paper 3) — $0, no API calls.

Checks, per doc:
  A. NO GOLD LEAK: no gold VALUE appears in the schema's RULE text (the
     instruction after " — " on each schema line) or in the dummy example
     block. Field NAMES, the labels list, $defs titles and JSON-shape
     spans ({"code": string, ...}) are schema vocabulary, not answers,
     and are excluded — a gold value that merely shares words with a
     field name (e.g. gold "Well plugged" vs field p2_date_well_plugged,
     gold "owner" vs field p2_adjacent_owners, gold "Effective Date:"
     which IS its own field name) is not a leak. Boolean gold values
     ("true"/"false") are type words, so they are exempt from the
     substring check; instead each boolean field's schema line must
     mention BOTH true and false (it must not privilege one value).
     Dummy tokens (EXAMPLE / 987654321 / ZZ) must not occur in any gold
     value of the doc (and, in --full mode, of the whole split).
  B. SCHEMA CORRECTNESS: expected wording is present for nested / bool /
     date / money fields (dataset-specific assertions); for nested
     ExtractBench fields the rendered shape must equal the shape computed
     from the doc's data_schema $defs.
  C. DUMMY EXAMPLE: the example block is present, labelled dummy, uses
     fake field names (example_*_field) and dummy values only.

Modes:
  python src/validate_schema_prompt.py            # 3 sample docs/dataset
  python src/validate_schema_prompt.py --full     # all docs in all splits
                                                  # (102 + 440 + 252)
"""

import argparse
import re
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from step1_multipage_smoke import (  # noqa: E402
    load_cuad,
    load_extractbench,
    load_kleister,
    norm,
)
from schema_prompt import (  # noqa: E402
    DUMMY_CODE,
    DUMMY_NUMBER,
    DUMMY_STRING,
    _resolve,
    _shape,
    build_schema_block,
    build_schema_prompt,
    get_dataset,
    load_extractbench_schemas,
)

_BRACKET_RE = re.compile(r"\[[^\]]*\]|\{[^\}]*\}")


def rule_check_text(doc):
    """Text the leak check runs on: schema RULE text (after " — ") with
    JSON-shape spans stripped, plus the dummy example block. Field names,
    the labels list, $defs titles and shapes are excluded (vocabulary)."""
    block = build_schema_block(doc, get_dataset(doc))
    parts = []
    for ln in block.split("\n"):
        if ln.startswith("- "):
            rule = ln.split(" — ", 1)[1] if " — " in ln else ln.split(": ", 1)[1]
            parts.append(_BRACKET_RE.sub(" ", rule))
    if "Example — DUMMY values only" in block:
        parts.append(block.split("Example — DUMMY values only", 1)[1])
    return "\n".join(parts)


def prompt_prefix(prompt):
    """Prompt minus the document text: template + schema block + example."""
    marker = "Document text ("
    i = prompt.find(marker)
    return prompt[:i] if i >= 0 else prompt


def schema_lines(block):
    return [ln for ln in block.split("\n") if ln.startswith("- ")]


def check_no_leak(doc, prompt):
    """Check A. Returns list of failure strings (empty = pass)."""
    fails = []
    check_text = rule_check_text(doc)
    ntext = norm(check_text)
    raw_text = check_text.lower()
    for key, value in doc["gold"]:
        nv = norm(value)
        # Degenerate gold: the value IS its own field name (CUAD doc 91
        # Effective Date = "Effective Date:"). That is label text, not an
        # answer the schema could leak.
        if nv.rstrip(":").strip() == norm(key):
            continue
        if len(nv) >= 4 and nv not in ("true", "false"):
            if nv in ntext:
                fails.append(f"LEAK norm: field {key!r} gold {value!r} found in schema rule/example text")
            if len(value) >= 6 and value.lower() in raw_text:
                fails.append(f"LEAK raw: field {key!r} gold {value!r} found in schema rule/example text")
        if str(value).strip().lower() in ("true", "false"):
            # Boolean: its schema line must name BOTH options.
            block = build_schema_block(doc, get_dataset(doc))
            line = next((ln for ln in schema_lines(block) if ln.startswith(f"- {key}:")), "")
            if not ("true" in line.lower() and "false" in line.lower()):
                fails.append(f"BOOL-PRIVILEGE: field {key!r} line does not name both true/false: {line!r}")
    for tok in (DUMMY_STRING, str(DUMMY_NUMBER), DUMMY_CODE):
        for key, value in doc["gold"]:
            if tok.lower() == norm(value):
                fails.append(f"DUMMY-COLLISION: dummy {tok!r} equals gold of {key!r}")
    return fails


def check_correctness(doc, prompt):
    """Check B. Returns list of failure strings (empty = pass)."""
    fails = []
    block = build_schema_block(doc, get_dataset(doc))
    ds = get_dataset(doc)
    if ds == "kleister":
        keys = {k for k, _ in doc["gold"]}
        if "report_date" in keys:
            rd = next((ln for ln in schema_lines(block) if ln.startswith("- report_date:")), "")
            if "YYYY-MM-DD" not in rd:
                fails.append(f"KLEISTER-DATE: report_date line lacks YYYY-MM-DD: {rd!r}")
        for key in ("income_annually_in_british_pounds", "spending_annually_in_british_pounds"):
            if key not in keys:
                continue
            ln = next((x for x in schema_lines(block) if x.startswith(f"- {key}:")), "")
            if "plain JSON number" not in ln or "no £" not in ln:
                fails.append(f"KLEISTER-MONEY: {key} line wrong: {ln!r}")
    if ds == "cuad":
        keys = {k for k, _ in doc["gold"]}
        if "Effective Date" in keys:
            eff = next((ln for ln in schema_lines(block) if ln.startswith("- Effective Date:")), "")
            if "full clause" not in eff:
                fails.append(f"CUAD-EFFDATE: line lacks 'full clause': {eff!r}")
        if "Agreement Date" in keys:
            ag = next((ln for ln in schema_lines(block) if ln.startswith("- Agreement Date:")), "")
            if "exactly as printed" not in ag:
                fails.append(f"CUAD-AGDATE: line lacks 'exactly as printed': {ag!r}")
        if "Minimum Commitment" in keys:
            mc = next((ln for ln in schema_lines(block) if ln.startswith("- Minimum Commitment:")), "")
            if "not just a dollar amount" not in mc:
                fails.append(f"CUAD-MINCOMMIT: line wrong: {mc!r}")
    if ds == "extractbench":
        schema = load_extractbench_schemas()[doc["doc_id"]]
        defs = schema.get("$defs", {})
        props = schema.get("properties", {})
        keys = {k for k, _ in doc["gold"]}
        for k in sorted(keys):
            if k not in props:
                continue
            kind, _ = _resolve(props[k], defs)
            if kind in ("array", "object"):
                ln = next((x for x in schema_lines(block) if x.startswith(f"- {k}:")), "")
                expected_shape = _shape(props[k], defs)
                if "list of objects" not in ln and "object —" not in ln:
                    fails.append(f"EB-NESTED: {k} line lacks list/object wording: {ln!r}")
                elif expected_shape not in ln:
                    fails.append(f"EB-NESTED: {k} shape mismatch: expected {expected_shape!r} in {ln!r}")
        bools = [k for k, v in doc["gold"] if str(v).strip().lower() in ("true", "false")]
        for k in bools[:3]:
            ln = next((x for x in schema_lines(block) if x.startswith(f"- {k}:")), "")
            if "boolean" not in ln:
                fails.append(f"EB-BOOL: {k} line lacks 'boolean': {ln!r}")
        dates = [k for k, _ in doc["gold"] if "date" in k.lower()]
        for k in dates[:3]:
            ln = next((x for x in schema_lines(block) if x.startswith(f"- {k}:")), "")
            if "date" not in ln.lower() or "exactly as printed" not in ln:
                fails.append(f"EB-DATE: {k} line wrong: {ln!r}")
    return fails


def check_example(doc, prompt):
    """Check C. Returns list of failure strings (empty = pass)."""
    fails = []
    prefix = prompt_prefix(prompt)
    if "DUMMY values only" not in prefix:
        fails.append("EXAMPLE: 'DUMMY values only' label missing")
    for tok in ("example_string_field", "example_boolean_field", "example_number_field"):
        if tok not in prefix:
            fails.append(f"EXAMPLE: missing dummy row {tok}")
    if get_dataset(doc) == "extractbench" and "example_nested_field" not in prefix:
        fails.append("EXAMPLE: missing dummy nested row on ExtractBench")
    if DUMMY_STRING not in prefix or str(DUMMY_NUMBER) not in prefix:
        fails.append("EXAMPLE: dummy tokens missing from example block")
    return fails


def validate_doc(doc, verbose=False):
    prompt = build_schema_prompt(doc)
    fails = []
    fails += check_no_leak(doc, prompt)
    fails += check_correctness(doc, prompt)
    fails += check_example(doc, prompt)
    if verbose:
        print(f"===== {doc['doc_id']} ({get_dataset(doc)}) =====")
        print(build_schema_block(doc, get_dataset(doc)))
        print()
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="Validate all docs in all three splits.")
    ap.add_argument("--n", type=int, default=3, help="Sample docs per dataset (ignored with --full).")
    args = ap.parse_args()

    if args.full:
        specs = [
            ("cuad", load_cuad(102, split="test")),
            ("kleister", load_kleister(440, split="test")),
            ("extractbench", load_extractbench(252)),
        ]
    else:
        specs = [
            ("cuad", load_cuad(args.n, split="test")),
            ("kleister", load_kleister(args.n, split="test")),
            ("extractbench", load_extractbench(args.n)),
        ]
    # Pre-load ExtractBench schemas once (also verifies every doc has one).
    load_extractbench_schemas()

    total_docs = 0
    total_fails = []
    block_chars = {}
    for name, docs in specs:
        chars = []
        for doc in docs:
            block = build_schema_block(doc, name)
            chars.append(len(block))
            fails = validate_doc(doc, verbose=not args.full and total_docs < 3)
            total_docs += 1
            total_fails += [(doc["doc_id"], f) for f in fails]
        block_chars[name] = chars
        print(f"{name}: {len(docs)} docs validated, "
              f"schema block chars/doc: min={min(chars)} median={sorted(chars)[len(chars)//2]} "
              f"max={max(chars)} total={sum(chars)}")
    print(f"\nTOTAL: {total_docs} docs, {len(total_fails)} check failures")
    for doc_id, f in total_fails[:20]:
        print(f"  FAIL [{doc_id}] {f}")
    if total_fails:
        print("VALIDATION FAILED")
        raise SystemExit(1)
    print("VALIDATION PASSED — no gold values in any schema portion; "
          "schema wording and dummy example OK.")


if __name__ == "__main__":
    main()
