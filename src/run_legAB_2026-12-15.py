#!/usr/bin/env python3
"""Leg A (full-label CUAD cheap-4) + Leg B (enumerate-then-select) Dec 15 2026.
Full documents, no truncation. Per-model spend cap enforced before each doc
(projected = spent + last doc cost; stop if spent > cap). Resume: skip docs
already in output file. Cost from litellm completion_cost, printed per doc.
"""
import argparse, json, os, re, sys, time
from collections import defaultdict
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src")); os.chdir(BASE)
from step1_multipage_smoke import norm, stratum, count_occurrences, parse_json

MODELS = {
 "qwen": "openrouter/qwen/qwen3-235b-a22b-2507",
 "mini": "openrouter/openai/gpt-5-mini",
 "flash": "openrouter/google/gemini-3-flash-preview",
 "haiku": "openrouter/anthropic/claude-haiku-4.5",
 "sonnet": "openrouter/anthropic/claude-sonnet-4.5",
}
SHORT_RULES = {
 "Document Name": "The document's title, exactly as printed.",
 "Parties": "The name(s) of the parties, exactly as printed.",
 "Agreement Date": "The date exactly as printed in the document; do not reformat it.",
 "Effective Date": "The effective date exactly as printed in the document — just the date, do not copy the whole clause around it, and do not reformat it.",
}
CLAUSE = "The full clause text exactly as printed — copy the whole clause."
def rule(lab):
    if lab in SHORT_RULES: return SHORT_RULES[lab]
    if lab == "Minimum Commitment": return CLAUSE + " This is a clause, not just a dollar amount."
    return CLAUSE

def load_all():
    raw = json.load(open("data/test.json")); docs = []
    for i, entry in enumerate(raw["data"]):
        text = " ".join(p.get("context", "") for p in entry["paragraphs"])
        pairs, seen, allans = [], set(), defaultdict(list)
        for para in entry["paragraphs"]:
            for qa in para["qas"]:
                m = re.search(r'related to "([^"]+)"', qa["question"])
                if not m: continue
                lab = m.group(1)
                for a in qa.get("answers") or []:
                    if a.get("text"): allans[lab].append(a["text"])
                if lab in seen or not qa.get("answers"): continue
                seen.add(lab); pairs.append((lab, qa["answers"][0]["text"]))
        docs.append({"doc_id": f"cuad-test-{i}", "text": text, "gold": pairs,
                     "all_answers": dict(allans)})
    return docs

def schema_block(labels):
    lines = [f"- {k}: string — {rule(k)}" for k in labels]
    ex = ('{"fields": [\n    {"key": "example_string_field", "value": "EXAMPLE", "confidence": 90}\n]}')
    return ("FIELD SCHEMA — the value type and shape for each field (types only; no answers):\n"
            + "\n".join(lines)
            + "\n\nExample — DUMMY values only (made up; do NOT copy them; use the document's values):\n" + ex)

def prompt_A(doc):
    labels = sorted({k for k, _ in doc["gold"]})
    return f"""Extract the following fields from this document text.
Return ONLY a JSON object: {{"fields": [{{"key": ..., "value": ..., "confidence": ...}}, ...]}}
- key: one of {', '.join(labels)}.
- value: the value for that field, in the shape given in the FIELD SCHEMA below. Omit a field entirely if it does not appear in the document.
- confidence: probability (0-100) that this value is exactly correct.
{schema_block(labels)}
Document text (full document text):
---
{doc['text']}
---
"""

def clean_fields(doc):
    out = []
    for lab, val in doc["gold"]:
        # Leg B scope: original clean 41 fields (5 labels from 10-label run)
        if lab not in ("Notice Period To Terminate Renewal", "Expiration Date",
                       "Minimum Commitment", "Governing Law",
                       "Termination For Convenience"): continue
        distinct = len({norm(v) for v in doc["all_answers"].get(lab, [])})
        if stratum(count_occurrences(val, doc["text"]), distinct,
                   len(doc["all_answers"].get(lab, []))) == "repeated-conflicting":
            out.append(lab)
    return sorted(set(out))

def prompt_B1(doc, labels):
    return f"""This contract may mention each field below more than once, with different values.
For each field, list EVERY candidate mention in the document that could be that field's value.
Copy each candidate exactly as printed (verbatim), in document order. Do not choose between them yet.
Return ONLY a JSON object: {{"fields": [{{"key": ..., "candidates": ["...", "..."]}}, ...]}}
- key: one of {', '.join(labels)}.
{schema_block(labels)}
Document text (full document text):
---
{doc['text']}
---
"""

def prompt_B2(labels, cand):
    blocks = []
    for lab in labels:
        cs = cand.get(lab, [])
        blocks.append(f"Field: {lab} ({rule(lab)})\nCandidates:\n" +
                      ("\n".join(f"{i+1}. {c}" for i, c in enumerate(cs)) or "(none)"))
    return f"""For each field below, choose the ONE candidate that is the contract's canonical value for that field (the operative one, not a definition, example, recital, or superseded mention).
Return ONLY a JSON object: {{"fields": [{{"key": ..., "value": ..., "confidence": ...}}, ...]}}
- value: copy the chosen candidate exactly, character for character. Omit a field if no candidate fits.
- confidence: probability (0-100) that this value is exactly correct.

{chr(10).join(blocks)}
"""

def call(model, prompt):
    import litellm
    r = litellm.completion(model=model, messages=[{"role": "user", "content": prompt}])
    return r.choices[0].message.content, (litellm.completion_cost(completion_response=r) or 0.0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leg", choices=["A", "B"], required=True)
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--cap", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lo", type=int, default=0); ap.add_argument("--hi", type=int, default=100000)
    args = ap.parse_args()
    if not os.getenv("OPENROUTER_API_KEY"):
        print("FAIL no key"); raise SystemExit(1)
    docs = load_all()[args.lo:args.hi]
    if args.leg == "B":
        docs = [d for d in docs if clean_fields(d)]
        print(f"B docs={len(docs)} fields={sum(len(clean_fields(d)) for d in docs)}", flush=True)
    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            if line.strip(): done.add(json.loads(line)["doc"])
    spent = 0.0; last = 0.0
    with open(args.out, "a") as fout:
        for doc in docs:
            if doc["doc_id"] in done: continue
            if spent > args.cap or (last and spent + last > args.cap * 1.15):
                print(f"CAP STOP spent=${spent:.4f} cap=${args.cap} at {doc['doc_id']}", flush=True); break
            t0 = time.time(); dcost = 0.0
            try:
                if args.leg == "A":
                    text, c = call(MODELS[args.model], prompt_A(doc)); dcost += c
                    fields = parse_json(text)
                    if not fields:
                        text, c = call(MODELS[args.model], prompt_A(doc)); dcost += c
                        fields = parse_json(text)
                    rows = [{"doc": doc["doc_id"], "key": f.get("key",""), "pred": f.get("value",""),
                             "confidence": f.get("confidence")} for f in fields]
                else:
                    labels = clean_fields(doc)
                    text, c = call(MODELS[args.model], prompt_B1(doc, labels)); dcost += c
                    cand = {}
                    for f in parse_json(text):
                        if isinstance(f.get("candidates"), list):
                            cand[f.get("key","")] = [str(x) for x in f["candidates"]]
                    if not cand:  # one retry stage1
                        text, c = call(MODELS[args.model], prompt_B1(doc, labels)); dcost += c
                        for f in parse_json(text):
                            if isinstance(f.get("candidates"), list):
                                cand[f.get("key","")] = [str(x) for x in f["candidates"]]
                    text2, c = call(MODELS[args.model], prompt_B2(labels, cand)); dcost += c
                    fields = parse_json(text2)
                    rows = [{"doc": doc["doc_id"], "key": f.get("key",""), "pred": f.get("value",""),
                             "confidence": f.get("confidence"), "candidates": cand.get(f.get("key",""), [])}
                            for f in fields]
                    # record candidate lists even if stage2 omitted field
                    got = {r["key"] for r in rows}
                    for lab in labels:
                        if lab not in got:
                            rows.append({"doc": doc["doc_id"], "key": lab, "pred": "",
                                         "confidence": None, "candidates": cand.get(lab, []),
                                         "omitted_stage2": True})
            except Exception as e:
                print(f"{doc['doc_id']}: ERROR {type(e).__name__}: {str(e)[:160]}", flush=True)
                continue
            for r in rows: fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout.flush()
            spent += dcost; last = dcost
            print(f"{doc['doc_id']}: ${spent:.4f} total so far, {time.time()-t0:.1f}s rows={len(rows)}", flush=True)
    print(f"total cost=${spent:.4f} -> {args.out}")

if __name__ == "__main__":
    main()
