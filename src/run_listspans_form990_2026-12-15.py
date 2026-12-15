#!/usr/bin/env python3
"""Dec 15 2026 (evening) approved legs, hard cap $10 total across all legs.

1. list    : CUAD list-of-spans prompt, cheap-4, 41 labels (40 prompted),
             102 docs, full text. Same labels/rules as Leg A; output is a
             LIST of verbatim spans per label.
2. finish  : Form 990 unlabelled, remaining 30 filings (form990-170..199),
             cheap-4; appends to existing unlabelled outputs (resume skips
             the first 170 already present).
3. swapped : Form 990 unlabelled with adjacent prior/current (BOY/EOY)
             line pairs swapped so current/end comes FIRST, labels still
             stripped; first 170 filings, cheap-4.

Shared spend file (flock) across parallel model processes; a process stops
before a new doc once global spend > --stop-at. Full documents, no truncation.
"""
import argparse, fcntl, importlib.util, json, os, re, sys, time
from collections import Counter

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src")); os.chdir(BASE)
from step1_multipage_smoke import norm, stratum, count_occurrences, parse_json, load_form990
from schema_prompt import build_schema_prompt

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod
ab = _load("ab", "src/run_legAB_2026-12-15.py")          # load_all, rule, schema_block
fu = _load("fu", "src/run_form990_unlabelled_2026-12-15.py")  # unlabel

MODELS = {k: ab.MODELS[k] for k in ("qwen", "mini", "flash", "haiku")}
PHRASE = fu.PHRASE

def spend_add(path, amount):
    with open(path, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.seek(0)
        total = float(fh.read().strip() or 0) + amount
        fh.seek(0); fh.truncate()
        fh.write(f"{total:.6f}\n"); fh.flush()
        fcntl.flock(fh, fcntl.LOCK_UN)
    return total

def spend_read(path):
    try:
        with open(path) as fh:
            return float(fh.read().strip() or 0)
    except FileNotFoundError:
        return 0.0

def call(model, prompt):
    import litellm
    r = litellm.completion(model=model, messages=[{"role": "user", "content": prompt}])
    return r.choices[0].message.content, (litellm.completion_cost(completion_response=r) or 0.0)

# ---------- leg 1: list of spans ----------
def prompt_list(doc):
    labels = sorted({k for k, _ in doc["gold"]})
    lines = [f"- {k}: list of strings — every passage in the document that expresses "
             f"this field; each span must follow: {ab.rule(k)}" for k in labels]
    ex = ('{"fields": [\n    {"key": "example_string_field", '
          '"values": ["EXAMPLE SPAN ONE", "EXAMPLE SPAN TWO"], "confidence": 90}\n]}')
    schema = ("FIELD SCHEMA — the value type and shape for each field (types only; no answers):\n"
              + "\n".join(lines)
              + "\n\nExample — DUMMY values only (made up; do NOT copy them; use the document's values):\n" + ex)
    return f"""Extract the following fields from this document text.
A field may be expressed by more than one passage in the document. For each field, list EVERY passage that expresses that field, each copied exactly as printed (verbatim), in document order. Do not merge separate passages into one span, and do not repeat the same passage twice.
Return ONLY a JSON object: {{"fields": [{{"key": ..., "values": [...], "confidence": ...}}, ...]}}
- key: one of {', '.join(labels)}.
- values: a list of spans for that field, in the shape given in the FIELD SCHEMA below. Omit a field entirely if it does not appear in the document.
- confidence: probability (0-100) that this list is exactly correct.
{schema}
Document text (full document text):
---
{doc['text']}
---
"""

# ---------- leg 3: swapped columns ----------
def role_of(line):
    if ": " not in line:
        return None
    lab = line.split(": ", 1)[0].lower()
    for r in ("prior year", "current year", "beginning of year", "end of year"):
        if r in lab:
            return r
    return None

def base_of(line):
    return PHRASE.sub("", line.split(": ", 1)[0]).strip()

def swap_pairs(text):
    """Swap every adjacent (prior,current)/(beginning,end) same-base line
    pair so current/end comes first. Returns (text, n_swapped)."""
    lines = text.split("\n"); out = []; i = 0; n = 0
    while i < len(lines):
        if i + 1 < len(lines):
            r1, r2 = role_of(lines[i]), role_of(lines[i + 1])
            if (r1, r2) in (("prior year", "current year"),
                            ("beginning of year", "end of year")) \
                    and base_of(lines[i]) == base_of(lines[i + 1]):
                out += [lines[i + 1], lines[i]]; i += 2; n += 1; continue
        out.append(lines[i]); i += 1
    return "\n".join(out), n

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leg", choices=["list", "finish", "swapped"], required=True)
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--out")
    ap.add_argument("--spend-file", default="logs/dec15b_spend.txt")
    ap.add_argument("--stop-at", type=float, default=9.85)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--lo", type=int, default=0)
    ap.add_argument("--hi", type=int, default=100000)
    ap.add_argument("--skip-file", action="append", default=[])
    args = ap.parse_args()

    if args.leg == "list":
        docs = ab.load_all()
        for d in docs:
            d["prompt_text"] = None
    else:
        n = 200 if args.leg == "finish" else 170
        docs = load_form990(n)
        tot_swap = 0
        for d in docs:
            if args.leg == "swapped":
                swapped, ns = swap_pairs(d["text"]); tot_swap += ns
                d["prompt_text"], _ = fu.unlabel(swapped)
            else:
                d["prompt_text"], _ = fu.unlabel(d["text"])
        if args.dry_run:
            print(f"{args.leg}: docs={len(docs)} pairs_swapped={tot_swap}")
            bad = [l for d in docs for l in d["prompt_text"].split("\n")
                   if ": " in l and PHRASE.search(l.split(": ", 1)[0])]
            print(f"remaining suffixed lines: {len(bad)}")
            d0 = docs[0]
            print("--- sample form990-0 lines 5-25 ---")
            for l in d0["prompt_text"].split("\n")[5:25]:
                print(l)
            return
    if args.dry_run:
        d0 = docs[0]
        print(f"list: docs={len(docs)} labels/doc example={len(d0['gold'])}")
        print(prompt_list(d0)[:1500])
        return

    done = set()
    for path in [args.out] + args.skip_file:
        if path and os.path.exists(path):
            for line in open(path):
                if line.strip():
                    done.add(json.loads(line)["doc"])
    todo = [d for d in docs[args.lo:args.hi] if d["doc_id"] not in done]
    print(f"{args.leg}/{args.model}: done={len(done)} todo={len(todo)} "
          f"global_spend=${spend_read(args.spend_file):.4f}", flush=True)
    leg_cost, lat, ndone = 0.0, [], 0
    with open(args.out, "a") as fout:
        for doc in todo:
            if spend_read(args.spend_file) > args.stop_at:
                print(f"STOP: global spend > ${args.stop_at} before {doc['doc_id']}", flush=True)
                break
            prompt = prompt_list(doc) if args.leg == "list" else \
                build_schema_prompt(dict(doc, text=doc["prompt_text"]))
            t0 = time.time()
            try:
                text, c = call(MODELS[args.model], prompt)
            except Exception as e:  # noqa: BLE001
                print(f"{doc['doc_id']}: ERROR {type(e).__name__}: {str(e)[:160]}", flush=True)
                continue
            leg_cost += c; gtotal = spend_add(args.spend_file, c)
            fields = parse_json(text)
            if not fields:  # one retry, as in prior legs
                try:
                    text2, c2 = call(MODELS[args.model], prompt)
                    leg_cost += c2; gtotal = spend_add(args.spend_file, c2)
                    fields = parse_json(text2)
                    print(f"{doc['doc_id']}: retry parsed {len(fields)} fields", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"{doc['doc_id']}: retry ERROR {type(e).__name__}: {str(e)[:160]}", flush=True)
            rows = []
            if args.leg == "list":
                for f in fields:
                    vals = f.get("values")
                    if isinstance(vals, str):
                        vals = [vals]
                    if not isinstance(vals, list):
                        vals = []
                    rows.append({"doc": doc["doc_id"], "key": f.get("key", ""),
                                 "pred_list": [str(v) for v in vals],
                                 "confidence": f.get("confidence")})
                if not rows:  # keep doc marked done even if unparseable
                    rows = [{"doc": doc["doc_id"], "key": "", "pred_list": [],
                             "confidence": None, "unparseable": True}]
            else:
                gold = Counter((k, norm(v)) for k, v in doc["gold"])
                for f in fields:
                    key, val = f.get("key", ""), f.get("value", "")
                    item = (key, norm(val)); ok = gold[item] > 0
                    if ok:
                        gold[item] -= 1
                    gold_vals = [v for k, v in doc["gold"] if k == key]
                    n_occ = max((count_occurrences(v, doc["text"]) for v in gold_vals), default=0)
                    fs = doc.get("field_stats", {}).get(key, {"distinct": 1, "n_annot": 1})
                    rows.append({"doc": doc["doc_id"], "key": key, "pred": val,
                                 "correct": ok, "confidence": f.get("confidence"),
                                 "gold_occurrences": n_occ,
                                 "stratum": stratum(n_occ, fs["distinct"], fs["n_annot"])})
                if not rows:
                    rows = [{"doc": doc["doc_id"], "key": "", "pred": "",
                             "correct": False, "confidence": None, "unparseable": True}]
            for r in rows:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout.flush(); ndone += 1; lat.append(time.time() - t0)
            print(f"{doc['doc_id']}: leg ${leg_cost:.4f} global ${gtotal:.4f}, "
                  f"{lat[-1]:.1f}s rows={len(rows)}", flush=True)
    print(f"leg={args.leg} model={MODELS[args.model]} docs={ndone} "
          f"total cost=${leg_cost:.4f} -> {args.out}")

if __name__ == "__main__":
    main()
