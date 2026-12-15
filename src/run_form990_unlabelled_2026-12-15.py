#!/usr/bin/env python3
"""Form 990 label ablation (Paper 3, Dec 15 2026) — W3 manipulation.

Same 200 TY2023 filings, same 13 fields, same cheap-4 models, same schema
prompt as the Dec 13 labelled leg. ONLY change: the rendered document text
has its prior/current-year (and beginning/end-of-year) labels removed:
  - the "(A) Prior Year (B) Current Year" header line is deleted;
  - every line-label suffix " prior year" / " current year" /
    " beginning of year" / " end of year" immediately before the colon
    is stripped (also inside [...] group headers).
Line order and values are otherwise identical, so each competing pair
appears as two identically-labelled lines (prior/beginning first,
current/end second, as rendered). The prompt still asks for the
CURRENT/END-of-year value, so selection must come from position/context.

Full documents, no truncation. Resume: skip docs already in output.
Global spend guard: shared spend file (flock) across the 4 parallel legs;
a leg stops before starting a new doc once global spend exceeds
--stop-at (default 4.35, hard cap 4.50 approved by Rui; balance $5.10,
labelled leg cost $4.0867). Stratum/gold_occurrences computed on the
ORIGINAL labelled text for comparability with the Dec 13 leg.
"""
import argparse, fcntl, json, os, re, sys, time
from collections import Counter

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src")); os.chdir(BASE)
from step1_multipage_smoke import norm, stratum, count_occurrences, parse_json, load_form990
from schema_prompt import build_schema_prompt

MODELS = {
    "qwen": "openrouter/qwen/qwen3-235b-a22b-2507",
    "mini": "openrouter/openai/gpt-5-mini",
    "flash": "openrouter/google/gemini-3-flash-preview",
    "haiku": "openrouter/anthropic/claude-haiku-4.5",
}
PHRASE = re.compile(r"\b(prior year|current year|beginning of year|end of year)\b", re.I)

def unlabel(text):
    """Strip year-role phrases from the label part of each line (before the
    first ': '), incl. standalone 'beginning of year:'/'end of year:' lines
    in Part X detail (label becomes 'Amount'), and from [...] headers.
    Values and line order untouched."""
    lines, removed = [], 0
    for line in text.split("\n"):
        if line.strip() == "(A) Prior Year (B) Current Year":
            removed += 1
            continue
        if line.startswith("[") and line.endswith("]"):
            new, n = PHRASE.subn("", line)
            removed += n
            lines.append(re.sub(r"\s+", " ", new).replace(" ]", "]"))
            continue
        if ": " in line:
            label, value = line.split(": ", 1)
            new_label, n = PHRASE.subn("", label)
            if n:
                removed += n
                new_label = re.sub(r"\s+", " ", new_label).strip() or "Amount"
                line = f"{new_label}: {value}"
        lines.append(line)
    return "\n".join(lines), removed

def spend_add(path, amount):
    """Add amount to shared spend file under flock; return new total."""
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

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--out")
    ap.add_argument("--spend-file", default="logs/form990_unlabelled_spend.txt")
    ap.add_argument("--stop-at", type=float, default=4.35)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--n", type=int, default=200,
                    help="First N docs. Dec 15: reduced 200->170 after 4 min "
                         "projected ~$4.86 > $4.50 cap at observed per-doc rates.")
    args = ap.parse_args()

    docs = load_form990(args.n)
    total_removed = 0
    for d in docs:
        d["text_unlabelled"], n = unlabel(d["text"])
        total_removed += n
    if args.dry_run:
        print(f"docs={len(docs)} labels_removed={total_removed}")
        print(f"chars labelled={sum(len(d['text']) for d in docs)} "
              f"unlabelled={sum(len(d['text_unlabelled']) for d in docs)}")
        # gold-relevant lines must no longer carry year suffixes
        bad = [l for d in docs for l in d["text_unlabelled"].split("\n")
               if ": " in l and PHRASE.search(l.split(": ", 1)[0])]
        print(f"remaining suffixed lines: {len(bad)}")
        d0 = docs[0]
        print("--- sample (form990-0, Part I lines) ---")
        for l in d0["text_unlabelled"].split("\n")[:30]:
            print(l)
        return

    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            if line.strip():
                done.add(json.loads(line)["doc"])
    todo = [d for d in docs if d["doc_id"] not in done]
    print(f"{args.model}: done={len(done)} todo={len(todo)} global_spend=${spend_read(args.spend_file):.4f}", flush=True)
    leg_cost, lat = 0.0, []
    with open(args.out, "a") as fout:
        for doc in todo:
            if spend_read(args.spend_file) > args.stop_at:
                print(f"STOP: global spend > ${args.stop_at} before {doc['doc_id']}", flush=True)
                break
            prompt_doc = dict(doc, text=doc["text_unlabelled"])
            prompt = build_schema_prompt(prompt_doc)  # full text, no truncation
            t0 = time.time()
            try:
                text, c = call(MODELS[args.model], prompt)
            except Exception as e:  # noqa: BLE001
                print(f"{doc['doc_id']}: ERROR {type(e).__name__}: {str(e)[:160]}", flush=True)
                continue
            leg_cost += c
            gtotal = spend_add(args.spend_file, c)
            fields = parse_json(text)
            if not fields:  # one retry, as in the labelled leg
                try:
                    text2, c2 = call(MODELS[args.model], prompt)
                    leg_cost += c2
                    gtotal = spend_add(args.spend_file, c2)
                    fields = parse_json(text2)
                    print(f"{doc['doc_id']}: retry parsed {len(fields)} fields", flush=True)
                except Exception as e:  # noqa: BLE001
                    print(f"{doc['doc_id']}: retry ERROR {type(e).__name__}: {str(e)[:160]}", flush=True)
            lat.append(time.time() - t0)
            gold = Counter((k, norm(v)) for k, v in doc["gold"])
            for f in fields:
                key, val = f.get("key", ""), f.get("value", "")
                item = (key, norm(val))
                ok = gold[item] > 0
                if ok:
                    gold[item] -= 1
                gold_vals = [v for k, v in doc["gold"] if k == key]
                n_occ = max((count_occurrences(v, doc["text"]) for v in gold_vals), default=0)
                fs = doc.get("field_stats", {}).get(key, {"distinct": 1, "n_annot": 1})
                fout.write(json.dumps({
                    "doc": doc["doc_id"], "key": key, "pred": val, "correct": ok,
                    "confidence": f.get("confidence"), "gold_occurrences": n_occ,
                    "stratum": stratum(n_occ, fs["distinct"], fs["n_annot"]),
                }, ensure_ascii=False) + "\n")
            fout.flush()
            print(f"{doc['doc_id']}: leg ${leg_cost:.4f} global ${gtotal:.4f} total so far, {lat[-1]:.1f}s", flush=True)
    print(f"model={MODELS[args.model]} docs={len(lat)}")
    print(f"total cost=${leg_cost:.4f} avg latency={sum(lat)/max(len(lat),1):.1f}s -> {args.out}")

if __name__ == "__main__":
    main()
