"""Resume helper for the full-text re-run (Paper 3 stage 1).

Finds docs in a split that have NO rows in the _fulltext output file and
runs only those docs (full text, --append semantics), so a leg interrupted
by API errors or a runtime restart can be completed without re-running
finished docs or duplicating rows.

Usage (through the key runner, spends API credit only for missing docs):
    python run_with_key.py .venv/bin/python src/resume_fulltext.py \
        --dataset cuad --split test --model openrouter/qwen/qwen3-235b-a22b-2507 \
        --out results/openrouter_qwen_qwen3-235b-a22b-2507_test102_fulltext.jsonl

With no missing docs it prints that and spends $0.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step1_multipage_smoke as s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cuad", "kleister", "extractbench", "form990"], required=True)
    ap.add_argument("--split", choices=["train", "test"], default="test")
    ap.add_argument("--n", type=int, default=None, help="Docs in split (default: full split size).")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="Existing _fulltext output file to append to.")
    ap.add_argument("--max-chars", type=int, default=1000000000)
    ap.add_argument("--schema", action="store_true",
                    help="Use the schema prompt (src/schema_prompt.py) instead of the key-names-only template. Default off. Use a _fulltext_schema --out file for schema legs so the two arms stay separate.")
    args = ap.parse_args()

    n_default = {"cuad": 102, "kleister": 440, "extractbench": 252, "form990": 200}[args.dataset]
    n = args.n or n_default
    if args.dataset == "form990":
        docs = s.load_form990(n)
    elif args.dataset == "extractbench":
        docs = s.load_extractbench(n)
    elif args.dataset == "cuad":
        docs = s.load_cuad(n, split=args.split)
    else:
        docs = s.load_kleister(n, split=args.split)

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    done.add(json.loads(line)["doc"])
    missing = [d for d in docs if d["doc_id"] not in done]
    print(f"split docs={len(docs)} done={len(done)} missing={len(missing)}")
    if not missing:
        print("Nothing missing — $0 spent.")
        return
    print("missing:", [d["doc_id"] for d in missing][:20], "..." if len(missing) > 20 else "")
    s.run_llm(missing, args.model, max_chars=args.max_chars, out_path=args.out, append=True, schema=args.schema)


if __name__ == "__main__":
    main()
