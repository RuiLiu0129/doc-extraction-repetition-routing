"""Compare full-text re-run outputs against the 12k baselines (Paper 3).

Usage:
    .venv/bin/python src/analyze_fulltext.py

For each of the 9 stage-1 legs (mini/qwen/haiku x CUAD/Kleister/
ExtractBench) it prints raw micro-F1 (the headline convention: all rows,
no dedup) and deduped micro-F1 (first row per (doc, key), the RQ3 routing
convention) for the 12k baseline file and the _fulltext file, plus doc
coverage (docs with >=1 row / docs in split) and per-stratum F1.
Exits non-zero if any _fulltext file is missing or has incomplete doc
coverage, so it doubles as a completeness check.
"""
import json
import os
import sys
from collections import Counter

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))

# name -> (12k-baseline filename fragment, fulltext filename fragment).
# Flash differs: the 12k baseline ran gemini-2.5-flash (now delisted);
# the full-text re-run uses its replacement gemini-3-flash-preview.
MODELS = {
    "mini": ("openai_gpt-5-mini", "openai_gpt-5-mini"),
    "qwen": ("qwen_qwen3-235b-a22b-2507", "qwen_qwen3-235b-a22b-2507"),
    "haiku": ("anthropic_claude-haiku-4.5", "anthropic_claude-haiku-4.5"),
    "flash": ("google_gemini-2.5-flash", "google_gemini-3-flash-preview"),
}
# (split name in filename, ngold, ndocs)
SPLITS = {
    "cuad": ("test102", 605, 102),
    "kleister": ("kleister-dev0", 3423, 440),
    "extractbench": ("extractbench-short", 7383, 252),
}
EXPECTED_12K = {
    ("cuad", "mini"): 0.310, ("cuad", "qwen"): 0.334, ("cuad", "haiku"): 0.353, ("cuad", "flash"): 0.342,
    ("kleister", "mini"): 0.514, ("kleister", "qwen"): 0.506, ("kleister", "haiku"): 0.548, ("kleister", "flash"): 0.491,
    ("extractbench", "mini"): 0.322, ("extractbench", "qwen"): 0.307, ("extractbench", "haiku"): 0.348, ("extractbench", "flash"): 0.284,
}


def score(path, ngold):
    """Return (n_rows, docs_seen, raw_f1, dedup_f1, stratum_f1 dict)."""
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    docs_seen = {r["doc"] for r in rows}

    def micro(rs):
        tp = sum(1 for r in rs if r["correct"])
        npred = len(rs)
        p = tp / npred if npred else 0.0
        rcl = tp / ngold if ngold else 0.0
        return 2 * p * rcl / (p + rcl) if p + rcl else 0.0

    raw = micro(rows)
    seen = set()
    dedup = []
    for r in rows:
        k = (r["doc"], r["key"])
        if k in seen:
            continue
        seen.add(k)
        dedup.append(r)
    ded = micro(dedup)
    # Per-stratum gold counts are not recoverable from attempted rows alone,
    # so report per-stratum attempted/correct/accuracy only (not F1).
    stratum_rows = {}
    for s in ("single", "repeated-identical", "repeated-conflicting"):
        sub = [r for r in rows if r.get("stratum") == s]
        tp = sum(1 for r in sub if r["correct"])
        stratum_rows[s] = (len(sub), tp, round(tp / len(sub), 3) if sub else None)
    return len(rows), len(docs_seen), raw, ded, stratum_rows


def main():
    incomplete = []
    print(f"{'leg':28s} {'rows12k':>7s} {'F1_12k':>7s} {'rowsFT':>7s} {'F1_FT':>7s} {'dF1':>6s} {'dedupFT':>8s} {'docsFT':>7s}")
    for split, (sfx, ngold, ndocs) in SPLITS.items():
        for mname, (m12, mft) in MODELS.items():
            p12 = os.path.join(BASE, "results", f"openrouter_{m12}_{sfx}.jsonl")
            pft = os.path.join(BASE, "results", f"openrouter_{mft}_{sfx}_fulltext.jsonl")
            if not os.path.exists(pft):
                print(f"{split}/{mname:24s} MISSING fulltext file")
                incomplete.append((split, mname, "missing file"))
                continue
            n12, d12, f12, dd12, _ = score(p12, ngold)
            nft, dft, fft, dftd, strat_ft = score(pft, ngold)
            exp = EXPECTED_12K[(split, mname)]
            flag = "" if abs(f12 - exp) < 0.0015 else f"  <-- 12k baseline {f12:.3f} != expected {exp:.3f}!"
            print(f"{split}/{mname:24s} {n12:7d} {f12:7.3f} {nft:7d} {fft:7.3f} {fft - f12:+6.3f} {dftd:8.3f} {dft:3d}/{ndocs}{flag}")
            if dft < ndocs:
                incomplete.append((split, mname, f"only {dft}/{ndocs} docs"))
            print(f"{'':28s} stratum FT (attempted, correct, acc): {strat_ft}")
    if incomplete:
        print("\nINCOMPLETE LEGS:", incomplete)
        sys.exit(1)
    print("\nAll 12 legs complete.")


if __name__ == "__main__":
    main()
