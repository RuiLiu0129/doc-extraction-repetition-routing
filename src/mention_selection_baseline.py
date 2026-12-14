"""Mention-selection rule baselines on the conflicting stratum (offline, $0).

Question: on fields where the document holds several distinct values for
the same key, how well do naive selection rules do compared with LLMs?

Candidate sets are oracle-derived, which makes this a diagnostic, not a
deployable extractor:
- CUAD: all distinct annotated answers for the label in the doc
  (normalised with the same norm() as the exact-tier scorer). Gold is the
  first annotated answer, matching load_cuad.
- Kleister: money fields only; distinct monetary amounts sharing an OCR
  line with the gold amount (the same heuristic that defines the stratum).

Rules:
- first: candidate whose first normalised occurrence in the document
  text is earliest (candidates not found verbatim rank last).
- most-frequent: candidate with the highest normalised occurrence count
  in the document text; ties broken by earliest first occurrence.
- random expectation: mean of 1/|candidates|.

Scoring matches the exact tier: one prediction per gold field, correct
iff norm(pred) == norm(gold), so precision = recall = F1 = accuracy on
the conflicting subset.
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from step1_multipage_smoke import (  # noqa: E402
    KLEISTER_MONEY_KEYS,
    _MONEY_RE,
    load_cuad,
    load_kleister,
    norm,
)


def pick(cands, norm_text):
    """cands: list of distinct normalised values. Returns (first, freq)."""
    stats = []
    for c in cands:
        pos = norm_text.find(c) if c else -1
        cnt = norm_text.count(c) if c else 0
        stats.append((c, pos if pos >= 0 else len(norm_text) + 1, cnt))
    first = min(stats, key=lambda t: t[1])[0]
    freq = max(stats, key=lambda t: (t[2], -t[1]))[0]
    return first, freq


def cuad_baseline():
    docs = load_cuad(102, split="test")
    # Re-read raw answers per label (load_cuad only keeps gold + counts).
    raw = json.load(open("data/test.json"))
    rows = []
    for i, entry in enumerate(raw["data"][:102]):
        doc = docs[i]
        assert doc["doc_id"] == f"cuad-test-{i}"
        all_answers = {}
        import re
        for para in entry["paragraphs"]:
            for qa in para["qas"]:
                m = re.search(r'related to "([^"]+)"', qa["question"])
                if not m:
                    continue
                for a in qa.get("answers") or []:
                    if a.get("text"):
                        all_answers.setdefault(m.group(1), []).append(a["text"])
        norm_text = norm(doc["text"])
        for key, gold in doc["gold"]:
            cands = sorted({norm(v) for v in all_answers.get(key, [])})
            if len(cands) < 2:
                continue
            first, freq = pick(cands, norm_text)
            rows.append({
                "doc": doc["doc_id"], "key": key, "n_cands": len(cands),
                "gold": norm(gold),
                "first_ok": first == norm(gold),
                "freq_ok": freq == norm(gold),
            })
    return rows


def kleister_baseline():
    docs = load_kleister(440, split="test")
    rows = []
    for doc in docs:
        norm_text = norm(doc["text"])
        for key, gold in doc["gold"]:
            if key not in KLEISTER_MONEY_KEYS:
                continue
            g = norm(gold)
            cands = set()
            for line in doc["text"].split("\n"):
                amounts = {norm(m.group(0)) for m in _MONEY_RE.finditer(line)}
                if g in amounts:
                    cands |= amounts
            if len(cands) < 2:
                continue
            first, freq = pick(sorted(cands), norm_text)
            rows.append({
                "doc": doc["doc_id"], "key": key, "n_cands": len(cands),
                "gold": g,
                "first_ok": first == g,
                "freq_ok": freq == g,
            })
    return rows


def summarise(name, rows):
    n = len(rows)
    out = {
        "dataset": name, "n_conflicting": n,
        "mean_candidates": sum(r["n_cands"] for r in rows) / n,
        "first_f1": sum(r["first_ok"] for r in rows) / n,
        "most_frequent_f1": sum(r["freq_ok"] for r in rows) / n,
        "random_expected_f1": sum(1 / r["n_cands"] for r in rows) / n,
        "by_key": {},
    }
    for key in sorted({r["key"] for r in rows}):
        sub = [r for r in rows if r["key"] == key]
        out["by_key"][key] = {
            "n": len(sub),
            "first_f1": sum(r["first_ok"] for r in sub) / len(sub),
            "most_frequent_f1": sum(r["freq_ok"] for r in sub) / len(sub),
        }
    return out


if __name__ == "__main__":
    result = [summarise("cuad", cuad_baseline()),
              summarise("kleister", kleister_baseline())]
    print(json.dumps(result, indent=2))
    with open("results/mention_selection_baseline_2026-12-13.json", "w") as f:
        json.dump(result, f, indent=2)
