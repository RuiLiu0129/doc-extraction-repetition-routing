#!/usr/bin/env python3
"""Probe: text fidelity + zero-row docs + abstention rows.

1. Load docs via src/rq3_routing loaders; recompute gold_occurrences per
   result row from the loaded FULL text and compare with the stored value.
   Mismatches reveal whether the reconstructed text differs from what the
   runner saw (esp. ExtractBench .txt cache drift after the runs).
2. Count docs with zero rows per model (doc-level failure).
3. Count rows with empty/null-ish pred for GOLD keys (explicit abstention
   candidates) vs spurious keys.
"""
import json
import os
import sys
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
import rq3_routing as R  # noqa: E402

MODELS = R.DATASET_MODELS


def main():
    for ds in ["cuad", "kleister", "extractbench"]:
        docs = R.LOADERS[ds]()
        by_id = {d["doc_id"]: d for d in docs}
        gold_map = {}  # (doc, key) -> value
        for d in docs:
            for k, v in d["gold"]:
                gold_map[(d["doc_id"], k)] = v
        print(f"== {ds}: {len(docs)} docs, {len(gold_map)} gold fields")
        for m in MODELS[ds]:
            rows = R.load_rows(ds, m)
            ded = R.dedupe_first(rows)
            docs_with_rows = {r["doc"] for r in rows}
            zero_docs = [d for d in by_id if d not in docs_with_rows]
            zero_gold = sum(len(by_id[d]["gold"]) for d in zero_docs)
            # fidelity: recompute gold_occurrences for rows whose key is gold
            match = mismatch = 0
            mism_examples = []
            for (doc, key), r in ded.items():
                if (doc, key) not in gold_map:
                    continue
                v = gold_map[(doc, key)]
                rec = R.count_occurrences(v, by_id[doc]["text"])
                if rec == r["gold_occurrences"]:
                    match += 1
                else:
                    mismatch += 1
                    if len(mism_examples) < 3:
                        mism_examples.append((doc, key, v[:40], r["gold_occurrences"], rec))
            # stratum fidelity
            s_match = s_mismatch = 0
            for (doc, key), r in ded.items():
                if (doc, key) not in gold_map:
                    continue
                if R.gold_stratum(by_id[doc], key, gold_map[(doc, key)]) == r["stratum"]:
                    s_match += 1
                else:
                    s_mismatch += 1
            # abstention candidates: pred empty-ish
            EMPTY = {"", "n/a", "na", "null", "none", "not found", "not applicable",
                     "not stated", "not specified", "unknown", "-"}
            abst_gold = abst_spur = 0
            abst_examples = []
            for (doc, key), r in ded.items():
                p = r.get("pred")
                ps = "" if p is None else str(p).strip().lower()
                if ps in EMPTY:
                    if (doc, key) in gold_map:
                        abst_gold += 1
                        if len(abst_examples) < 5:
                            abst_examples.append((doc, key, repr(p), r.get("confidence")))
                    else:
                        abst_spur += 1
            print(f"  {m}: rows={len(rows)} dedup={len(ded)} zero_docs={len(zero_docs)} "
                  f"zero_gold_fields={zero_gold}")
            print(f"    occ fidelity: match={match} mismatch={mismatch} "
                  f"stratum match={s_match} mismatch={s_mismatch}")
            for e in mism_examples:
                print(f"      MISMATCH {e}")
            print(f"    empty-pred rows: gold_keys={abst_gold} spurious_keys={abst_spur}")
            for e in abst_examples:
                print(f"      ABST? {e}")


if __name__ == "__main__":
    main()
