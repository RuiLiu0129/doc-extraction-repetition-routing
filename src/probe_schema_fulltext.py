"""Injected-conflict probe, schema prompt + full text (Dec 14, 2026).

Re-run of the cheap-4 probe under the main-experiment protocol: schema
prompt (src/schema_prompt.py), full document text (no truncation), flash =
gemini-3-flash-preview. Same 50 source docs, target fields, gold values,
sentences and injected values as the original probe
(results/probe_injected_conflict_manifest.json); the injected sentence is
placed at the sentence boundary nearest 75% of the FULL document (the
original probe capped the position so both sentences fell inside the old
12k-char window; median position was 49% of full length).

Control accuracy comes from the main schema/full-text CUAD outputs
(results/<model>_test102_fulltext_schema.jsonl), same docs + field.

Usage:
  .venv/bin/python src/probe_schema_fulltext.py --build
  run_with_key.py .venv/bin/python src/probe_schema_fulltext.py \
      --run --arm conflicting --model openrouter/qwen/qwen3-235b-a22b-2507
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from probe_injected_conflict import sentence_boundary_near  # noqa: E402
from step1_multipage_smoke import load_cuad, run_llm  # noqa: E402

MANIFEST_IN = "results/probe_injected_conflict_manifest.json"
DOCS_OUT = "results/probe_docs_schema_fulltext.json"
MANIFEST_OUT = "results/probe_schema_fulltext_manifest.json"


def build():
    man = json.load(open(MANIFEST_IN, encoding="utf-8"))
    docs = {d["doc_id"]: d for d in load_cuad(102, split="test")}
    out_docs = {"conflicting": [], "identical": []}
    new_man = []
    # manifest sentence is truncated to 400 chars in storage; re-derive the
    # full sentence from the source doc (same find_sentence as the original).
    from probe_injected_conflict import find_sentence
    for m in man:
        doc = docs[m["source_doc"]]
        text = doc["text"]
        assert len(text) == m["doc_chars"], (m["source_doc"], len(text), m["doc_chars"])
        sent = find_sentence(text, m["gold_value"])
        assert sent is not None, m["source_doc"]
        _, _, sentence = sent
        injected = "(As restated) " + sentence.replace(
            m["gold_value"], m["injected_value"], 1)
        assert m["injected_value"] in injected
        pos = sentence_boundary_near(text, 0.75)
        for arm, ins in (("identical", sentence), ("conflicting", injected)):
            fs = dict(doc.get("field_stats", {}))
            fs[m["field"]] = {"distinct": 2 if arm == "conflicting" else 1,
                              "n_annot": 1}
            out_docs[arm].append({
                "doc_id": f"cuad-probe-{arm}-{m["source_doc"]}",
                "text": text[:pos] + " " + ins + text[pos:],
                "gold": doc["gold"],
                "field_stats": fs,
            })
        new_man.append({**m, "injection_char_pos_fulltext": pos,
                        "injection_frac": pos / len(text),
                        "sentence_full_len": len(sentence)})
    json.dump(out_docs, open(DOCS_OUT, "w", encoding="utf-8"), ensure_ascii=False)
    json.dump(new_man, open(MANIFEST_OUT, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    fracs = sorted(x["injection_frac"] for x in new_man)
    print(f"built {len(new_man)} docs/arm; injection frac median "
          f"{fracs[len(fracs)//2]:.3f} range {fracs[0]:.3f}-{fracs[-1]:.3f}")


def run_arm(arm, model):
    docs = json.load(open(DOCS_OUT, encoding="utf-8"))[arm]
    out = f"results/{model.replace('/', '_')}_probe_{arm}_schema_fulltext.jsonl"
    if os.path.exists(out):
        have = set()
        for line in open(out, encoding="utf-8"):
            try:
                have.add(json.loads(line)["doc"])
            except Exception:
                continue
        docs = [d for d in docs if d["doc_id"] not in have]
        print(f"resume: {len(docs)} docs missing in {out}", flush=True)
        if not docs:
            print("Nothing missing — $0 spent.")
            return
    print(f"arm={arm} model={model} docs={len(docs)} -> {out}", flush=True)
    run_llm(docs, model, max_chars=1000000000, out_path=out,
            append=os.path.exists(out), schema=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--arm", choices=["conflicting", "identical"])
    ap.add_argument("--model")
    a = ap.parse_args()
    if a.build:
        build()
    if a.run:
        run_arm(a.arm, a.model)
