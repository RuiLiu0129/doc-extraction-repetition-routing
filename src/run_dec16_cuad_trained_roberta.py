#!/usr/bin/env python3
"""CUAD-trained extractor leg (2026-12-16), local CPU, no API spend.

Checkpoint: Rakib/roberta-base-on-cuad (RoBERTa-base fine-tuned on CUAD,
RobertaForQuestionAnswering). TheAtticusProject/roberta-base-cuad returned
401 from the HF API on 2026-12-16 (does not exist publicly / private).

Protocol:
- Gold/docs via run_legAB_2026-12-15.load_all() (data/test.json, 102 docs,
  text = paragraphs joined with single space). No document truncation:
  sliding-window QA covers the full document for every queried doc-label.
- Question per label = exact CUAD question string from test.json.
- Scope: only doc-labels with >=1 annotated span are queried (same scope
  the Leg A LLM prompts used: labels present in gold). --labels 10 = original
  10-label schema (605 present pairs; Price Restrictions has 0 present in
  test), --labels 5 = the 5 labels carrying clean multi-span fields
  (238 present pairs: 41 multi + 197 single).
- Decoding: one span per doc-label = global argmax of start_logit+end_logit
  over all windows, start<=end, both in context, span <= --max-ans tokens.
  Forced span (always emitted). The CLS null score (best window's
  start[0]+end[0] is NOT used; we record min null score across windows and
  the null score of the winning window) is stored so a null-thresholded
  variant can be scored offline without rerunning.
- Resume: doc-labels already in --out are skipped.

Scoring (--score, pure stdlib + existing .venv): set-valued exact
(norm from step1_multipage_smoke, any annotated span) and token-set
Jaccard>=0.5 (same toks/jac as analyze_legA_setvalued_2026-12-15.py),
strata: multi_clean = >=2 distinct norm answers excl. Parties/Effective
Date; single = 1 distinct; multi_excluded_label = >=2 distinct for
Parties/Effective Date. Micro P/R/F1 with attempted = non-empty pred.
"""
import argparse, importlib.util, json, os, re, sys, time
from collections import Counter, defaultdict

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(BASE); sys.path.insert(0, os.path.join(BASE, "src"))
spec = importlib.util.spec_from_file_location("ab", "src/run_legAB_2026-12-15.py")
ab = importlib.util.module_from_spec(spec); spec.loader.exec_module(ab)
from step1_multipage_smoke import norm

LAB10 = ["Document Name", "Parties", "Agreement Date", "Effective Date",
         "Expiration Date", "Governing Law", "Notice Period To Terminate Renewal",
         "Termination For Convenience", "Price Restrictions", "Minimum Commitment"]
LAB5 = ["Expiration Date", "Governing Law", "Notice Period To Terminate Renewal",
        "Termination For Convenience", "Minimum Commitment"]
MODEL = "Rakib/roberta-base-on-cuad"

def question_map():
    raw = json.load(open("data/test.json")); q = {}
    for e in raw["data"]:
        for p in e["paragraphs"]:
            for qa in p["qas"]:
                m = re.search(r'related to "([^"]+)"', qa["question"])
                if m: q[m.group(1)] = qa["question"]
    return q

def pairs_for(labels):
    docs = ab.load_all(); out = []
    for d in docs:
        gold = dict(d["gold"])
        for lab in labels:
            if lab in gold:
                out.append((d, lab))
    return out

def stratum_of(doc, lab):
    distinct = len({norm(v) for v in doc["all_answers"].get(lab, [])})
    if distinct >= 2 and lab not in ("Parties", "Effective Date"):
        return "multi_clean"
    if distinct == 1:
        return "single"
    return "multi_excluded_label"


def select_stratified(per_stratum):
    """Deterministic label-stratified systematic subsample of the 5 clean labels.
    Multi allocation proportional to multi population per label (largest
    remainder, min 1); single allocation matched to multi allocation per label
    (capped at single population). Within label-stratum, pairs sorted by
    doc_id and evenly spaced indices taken. No outcome/length-based selection."""
    from collections import defaultdict
    groups = defaultdict(list)
    for doc, lab in pairs_for(LAB5):
        strat = "multi" if stratum_of(doc, lab) == "multi_clean" else "single"
        groups[(lab, strat)].append((doc, lab))
    for k in groups: groups[k].sort(key=lambda x: x[0]["doc_id"])
    counts = {lab: len(groups[(lab, "multi")]) for lab in LAB5}
    s = sum(counts.values()); raw = {k: per_stratum * v / s for k, v in counts.items()}
    alloc = {k: max(1, min(int(raw[k]), counts[k])) for k in counts}
    while sum(alloc.values()) > per_stratum:
        k = max(alloc, key=lambda k: alloc[k] - raw[k]); alloc[k] -= 1
    while sum(alloc.values()) < per_stratum:
        cand = [k for k in counts if alloc[k] < counts[k]]
        k = max(cand, key=lambda k: raw[k] - alloc[k]); alloc[k] += 1
    def systematic(items, k):
        if k >= len(items): return items
        idx = [round(i * (len(items) - 1) / (k - 1)) if k > 1 else 0 for i in range(k)]
        seen = set(); out = []
        for i in idx:
            if i not in seen: seen.add(i); out.append(items[i])
        return out
    selected = []
    for lab in LAB5:
        for strat in ("multi", "single"):
            k = alloc[lab] if strat == "multi" else min(alloc[lab], len(groups[(lab, "single")]))
            selected += systematic(groups[(lab, strat)], k)
    # restore doc order for context-tokenization cache efficiency
    selected.sort(key=lambda x: (x[0]["doc_id"], LAB5.index(x[1])))
    return selected, alloc, {f"{lab}|{strat}": len(groups[(lab, strat)])
                              for lab in LAB5 for strat in ("multi", "single")}

# ---------------- inference ----------------
def run(args):
    import numpy as np
    import torch
    from transformers import AutoTokenizer, AutoModelForQuestionAnswering
    torch.set_num_threads(args.threads)
    labels = LAB10 if args.labels == 10 else LAB5
    qmap = question_map()
    if args.per_stratum:
        pairs, alloc, pop = select_stratified(args.per_stratum)
        labels = LAB5
        print(f"stratified selection per_stratum={args.per_stratum} alloc={alloc} population={pop}", flush=True)
    else:
        pairs = pairs_for(labels)
    if args.limit_pairs:
        pairs = pairs[:args.limit_pairs]
    done = set()
    if os.path.exists(args.out) and not args.benchmark:
        for line in open(args.out):
            if line.strip():
                r = json.loads(line); done.add((r["doc"], r["key"]))
    pairs = [(d, l) for d, l in pairs if (d["doc_id"], l) not in done]
    print(f"scope labels={args.labels} pairs_to_run={len(pairs)} done={len(done)} "
          f"maxlen={args.maxlen} stride={args.stride} batch={args.batch} threads={args.threads} dtype={args.dtype}",
          flush=True)
    t_load = time.time()
    src = args.model_path or MODEL
    tok = AutoTokenizer.from_pretrained(src, local_files_only=bool(args.model_path))
    tok.model_max_length = 10 ** 9  # full-doc encoding for manual windowing; windows are <=512
    model = AutoModelForQuestionAnswering.from_pretrained(src, local_files_only=bool(args.model_path))
    model.eval()
    if args.compile:
        model = torch.compile(model)
    if args.dtype == "int8":
        model = torch.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    print(f"model loaded in {time.time()-t_load:.1f}s", flush=True)
    qids = {lab: tok(qmap[lab], add_special_tokens=False)["input_ids"] for lab in labels}
    pad_id = tok.pad_token_id

    def windows_for(doc, lab, ctx_ids, ctx_offs):
        """Manual sliding windows, verified identical to tokenizer pair encoding:
        [bos] q [eos][eos] ctx_chunk [eos]; capacity C=maxlen-len(q)-4,
        step=C-stride (stride=overlap, HF doc_stride convention)."""
        q = qids[lab]; C = args.maxlen - len(q) - 4; step = C - args.stride
        starts = list(range(0, max(len(ctx_ids) - C, 0) + 1, step))
        if not starts or starts[-1] + C < len(ctx_ids):
            starts.append(max(len(ctx_ids) - C, 0))
        # dedupe preserving order (short docs)
        seen = set(); uniq = []
        for s in starts:
            if s not in seen: seen.add(s); uniq.append(s)
        for s in uniq:
            chunk = ctx_ids[s:s + C]
            ids = [tok.bos_token_id] + q + [tok.eos_token_id, tok.eos_token_id] + chunk + [tok.eos_token_id]
            yield ids, ctx_offs[s:s + C], len(q) + 3  # lo = first context position

    total_windows = 0; t_inf = 0.0; t_all = time.time()
    fout = None if args.benchmark else open(args.out, "a")
    ctx_cache = {}
    bench_best = []
    for pi, (doc, lab) in enumerate(pairs):
        if doc["doc_id"] not in ctx_cache:
            ctx_cache = {doc["doc_id"]: tok(doc["text"], add_special_tokens=False,
                                            return_offsets_mapping=True)}
        enc = ctx_cache[doc["doc_id"]]
        wins = list(windows_for(doc, lab, enc["input_ids"], enc["offset_mapping"]))
        if args.benchmark:
            wins = wins[:max(args.benchmark - total_windows, 0)]
            if not wins: break
        best = None; min_null = None
        t0 = time.time()
        with torch.inference_mode():
            for s in range(0, len(wins), args.batch):
                chunk = wins[s:s + args.batch]
                ml = max(len(c[0]) for c in chunk)
                input_ids = torch.full((len(chunk), ml), pad_id, dtype=torch.long)
                attn = torch.zeros((len(chunk), ml), dtype=torch.long)
                for i, (ids, _, _) in enumerate(chunk):
                    input_ids[i, :len(ids)] = torch.tensor(ids); attn[i, :len(ids)] = 1
                if args.dtype == "bf16":
                    with torch.autocast("cpu", dtype=torch.bfloat16):
                        out = model(input_ids=input_ids, attention_mask=attn)
                else:
                    out = model(input_ids=input_ids, attention_mask=attn)
                starts = out.start_logits.float().numpy(); ends = out.end_logits.float().numpy()
                for i, (ids, offs, lo) in enumerate(chunk):
                    null = float(starts[i, 0] + ends[i, 0])
                    min_null = null if min_null is None else min(min_null, null)
                    S = starts[i, lo:lo + len(offs)]; E = ends[i, lo:lo + len(offs)]
                    n = len(S); idx = np.arange(n)
                    valid = (idx[None, :] >= idx[:, None]) & (idx[None, :] - idx[:, None] < args.max_ans)
                    score = np.where(valid, S[:, None] + E[None, :], -1e30)
                    flat = int(np.argmax(score)); si, ei = divmod(flat, n)
                    sc = float(score[si, ei])
                    if best is None or sc > best[0]:
                        cs, ce = offs[si][0], offs[ei][1]
                        best = (sc, doc["text"][cs:ce], int(cs), int(ce), null)
        dt = time.time() - t0; t_inf += dt; total_windows += len(wins)
        if args.benchmark:
            bench_best.append((doc["doc_id"], lab, best[1], round(best[0], 3)))
            if total_windows >= args.benchmark: break
        else:
            sc, pred, cs, ce, null_win = best
            row = {"doc": doc["doc_id"], "key": lab, "pred": pred,
                   "score": round(sc, 4), "null_score_winning_window": round(null_win, 4),
                   "min_null_score": round(min_null, 4), "char_start": cs, "char_end": ce,
                   "n_windows": len(wins), "model": MODEL, "maxlen": args.maxlen,
                   "stride": args.stride, "dtype": args.dtype}
            fout.write(json.dumps(row, ensure_ascii=False) + "\n"); fout.flush()
            if (pi + 1) % 10 == 0 or pi + 1 == len(pairs):
                el = time.time() - t_all
                print(f"  pair {pi+1}/{len(pairs)} windows={total_windows} elapsed={el:.0f}s "
                      f"({t_inf/max(total_windows,1):.3f}s/window inf)", flush=True)
    if fout: fout.close()
    print(f"inference {total_windows} windows in {t_inf:.1f}s = {t_inf/max(total_windows,1):.3f}s/window "
          f"(wall {time.time()-t_all:.1f}s incl tokenization)", flush=True)
    if args.benchmark:
        for name, nw in [("10label-present maxlen512 stride128", 21605),
                         ("5label-present maxlen512 stride128", 9878),
                         ("10label-present maxlen384 stride128", 34581),
                         ("5label-present maxlen384 stride128", 15996),
                         ("5label-present maxlen512 stride64", 8350),
                         ("5label-present maxlen512 stride0", 7232)]:
            print(f"  extrapolated {name}: {nw} windows = {nw*t_inf/max(total_windows,1)/60:.1f} min")
        for d, l, p, sc in bench_best[:8]:
            print(f"  {d} {l} score={sc} pred={p[:140]!r}")


# ---------------- scoring ----------------
def toks(s): return set(re.findall(r"[a-z0-9]+", str(s).lower()))
def jac(a, b):
    A, B = toks(a), toks(b); return len(A & B) / len(A | B) if A and B else 0

def score(args):
    docs = ab.load_all()
    gold = {}; allans = {}; strat = {}
    for d in docs:
        for lab, val in d["gold"]:
            k = (d["doc_id"], lab); gold[k] = val
            allans[k] = d["all_answers"].get(lab, [val])
            strat[k] = stratum_of(d, lab)
    pred = {}
    for line in open(args.out):
        if line.strip():
            r = json.loads(line); pred.setdefault((r["doc"], r["key"]), r)
    keys = sorted(pred.keys())
    labels_present = sorted({k[1] for k in keys})

    def hits(k, thresholded=False):
        r = pred[k]; p = str(r.get("pred", ""))
        if not p.strip(): return None
        if thresholded and not (r["score"] > r["min_null_score"]):
            return None  # abstain under SQuAD-v2-style null threshold (min null across windows)
        cands = allans[k]
        return {"set_exact": any(norm(p) == norm(c) for c in cands),
                "first_exact": norm(p) == norm(gold[k]),
                "jaccard50": any(jac(p, c) >= 0.5 for c in cands),
                "max_jaccard": max(jac(p, c) for c in cands)}

    def agg(ks, thresholded=False):
        att = 0; tp = Counter(); jsum = 0.0
        for k in ks:
            h = hits(k, thresholded)
            if h is None: continue
            att += 1; jsum += h["max_jaccard"]
            for m in ("set_exact", "first_exact", "jaccard50"): tp[m] += h[m]
        out = {"n_gold": len(ks), "attempted": att}
        for m in ("set_exact", "first_exact", "jaccard50"):
            out[m] = {"tp": tp[m],
                      "precision": round(tp[m] / att, 4) if att else 0.0,
                      "recall": round(tp[m] / len(ks), 4) if ks else 0.0,
                      "f1": round(2 * tp[m] / (att + len(ks)), 4) if att + len(ks) else 0.0}
        out["mean_max_jaccard_attempted"] = round(jsum / att, 4) if att else 0.0
        return out

    subsets = {"all_queried": keys,
               "multi_clean": [k for k in keys if strat[k] == "multi_clean"],
               "single": [k for k in keys if strat[k] == "single"],
               "multi_excluded_label": [k for k in keys if strat[k] == "multi_excluded_label"]}
    # matched-label single: single pairs whose label appears in multi_clean subset
    multi_labels = sorted({k[1] for k in subsets["multi_clean"]})
    subsets["single_same_multi_labels"] = [k for k in subsets["single"] if k[1] in multi_labels]

    result = {"meta": {"date": "2026-12-16", "model": MODEL,
                       "checkpoint_sha": "c0171973e286d120865dbeb4311af5af1b47d765",
                       "predictions_file": args.out, "n_predictions": len(keys),
                       "labels_queried": labels_present,
                       "scope_note": ("label-stratified systematic subsample: %d multi_clean + %d single doc-labels across the 5 clean labels (Expiration Date, Governing Law, Notice Period To Terminate Renewal, Termination For Convenience, Minimum Commitment), allocation proportional to multi population per label, single allocation label-matched, evenly spaced by doc_id within label-stratum; population 41 multi + 197 single present pairs. Full 10-label (21605 windows) and full 5-label (9878 windows) scopes infeasible in timebox on this VM (1.5 CPU quota): fp32 1.885s/window, bf16 batch16 0.75s/window benchmarked." % (args.per_stratum, args.per_stratum)) if args.per_stratum else "only doc-labels with >=1 annotated span queried (same scope as Leg A LLM prompts)",
                       "protocol": {"question": "exact CUAD question string per label from data/test.json",
                         "context": "full document via load_all() (paragraphs joined with single space), no truncation; sliding windows maxlen=512, stride(overlap)=128, manual window construction verified identical to tokenizer pair encoding",
                         "max_answer_tokens": 200,
                         "dtype": "bf16 autocast on CPU (fp32 weights); benchmark predictions identical to fp32 on 7/7 benchmark pairs, scores within 0.02; int8 was faster (0.772s/window) but changed a benchmark span, not used",
                         "benchmarks_s_per_window": {"fp32_batch8": 1.885, "bf16_batch8": 0.789, "bf16_batch16": 0.75, "int8_batch8": 0.772},
                         "actual_run": "2151 windows, 1734s inference (0.806s/window), batch16, threads4, VM CPU quota ~1.5 cores despite nproc=4",
                         "checkpoint_provenance": "Rakib/roberta-base-on-cuad sha c0171973e286d120865dbeb4311af5af1b47d765, RobertaForQuestionAnswering, roberta-base; TheAtticusProject/roberta-base-cuad returned HTTP 401 (not public). Training-args output_dir string indicates trained only on has-answer CUAD examples (E4 experiment); train/test split provenance not documented in model card, so test-set contamination cannot be ruled out from the card alone. Tokenizer config truncation max_length=384/stride=128 suggests training windows of 384; inference here used 512.",
                         "venv": ".venv-cuad (torch 2.7.1+cpu, transformers 4.49.0), separate from .venv; weights in HF cache snapshot c0171973"},
              "decoding": "forced best span (argmax start+end over sliding windows); thresholded variant abstains when best span score <= min CLS null score across windows",
                       "scoring": "set_exact: norm(pred)==any norm(annotated span); jaccard50: token-set Jaccard>=0.5 vs any annotated span; micro P/R/F1, attempted=non-empty (and passing threshold if thresholded)",
                       "strata": "multi_clean: >=2 distinct norm answers excl Parties/Effective Date; single: 1 distinct; multi_excluded_label: >=2 distinct, Parties/Effective Date"},
              "forced_span": {name: agg(ks) for name, ks in subsets.items()},
              "null_thresholded": {name: agg(ks, thresholded=True) for name, ks in subsets.items()},
              "per_label_forced": {}}
    for lab in labels_present:
        ks = [k for k in keys if k[1] == lab]
        result["per_label_forced"][lab] = {
            "all": agg(ks),
            "multi_clean": agg([k for k in ks if strat[k] == "multi_clean"]),
            "single": agg([k for k in ks if strat[k] == "single"]),
            "multi_excluded_label": agg([k for k in ks if strat[k] == "multi_excluded_label"])}

    # bootstrap gap (forced span): resample pairs within each stratum, seed fixed
    import random as _random
    def _tp_list(ks, metric):
        return [1 if hits(k)[metric] else 0 for k in ks]
    result["bootstrap_gap_single_minus_multi_forced"] = {}
    for metric in ("set_exact", "jaccard50"):
        mvals = _tp_list(subsets["multi_clean"], metric)
        svals = _tp_list(subsets["single"], metric)
        if mvals and svals:
            rng = _random.Random(20261216); gaps = []
            for _ in range(10000):
                gaps.append(sum(svals[rng.randrange(len(svals))] for _ in svals) / len(svals)
                            - sum(mvals[rng.randrange(len(mvals))] for _ in mvals) / len(mvals))
            gaps.sort()
            result["bootstrap_gap_single_minus_multi_forced"][metric] = {
                "gap": round(sum(svals) / len(svals) - sum(mvals) / len(mvals), 4),
                "ci95_percentile": [round(gaps[250], 4), round(gaps[9750], 4)],
                "n_multi": len(mvals), "n_single": len(svals),
                "method": "pair resample within stratum, 10000 reps, seed 20261216; forced span so F1=TP/n"}
    json.dump(result, open(args.analysis_out, "w"), indent=1)
    for variant in ("forced_span", "null_thresholded"):
        print(variant)
        for name, a in result[variant].items():
            print(f"  {name}: n={a['n_gold']} att={a['attempted']} "
                  f"set_exact tp={a['set_exact']['tp']} F1={a['set_exact']['f1']} "
                  f"first F1={a['first_exact']['f1']} jac50 tp={a['jaccard50']['tp']} F1={a['jaccard50']['f1']} "
                  f"meanMaxJac={a['mean_max_jaccard_attempted']}")
    print("per label (forced):")
    for lab, e in result["per_label_forced"].items():
        a = e["all"]
        print(f"  {lab}: n={a['n_gold']} setF1={a['set_exact']['f1']} jacF1={a['jaccard50']['f1']} "
              f"| multi n={e['multi_clean']['n_gold']} setF1={e['multi_clean']['set_exact']['f1']} "
              f"| single n={e['single']['n_gold']} setF1={e['single']['set_exact']['f1']}")
    print(f"wrote {args.analysis_out}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=int, default=10, choices=[5, 10])
    ap.add_argument("--out", default="results/dec16_cuad_trained_roberta.jsonl")
    ap.add_argument("--analysis-out", default="results/dec16_cuad_trained_roberta_analysis.json")
    ap.add_argument("--maxlen", type=int, default=512)
    ap.add_argument("--stride", type=int, default=128)
    ap.add_argument("--max-ans", type=int, default=200)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--dtype", default="fp32", choices=["fp32","bf16","int8"])
    ap.add_argument("--benchmark", type=int, default=0, help="run only N windows, extrapolate")
    ap.add_argument("--limit-pairs", type=int, default=0)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--per-stratum", type=int, default=0,
                    help="label-stratified systematic subsample, N multi + N single (5 clean labels)")
    ap.add_argument("--model-path", default="", help="local snapshot dir (offline load)")
    args = ap.parse_args()
    if args.score: score(args)
    else: run(args)

if __name__ == "__main__":
    main()
