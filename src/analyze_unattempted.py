#!/usr/bin/env python3
"""Paper 3 — decompose WHY models fail to attempt gold fields (offline).

For every (dataset, model, gold field NOT attempted), classify the cause:
  DOC_NO_OUTPUT   doc produced no parseable output at all (rows == 0)
  MODEL_FAULT     gold value (or a normalised/date variant) IS in the
                  truncated text the model actually saw -> the model missed
                  a visible value
  TRUNCATION      value in the full load-time text but cut off by the
                  12000-char truncation window
  COVERAGE        value absent from the full load-time text (extraction /
                  OCR pipeline never produced it)
  NOT_A_TEXT_SPAN gold value is not a text span at all: boolean True/False,
                  a serialised nested dict/list (str(v) repr), or a very
                  short value (norm < 4 chars) whose string match is
                  meaningless. The naive match result is still recorded.

Explicit abstention (a row with an empty / N/A pred for a gold key) is
ATTEMPTED by definition (it has a row), so it cannot appear among the
unattempted fields; it is reported separately as context. Raw model
responses were not stored, so no finer abstention signal is recoverable.

Load-time text reconstruction (ExtractBench only — CUAD/Kleister text is
static, verified by the probe: gold_occurrences recompute 100%):
  .txt mtimes show three groups: 141 static files written 19:04 (pypdf
  text layer, never OCR'd), 69 scanned docs OCR-filled 19:06-19:18
  (wave 1), 42 thin docs OCR-filled 19:46-20:20 (wave 2, --thin).
  flash/haiku loaded after wave 1 but before wave 2 (they have rows for
  all 69 wave-1 docs, but 37/42 thin docs produced no rows), so for
  wave-2 docs their seen text is the pypdf layer (re-extracted now).
  qwen/mini loaded after ~20:03 (proven: correct rows whose values exist
  only in OCR text of files filled 19:56-20:03), sonnet/gpt5 ran Dec 9;
  all three groups see the current .txt. A per-model load-time lower
  bound is computed and reported.

No API calls. Deterministic. Uses src/rq3_routing.py loaders/scoring.

Usage (from the repo root):
    .venv/bin/python src/analyze_unattempted.py [--out-dir results]
"""
import argparse
import ast
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "src"))
import rq3_routing as R  # noqa: E402

RESULTS = os.path.join(BASE, "results")
DATA = os.path.join(BASE, "data")
MAX_CHARS = 12000
STRATA = ("single", "repeated-identical", "repeated-conflicting")

# Validation gate A: unattempted rates must reproduce the human-routing run.
with open(os.path.join(RESULTS, "rq3_human_routing_2026-12-10.json"),
          encoding="utf-8") as fh:
    HUMAN = json.load(fh)

EMPTY_PREDS = {"", "n/a", "na", "null", "none", "not found", "not applicable",
               "not stated", "not specified", "unknown", "-", "nil", "nil."}

MONTHS = ["january", "february", "march", "april", "may", "june", "july",
          "august", "september", "october", "november", "december"]
MON_ABBR = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep",
            "sept", "oct", "nov", "dec"]
ORDINAL = {1: "1st", 2: "2nd", 3: "3rd", 21: "21st", 22: "22nd", 23: "23rd",
           31: "31st"}


# ---------------------------------------------------------------------------
# Token-level normalisation (same rules as R.norm, applied per token so
# character offsets survive).
# ---------------------------------------------------------------------------
def tok_norm(tok):
    t = str(tok).lower().replace("_", " ")
    t = t.replace("$", "").replace("£", "").replace(",", "")
    t = t.strip(".,;:()[]{}\"'’“”")
    if not t:
        return ""
    # parenthesised numeric value is negative, e.g. "(1,000)" -> "-1000"
    if len(t) >= 2 and t.startswith("(") and t.endswith(")"):
        inner = t[1:-1].strip()
        if re.fullmatch(r"-?[\d\s.]+", inner):
            return "-" + tok_norm(inner)
        t = inner.strip(".,;:()[]{}\"'’“”")
    # numeric: drop a trailing all-zero decimal, collapse trailing zeros
    # in the fraction, e.g. "103373.00" -> "103373", "103373.50" -> "103373.5"
    m = re.fullmatch(r"(-?\d+)\.(\d+)", t)
    if m:
        frac = m.group(2).rstrip("0")
        t = m.group(1) if not frac else m.group(1) + "." + frac
    return t


def norm_tokens(text):
    """[(norm_token, start_char_offset)] for whitespace-delimited tokens.
    Underscores are word separators (same rule as R.norm), so one raw
    token can yield several norm tokens; offsets track the raw piece."""
    out = []
    for m in re.finditer(r"\S+", text):
        raw = m.group(0)
        pos = m.start()
        for piece in raw.split("_"):
            if piece:
                nt = tok_norm(piece)
                if nt:
                    out.append((nt, pos))
            pos += len(piece) + 1
    return out


def need_tokens(gold):
    """Norm tokens of a gold value, splitting on whitespace and '_'."""
    out = []
    for word in str(gold).split():
        for piece in word.split("_"):
            if piece:
                nt = tok_norm(piece)
                if nt:
                    out.append(nt)
    return out


def subseq_find(need, hay_tokens):
    """Contiguous token-subsequence search. need/hay are norm-token lists.
    Returns the token index of the match or -1. The joined-string hit is
    verified against the token list; a linear scan is the fallback."""
    if not need:
        return -1
    hay = [t for t, _ in hay_tokens]
    if len(need) > len(hay):
        return -1
    hay_joined = " " + " ".join(hay) + " "
    needle = " " + " ".join(need) + " "
    pos = hay_joined.find(needle)
    if pos >= 0:
        j = hay_joined.count(" ", 0, pos + 1) - 1
        if 0 <= j <= len(hay) - len(need) and hay[j:j + len(need)] == need:
            return j
    for i in range(len(hay) - len(need) + 1):
        if hay[i:i + len(need)] == need:
            return i
    return -1


def date_variants(gold):
    """Text variants of a date gold value (ISO or MM/DD/YYYY)."""
    g = gold.strip()
    out = []
    m = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", g)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    else:
        m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", g)
        if not m:
            m = re.fullmatch(r"(\d{1,2})-(\d{1,2})-(\d{4})", g)
        if not m:
            return out
        mo, d, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if not (1 <= mo <= 12 and 1 <= d <= 31):
        return out
    mon, abr = MONTHS[mo - 1], MON_ABBR[mo - 1]
    dd = ORDINAL.get(d, f"{d}th")
    out += [
        f"{d} {mon} {y}", f"{dd} {mon} {y}", f"{d} {abr} {y}",
        f"{mon} {d} {y}", f"{mon} {dd} {y}", f"{abr} {d} {y}",
        f"{d:02d}/{mo:02d}/{y}", f"{d}/{mo}/{y}", f"{mo:02d}/{d:02d}/{y}",
        f"{d:02d}-{mo:02d}-{y}", f"{d}.{mo:02d}.{y}",
        f"{y}-{mo:02d}-{d:02d}", f"{y}/{mo:02d}/{d:02d}",
        f"{d} {mon} {str(y)[2:]}",
    ]
    return out


def gapped_find(need, hay_tokens, extra=8):
    """Ordered (not necessarily contiguous) token subsequence within a
    window of len(need)+extra tokens. Only for need >= 4 tokens (long
    values such as addresses, whose pieces sit on different form lines).
    Returns the token index of the first token or -1."""
    hay = [t for t, _ in hay_tokens]
    if len(need) < 4:
        return -1
    W = len(need) + extra
    for i, t in enumerate(hay):
        if t != need[0]:
            continue
        k = 0
        j = i
        while j < min(i + W, len(hay)) and k < len(need):
            if hay[j] == need[k]:
                k += 1
            j += 1
        if k == len(need):
            return i
    return -1


def digit_flex_find(gold, text):
    """Find a numeric gold value in text allowing commas, spaces and
    dots between its digits (OCR splits '37,169' as '37, 169').
    Only for values with >= 4 digits; digit order and digit-run
    boundaries are enforced. Returns the char offset or None."""
    digits = re.sub(r"\D", "", R.norm(gold))
    if len(digits) < 4:
        return None
    pat = r"(?<![0-9])" + r"[,\s.]*".join(re.escape(ch) for ch in digits) \
        + r"(?![0-9])"
    m = re.search(pat, text)
    return m.start() if m else None


def match_levels(gold, text, toks=None):
    """Match gold against text at increasing normalisation levels.
    Returns (level, char_offset) with level 0 = no match:
      1 exact substring, 2 case-insensitive substring,
      3 normalised token subsequence, 4 date-variant token subsequence,
      5 gapped ordered token subsequence (long values split across lines),
      6 digit-flexible numeric match (commas/spaces/dots between digits).
    toks: precomputed norm_tokens(text) (computed if not given)."""
    if not gold or not text:
        return 0, None
    i = text.find(gold)
    if i >= 0:
        return 1, i
    low_text = text.lower()
    i = low_text.find(gold.lower())
    if i >= 0:
        return 2, i
    if toks is None:
        toks = norm_tokens(text)
    need = need_tokens(gold)
    if need:
        j = subseq_find(need, toks)
        if j >= 0:
            return 3, toks[j][1]
        for var in date_variants(gold):
            vneed = need_tokens(var)
            j = subseq_find(vneed, toks)
            if j >= 0:
                return 4, toks[j][1]
        j = gapped_find(need, toks)
        if j >= 0:
            return 5, toks[j][1]
    off = digit_flex_find(gold, text)
    if off is not None:
        return 6, off
    return 0, None


def value_kind(v):
    """bool / nested / short / normal. bool and nested gold values are not
    text spans; short values (<4 normalised chars) match spuriously."""
    s = str(v)
    if s in ("True", "False"):
        return "bool"
    if s.startswith("{") or s.startswith("["):
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, (dict, list)):
                return "nested"
        except (ValueError, SyntaxError):
            pass
        return "nested"  # serialised-looking even if unparseable
    if len(R.norm(s)) < 4:
        return "short"
    return "normal"


# ---------------------------------------------------------------------------
# ExtractBench load-time text
# ---------------------------------------------------------------------------
def txt_mtime_group():
    """mtime group per ExtractBench doc: static / wave1 / wave2."""
    from datasets import load_dataset
    ds = load_dataset("llamaindex/ExtractBench", split="short")
    groups = {}
    for i in range(min(252, len(ds))):
        pdf = ds[i].get("pdf") or ""
        stem = os.path.basename(pdf)[:-4]
        p = os.path.join(DATA, "extractbench", "docs", "short", stem + ".txt")
        mt = datetime.fromtimestamp(os.path.getmtime(p)).strftime("%H:%M")
        if mt == "19:04":
            groups[f"extractbench-short-{i}"] = "static"
        elif "19:06" <= mt <= "19:18":
            groups[f"extractbench-short-{i}"] = "wave1"
        elif "19:46" <= mt <= "20:20":
            groups[f"extractbench-short-{i}"] = "wave2"
        else:
            groups[f"extractbench-short-{i}"] = "other:" + mt
    return groups, ds


def pypdf_layer_text():
    """Re-extract the pypdf text layer for every ExtractBench doc."""
    import pypdf
    from datasets import load_dataset
    ds = load_dataset("llamaindex/ExtractBench", split="short")
    out = {}
    for i in range(min(252, len(ds))):
        pdf = ds[i].get("pdf") or ""
        stem = os.path.basename(pdf)[:-4]
        pdf_path = os.path.join(DATA, "extractbench", "docs", "short",
                                stem + ".pdf")
        try:
            reader = pypdf.PdfReader(pdf_path)
            text = "\n".join((p.extract_text() or "") for p in reader.pages)
        except Exception:
            text = ""
        out[f"extractbench-short-{i}"] = text
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    out_dir = os.path.join(BASE, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    report = {"meta": {
        "max_chars": MAX_CHARS,
        "method": "gold value matched against the exact truncated text the "
                  "model saw (text[:12000]), levels exact -> case-insensitive "
                  "-> normalised tokens -> date variants -> gapped ordered "
                  "subsequence -> digit-flexible numeric; then full text",
        "note": "CUAD/Kleister text is static (probe: gold_occurrences "
                "recompute 100%). ExtractBench load-time text is "
                "reconstructed from .txt mtimes + pypdf layer (see "
                "load_time_bounds).",
    }, "datasets": {}, "load_time_bounds": {}, "abstention": {}}

    for ds in ["cuad", "kleister", "extractbench"]:
        docs = R.LOADERS[ds]()
        by_id = {d["doc_id"]: d for d in docs}
        gold_map = {}   # (doc, key) -> value
        gold_stratum = {}
        for d in docs:
            for k, v in d["gold"]:
                gold_map[(d["doc_id"], k)] = v
                gold_stratum[(d["doc_id"], k)] = R.gold_stratum(d, k, v)
        ngold = len(gold_map)

        # ---- ExtractBench load-time text ----
        seen_text = {}  # (model, doc) -> full load-time text
        groups = {}
        layer = {}
        if ds == "extractbench":
            groups, _ = txt_mtime_group()
            layer = pypdf_layer_text()
            # Gate D: re-extracted pypdf layer must equal the .txt cache
            # for static docs (the cache IS the pypdf output there).
            d_match = d_mismatch = 0
            for d in by_id:
                if groups.get(d) == "static":
                    if layer[d] == by_id[d]["text"]:
                        d_match += 1
                    else:
                        d_mismatch += 1
            report.setdefault("fidelity", {})[ds] = {
                "pypdf_reextract_vs_cache_static_docs":
                    {"match": d_match, "mismatch": d_mismatch}}
            print(f"[{ds}] pypdf re-extract vs cache (static docs): "
                  f"match={d_match} mismatch={d_mismatch}", flush=True)

        ds_out = {"ngold": ngold, "ndocs": len(docs), "models": {}}
        report["datasets"][ds] = ds_out

        for m in R.DATASET_MODELS[ds]:
            rows = R.load_rows(ds, m)
            ded = R.dedupe_first(rows)
            docs_with_rows = {r["doc"] for r in rows}
            attempted_gold = sum(1 for (doc, key) in gold_map
                                 if (doc, key) in ded)
            coverage = attempted_gold / ngold if ngold else 0.0

            # ---- Gate A: reproduce the human-routing coverage ----
            exp_cov = HUMAN["datasets"][ds]["models"][m][
                "attempted_gold_coverage"]
            gate_a = abs(coverage - exp_cov) < 0.001
            print(f"[{ds}/{m}] coverage={coverage:.4f} expected={exp_cov:.4f} "
                  f"gateA={'PASS' if gate_a else 'FAIL'}", flush=True)
            assert gate_a, f"coverage mismatch {ds}/{m}"

            # ---- load-time text per doc for this model ----
            def seen_full(doc_id):
                if ds != "extractbench":
                    return by_id[doc_id]["text"]
                g = groups.get(doc_id)
                if g in ("static", "wave1"):
                    return by_id[doc_id]["text"]
                if g == "wave2":
                    if m in ("sonnet", "gpt5", "qwen", "mini"):
                        return by_id[doc_id]["text"]
                    return layer[doc_id]  # flash/haiku loaded pre-wave-2
                return by_id[doc_id]["text"]

            # ---- load-time lower bound (ExtractBench): latest .txt mtime
            # among docs where the model has a correct row whose gold value
            # is absent from the pypdf layer (OCR-only correct) ----
            lb = None
            if ds == "extractbench":
                from datasets import load_dataset as _ld  # noqa
                ds_hf = _ld("llamaindex/ExtractBench", split="short")
                mt = {}
                for i in range(min(252, len(ds_hf))):
                    pdf = ds_hf[i].get("pdf") or ""
                    stem = os.path.basename(pdf)[:-4]
                    p = os.path.join(DATA, "extractbench", "docs", "short",
                                     stem + ".txt")
                    mt[f"extractbench-short-{i}"] = datetime.fromtimestamp(
                        os.path.getmtime(p))
                best = None
                for (doc, key), r in ded.items():
                    if not r["correct"] or (doc, key) not in gold_map:
                        continue
                    v = gold_map[(doc, key)]
                    if R.count_occurrences(v, layer.get(doc, "")) == 0:
                        if best is None or mt[doc] > best:
                            best = mt[doc]
                lb = best.strftime("%Y-%m-%d %H:%M") if best else None
                report["load_time_bounds"][m] = lb
                print(f"[{ds}/{m}] load-time lower bound: {lb}", flush=True)

            # ---- Gate B (sanity): correct normal-value rows must be
            # visible in the truncated seen text ----
            # per-doc token cache: (trunc_tokens, full_tokens)
            tok_cache = {}

            def toks_for(doc_id):
                if doc_id not in tok_cache:
                    full = seen_full(doc_id)
                    tok_cache[doc_id] = (norm_tokens(full[:MAX_CHARS]),
                                         norm_tokens(full))
                return tok_cache[doc_id]

            san_tot = san_ok = 0
            san_miss_examples = []
            for (doc, key), r in ded.items():
                if not r["correct"] or (doc, key) not in gold_map:
                    continue
                v = gold_map[(doc, key)]
                if value_kind(v) != "normal":
                    continue
                san_tot += 1
                trunc_toks, _ = toks_for(doc)
                lvl, _ = match_levels(v, seen_full(doc)[:MAX_CHARS],
                                      toks=trunc_toks)
                if lvl > 0:
                    san_ok += 1
                elif len(san_miss_examples) < 5:
                    san_miss_examples.append((doc, key, v[:50]))
            san_rate = san_ok / san_tot if san_tot else 1.0
            print(f"[{ds}/{m}] sanity gate B: correct+normal visible in "
                  f"truncated seen text: {san_ok}/{san_tot} "
                  f"({san_rate:.3f})", flush=True)

            # ---- classify every unattempted field ----
            counts = Counter()
            by_stratum = defaultdict(Counter)
            level_counts = Counter()   # match level in truncated text
            trunc_offsets = []
            model_fault_by_key = Counter()
            model_fault_doclen = []
            doclen_all = []
            unatt_by_kind = Counter()
            for (doc, key), v in gold_map.items():
                if (doc, key) in ded:
                    continue
                s = gold_stratum[(doc, key)]
                kind = value_kind(v)
                unatt_by_kind[kind] += 1
                doclen_all.append(len(by_id[doc]["text"]))
                if doc not in docs_with_rows:
                    # doc produced no parseable output at all
                    seen = seen_full(doc)
                    if (ds == "extractbench" and m in ("flash", "haiku")
                            and groups.get(doc) == "wave2"):
                        sub = "thin_text_at_load_wave2_pending"
                    elif len(seen) == 0:
                        sub = "empty_text_at_load"
                    elif len(seen) < 300:
                        sub = "thin_text_at_load"
                    else:
                        sub = "usable_text_no_output"
                    counts["DOC_NO_OUTPUT:" + sub] += 1
                    by_stratum[s]["DOC_NO_OUTPUT:" + sub] += 1
                    continue
                if kind != "normal":
                    counts["NOT_A_TEXT_SPAN:" + kind] += 1
                    by_stratum[s]["NOT_A_TEXT_SPAN:" + kind] += 1
                    continue
                trunc = seen_full(doc)[:MAX_CHARS]
                trunc_toks, full_toks = toks_for(doc)
                lvl, _ = match_levels(v, trunc, toks=trunc_toks)
                level_counts[lvl] += 1
                if lvl > 0:
                    counts["MODEL_FAULT"] += 1
                    by_stratum[s]["MODEL_FAULT"] += 1
                    model_fault_by_key[key] += 1
                    model_fault_doclen.append(len(by_id[doc]["text"]))
                    continue
                full = seen_full(doc)
                lvl_f, off = match_levels(v, full, toks=full_toks)
                if lvl_f > 0:
                    counts["TRUNCATION"] += 1
                    by_stratum[s]["TRUNCATION"] += 1
                    if off is not None:
                        trunc_offsets.append(off)
                    continue
                counts["COVERAGE"] += 1
                by_stratum[s]["COVERAGE"] += 1

            n_unatt = ngold - attempted_gold
            assert sum(counts.values()) == n_unatt, \
                f"cause shares do not sum: {ds}/{m}"
            import statistics
            off_med = statistics.median(trunc_offsets) if trunc_offsets else None
            off_p90 = (sorted(trunc_offsets)[int(len(trunc_offsets) * 0.9)]
                       if trunc_offsets else None)

            ds_out["models"][m] = {
                "ngold": ngold,
                "attempted_gold": attempted_gold,
                "coverage": round(coverage, 4),
                "unattempted": n_unatt,
                "unattempted_rate": round(1 - coverage, 4),
                "causes": dict(counts),
                "cause_shares": {k: round(v / n_unatt, 4) if n_unatt else 0.0
                                 for k, v in counts.items()},
                "by_stratum": {s: dict(by_stratum[s]) for s in STRATA},
                "match_level_in_truncated_text": {
                    "0_none": level_counts[0], "1_exact": level_counts[1],
                    "2_case_insensitive": level_counts[2],
                    "3_normalised": level_counts[3],
                    "4_date_variant": level_counts[4],
                    "5_gapped": level_counts[5],
                    "6_digit_flex": level_counts[6]},
                "truncation_first_offset_chars": {
                    "n": len(trunc_offsets), "median": off_med, "p90": off_p90,
                    "min": min(trunc_offsets) if trunc_offsets else None,
                    "max": max(trunc_offsets) if trunc_offsets else None},
                "model_fault_by_key_top": model_fault_by_key.most_common(12),
                "model_fault_doc_chars_median":
                    statistics.median(model_fault_doclen)
                    if model_fault_doclen else None,
                "all_unattempted_doc_chars_median":
                    statistics.median(doclen_all) if doclen_all else None,
                "unattempted_by_value_kind": dict(unatt_by_kind),
                "sanity_gate_B_correct_visible": {
                    "ok": san_ok, "total": san_tot,
                    "rate": round(san_rate, 4),
                    "miss_examples": san_miss_examples},
                "load_time_lower_bound": lb,
            }

        # ---- abstention context: empty-pred rows for GOLD keys (attempted) ----
        abst = {}
        for m in R.DATASET_MODELS[ds]:
            rows = R.load_rows(ds, m)
            ded = R.dedupe_first(rows)
            by_kind = Counter()
            total = 0
            for (doc, key), r in ded.items():
                if (doc, key) not in gold_map:
                    continue
                p = r.get("pred")
                ps = "" if p is None else str(p).strip().lower()
                if ps in EMPTY_PREDS:
                    total += 1
                    by_kind[value_kind(gold_map[(doc, key)])] += 1
            abst[m] = {"empty_pred_gold_rows": total,
                       "by_value_kind": dict(by_kind)}
        report["abstention"][ds] = abst

    with open(os.path.join(out_dir, "unattempted_decomposition_2026-12-10.json"),
              "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False)
    print("wrote results/unattempted_decomposition_2026-12-10.json")


if __name__ == "__main__":
    main()
