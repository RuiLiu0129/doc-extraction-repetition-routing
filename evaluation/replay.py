"""Offline replay. Place data.zip and the results directory under the chosen input root."""

import csv
import hashlib
import json
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
out = Path("tables")
out.mkdir(exist_ok=True)
R = root / "results"


def save(name, rows):
    with (out / (name + ".csv")).open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def norm(s):
    s = re.sub(
        r"\s+",
        " ",
        str(s).lower().replace("_", " ").translate(str.maketrans("", "", "$,£")),
    ).strip()
    if s.startswith("(") and s.endswith(")"):
        s = s[1:-1].strip()
        if re.fullmatch(r"-?[\d\s.,]+", s):
            return "-" + norm(s)
    return re.sub(r"^(-?\d+)\.0+$", r"\1", s.strip("()").strip())


def words(t):
    return set(re.sub("[.,;:]", "", t).lower().replace("/", " ").split(" "))


def jac(a, b):
    return len(a & b) / len(a | b) if a or b else 0


models = ["mini", "qwen", "flash", "haiku", "sonnet", "gpt5", "geminipro"]
patterns = [
    "*5-mini",
    "*qwen*2507",
    "*3-flash-preview",
    "*haiku-4.5",
    "*sonnet-4.5",
    "*gpt-5",
    "*3.1-pro-preview",
]


def load(pattern):
    rows = {}
    files = sorted(R.glob(pattern))
    assert files, pattern
    for f in files:
        for ln in f.read_text(encoding="utf8").splitlines():
            if not ln.strip():
                continue
            v = json.loads(ln)
            rows.setdefault((int(v["doc"].split("-")[-1]), v["key"]), v)
    return rows


assert (
    hashlib.sha256((root / "data.zip").read_bytes()).hexdigest()
    == "f8161d18bea4e9c05e78fa6dda61c19c846fb8087ea969c172753bc2f45b999a"
)
docs = json.loads(zipfile.ZipFile(root / "data.zip").read("test.json"))["data"]
g = {}
ctx = {}
questions = {}
multi = []
single = []
for i, d in enumerate(docs):
    (p,) = d["paragraphs"]
    ctx[i] = p["context"]
    txt = norm(ctx[i])
    for q in p["qas"]:
        if not q["answers"]:
            continue
        lab = re.search('related to "([^"]+)"', q["question"])[1]
        k = i, lab
        questions[k] = q["question"]
        a = g[k] = [v["text"] for v in q["answers"]]
        if len(set(map(norm, a))) >= 2:
            if lab not in ("Parties", "Effective Date"):
                multi.append(k)
        elif len(a) == 1 and (len(norm(a[0])) < 2 or txt.count(norm(a[0])) < 2):
            single.append(k)
labels = sorted({k[1] for k in multi} & {k[1] for k in single})
M, S = [[k for k in ks if k[1] in labels] for ks in [multi, single]]
assert (len(g), len(multi), len(M), len(S), len(labels)) == (1244, 367, 366, 507, 34)
ids = sorted({k[0] for k in M + S}, key=lambda i: f"cuad-test-{i}")
rng = random.Random(20261215)
B = np.array(
    [
        np.bincount([rng.randrange(len(ids)) for _ in ids], minlength=len(ids))
        for j in range(10000)
    ]
)
B = np.vstack([np.ones(len(ids)), B])
wm = B[:, [ids.index(i) for i, l in M]]
ws = B[:, [ids.index(i) for i, l in S]]
for l in labels:
    ix = [j for j, k in enumerate(S) if k[1] == l]
    ws[:, ix] *= sum(k[1] == l for k in M) / np.maximum(
        ws[:, ix].sum(1, keepdims=True), 1
    )


def metrics(k, v):
    t = str(v.get("pred", ""))
    if not t.strip():
        return [0] * 9
    a = g[k]
    p = norm(t)
    ov = [jac(words(t), words(x)) >= 0.5 for x in a]
    return [
        1,
        p in list(map(norm, a)),
        t in a,
        any(ov),
        np.mean(ov),
        sum(ov),
        t in ctx[k[0]],
        ctx[k[0]].count(t) == 1,
        sum(norm(x) in p for x in set(a)) >= 2,
    ]


def score(w, x):
    counts = w @ x
    return 2 * counts[:, 1:5] / (counts[:, 0] + w.sum(1))[:, None]


def ci(x):
    return np.sort(x)[[250, 9750]]


ref = json.loads((R / "review_official_2026-12-16.json").read_bytes())[
    "W_label_standardised_overlap"
]["models"]
ref.update(
    json.loads((R / "dec16_expensive_standardised_2026-12-16.json").read_bytes())[
        "expensive"
    ]
)
comparisons = []
summary = []
pred = {}
matched = {}
for m in models:
    rows = pred[m] = load(
        ("legA_fulllabel_" if m in models[:4] else "dec16_cuad41_") + m + "*.jsonl"
    )
    x = matched[m] = {k: metrics(k, rows.get(k, {})) for k in multi + S}

    def f(ks, values=x):
        return np.array([values[k] for k in ks])

    u = f(multi).sum(0)
    att = u[0]
    summary.append(
        {
            "model": m,
            "attempted": int(att),
            "exact_hits": int(u[1]),
            "literal_hits": int(u[2]),
            "exact_f1": 2 * u[1] / (367 + att),
            "literal_f1": 2 * u[2] / (367 + att),
            "raw_source": int(u[6]),
            "unique_source": int(u[7]),
            "official_overlap_f1": 2 * u[3] / (367 + att),
            "unconditional_overlap": u[3] / 367,
            "span_hits": int(u[5]),
            "annotations": sum(len(g[k]) for k in multi),
            "span_recall": u[5] / sum(len(g[k]) for k in multi),
        }
    )
    a, b = score(wm, f(M)), score(ws, f(S))
    for j, metric in enumerate(
        ["normalized", "literal", "overlap", "uniform_reference_overlap"]
    ):
        gap = b[:, j] - a[:, j]
        lo, hi = ci(gap[1:])
        if j in [0, 2]:
            orig = ref[m][["set_exact_ref", "unused", "official_tok_jac05"][j]]
            assert np.allclose(
                [gap[0], lo, hi],
                [orig["gap_std_single_minus_multi_f1"], *orig["gap_ci95"]],
                atol=0.00006,
            ), (m, metric, gap[0], lo, hi, orig)
        comparisons.append(
            {
                "model": m,
                "metric": metric,
                "multi": a[0, j],
                "single": b[0, j],
                "gap": gap[0],
                "lower": lo,
                "upper": hi,
                "sim_low": np.quantile(gap[1:], 0.025 / 7),
                "sim_high": np.quantile(gap[1:], 1 - 0.025 / 7),
            }
        )
        print(m, metric, *np.round([a[0, j], b[0, j], gap[0], lo, hi], 3))
save("multi367", summary)
save("gaps", comparisons)


short = {
    "Document Name",
    "Parties",
    "Agreement Date",
    "Effective Date",
    "Expiration Date",
    "Governing Law",
    "Notice Period To Terminate Renewal",
    "Termination For Convenience",
    "Price Restrictions",
    "Minimum Commitment",
}
ng = np.array([sum(k[0] == i and k[1] in short for k in g) for i in range(102)])
assert ng.sum() == 605
cached = json.loads((R / "offline_analyses_schema_2026-12-13.json").read_bytes())[
    "cost_latency"
]
base = json.loads((R / "w346_offline_2026-12-16.json").read_bytes())["cuad_baselines"]
cost = {}
ten = {}
scores = []
bydoc = {}
first = {}
for m, pt in zip(models, patterns):
    key = "gemini" if m == "geminipro" else m
    cost[m] = cached["cuad/" + key]["cost_per_doc"]
    for ds, suffix, N in [
        ("cuad", "test102", 605),
        ("kleister", "kleister-dev0", 3423),
        ("extractbench", "extractbench-short", 7440),
    ]:
        files = list(
            R.glob("openrouter_" + pt + "_" + suffix + "_fulltext_schema.jsonl")
        )
        assert len(files) == 1, files
        rows = {}
        for ln in files[0].read_text(encoding="utf8").splitlines():
            if ln.strip():
                v = json.loads(ln)
                rows.setdefault((v["doc"], v["key"]), v)
        correct = sum(v["correct"] for v in rows.values())
        if ds == "cuad":
            ten[m] = [{} for i in range(102)]
            for (d, k), v in rows.items():
                i = int(d.split("-")[-1])
                val = norm(v["pred"])
                hit = bool(val) and val in list(map(norm, g.get((i, k), [])))
                ten[m][i][k] = (hit, v.get("confidence") or 0, v["correct"])

            def stats(j, m=m):
                return np.array(
                    [
                        [sum(z[j] for z in d.values()), len(d) + ng[i]]
                        for i, d in enumerate(ten[m])
                    ]
                )

            bydoc[m] = stats(0)
            first[m] = stats(2)
            correct = int(bydoc[m][:, 0].sum())
            assert abs(2 * correct / (N + len(rows)) - base[key]["set"]) < 1e-9
        scores.append(
            {
                "dataset": ds,
                "model": m,
                "attempts": len(rows),
                "hits": correct,
                "gold": N,
                "f1": 2 * correct / (N + len(rows)),
                "cost": cached[ds + "/" + key]["cost_per_doc"],
            }
        )
save("baselines", scores)


def f1(t):
    return 2 * t[..., 0] / np.maximum(1, t[..., 1])


flips = []
for c in models[:4]:
    for e in models[4:]:
        y, z = [f1(t[e]) > f1(t[c]) + 0.02 for t in [first, bydoc]]
        flips.append(
            {
                "cheap": c,
                "expensive": e,
                "first_positive": int(y.sum()),
                "any_positive": int(z.sum()),
                "changed": int((y != z).sum()),
            }
        )
save("routing_labels", flips)


def policy(c, e, t):
    res = []
    for i, (low, high) in enumerate(zip(ten[c], ten[e])):
        final = low.copy()
        esc = not low or min(v[1] for v in low.values()) < t
        if esc:
            final.update(
                {k: v for k, v in high.items() if k not in low or low[k][1] < t}
            )
        res.append(
            [
                sum(v[0] for v in final.values()),
                len(final) + ng[i],
                cost[c] + esc * cost[e],
                int(esc),
            ]
        )
    return np.array(res)


def solo(m):
    return np.column_stack((bydoc[m], np.full(102, cost[m]), np.zeros(102)))


q = solo("qwen")
s = solo("sonnet")
rng = np.random.default_rng(20261216)
boot = rng.multinomial(102, np.full(102, 1 / 102), 10000)


def evaluate(name, x):
    outrow = {
        "policy": name,
        "f1": f1(x.sum(0)),
        "cost": x[:, 2].mean(),
        "escalation": x[:, 3].mean(),
    }
    for tag, target in [("qwen", q), ("sonnet", s)]:
        dif = f1(boot @ x) - f1(boot @ target)
        lo, hi = np.quantile(dif, [0.025, 0.975])
        outrow.update(
            {
                tag + "_diff": f1(x.sum(0)) - f1(target.sum(0)),
                tag + "_low": lo,
                tag + "_high": hi,
                tag + "_costdiff": np.mean(x[:, 2] - target[:, 2]),
            }
        )
    return outrow


grid = [50, 60, 70, 80, 85, 90, 95, 98, 99, 100]
pol = {"qwen": q, "sonnet": s, **{str(t): policy("qwen", "sonnet", t) for t in grid}}
assert round(f1(pol["95"].sum(0)), 3) == 0.528
report = [evaluate(k, v) for k, v in pol.items()]
# Fixed pair, repeated five-fold selection. No test-fold outcome is used to choose an action.
folds = []
runs = []
for repeat in range(20):
    split = np.array_split(rng.permutation(102), 5)
    for margin in [0, 0.01, 0.02]:
        held = np.zeros_like(q)
        for h, test in enumerate(split):
            train = np.setdiff1d(np.arange(102), test)
            target = f1(s[train].sum(0)) - margin
            ok = [k for k, v in pol.items() if f1(v[train].sum(0)) >= target]
            k = min(
                ok, key=lambda k: (pol[k][train, 2].mean(), -f1(pol[k][train].sum(0)))
            )
            held[test] = pol[k][test]
            folds.append(
                {
                    "repeat": repeat,
                    "margin": margin,
                    "fold": h,
                    "choice": k,
                    "test": " ".join(map(str, test)),
                }
            )
        runs.append(
            {
                "repeat": repeat,
                "margin": margin,
                "F1": f1(held.sum(0)),
                "cost": held[:, 2].mean(),
                "hit": int(f1(held.sum(0)) >= f1(s.sum(0)) - margin),
            }
        )
        if repeat == 0:
            report.append(evaluate("oof_" + str(margin), held))
save("policies", report)
save("folds", folds)
save("repeats", runs)
for margin in [0, 0.01, 0.02]:
    t = [v for v in runs if v["margin"] == margin]
    print(
        margin,
        "mean F1, cost, success",
        np.mean([[v["F1"], v["cost"], v["hit"]] for v in t], axis=0),
        Counter(v["choice"] for v in folds if v["margin"] == margin),
    )


lists = []
cats = []
pool = defaultdict(list)
for m in models:
    freq = Counter()
    for k in multi:
        t = str(pred[m].get(k, {}).get("pred", ""))
        p = norm(t)
        a = list(map(norm, g[k]))
        cat = (
            "missing"
            if not t.strip()
            else "literal"
            if t in g[k]
            else "normalized_only"
            if p in a
            else "contains_multiple"
            if sum(x in p for x in a) > 1
            else "contains_one"
            if any(x in p for x in a)
            else "inside"
            if any(p in x for x in a)
            else "other"
        )
        freq[cat] += 1
        if cat != "missing" and len(t) <= 5000:
            pool[cat].append((m, k, t))
    cats.append(
        dict(
            model=m,
            **{
                cat: freq[cat]
                for cat in [
                    "missing",
                    "literal",
                    "normalized_only",
                    "contains_multiple",
                    "contains_one",
                    "inside",
                    "other",
                ]
            },
        )
    )
    if m not in models[:4]:
        continue
    rows = load("listspans_" + m + "*_2026-12-15.jsonl")
    x = np.zeros((102, 9))
    for k in multi:
        a = set(map(norm, g[k]))
        ps = [norm(v) for v in rows.get(k, {}).get("pred_list", []) if str(v).strip()]
        hits = len(set(ps) & a)
        x[k[0]] += [
            int(bool(ps) and ps[0] in a),
            1 + bool(ps),
            hits,
            len(ps),
            len(a),
            min(len(ps), len(a)),
            hits > 0,
            matched[m][k][1],
            1 + matched[m][k][0],
        ]
    h, d, tp, n, nt, cap, anyhit, u, v = x.sum(0)
    bootx = boot @ x
    diff = f1(bootx) - f1(bootx[:, 7:])
    lo, hi = np.quantile(diff, [0.025, 0.975])

    def first_stats(k, rows=rows):
        ps = [str(v) for v in rows.get(k, {}).get("pred_list", []) if str(v).strip()]
        return [int(bool(ps)), int(bool(ps) and norm(ps[0]) in set(map(norm, g[k])))]

    def weighted(w, ks, fn):
        a = w @ np.array([fn(k) for k in ks])
        return 2 * a[:, 1] / (w.sum(1) + a[:, 0])

    def lift(w, ks, model_rows=matched[m]):
        return weighted(w, ks, first_stats) - weighted(
            w, ks, lambda item: model_rows[item][:2]
        )

    mg, sg = lift(wm, M), lift(ws, S)
    interaction = mg - sg
    il, iu = ci(interaction[1:])
    lists.append(
        {
            "model": m,
            "multi366_lift": mg[0],
            "single_std_lift": sg[0],
            "interaction": interaction[0],
            "interaction_low": il,
            "interaction_high": iu,
            "adj_low": np.quantile(diff, 0.025 / 4),
            "adj_high": np.quantile(diff, 1 - 0.025 / 4),
            "first_f1": 2 * h / d,
            "direct_f1": 2 * u / v,
            "delta": 2 * h / d - 2 * u / v,
            "lower": lo,
            "upper": hi,
            "fields_any": anyhit,
            "items": n,
            "field_cap": cap,
            "correct": tp,
            "recall": tp / nt,
            "ceiling": cap / nt,
            "list_f1": 2 * tp / (n + nt),
        }
    )
save("lists", lists)
save("errors", cats)


# Directional transfer of a post-output policy, without text-based router training.
# Non-CUAD uses archived raw-key hit flags and fixed dataset-level denominators.
def ds_policy(ds, suffix, n, N, c, e):
    by = {}
    for m in [c, e]:
        (file,) = R.glob(
            "openrouter_"
            + patterns[models.index(m)]
            + "_"
            + suffix
            + "_fulltext_schema.jsonl"
        )
        by[m] = defaultdict(dict)
        for row in file.read_text(encoding="utf8").splitlines():
            if not row.strip():
                continue
            v = json.loads(row)
            d = v["doc"]
            l = v["key"]
            hit = (
                v["correct"]
                if ds != "cuad"
                else bool(norm(v["pred"]))
                and norm(v["pred"])
                in list(map(norm, g.get((int(d.split("-")[-1]), l), [])))
            )
            by[m][d].setdefault(l, (hit, v.get("confidence") or 0))
    cp, ep = [cached[ds + "/" + m]["cost_per_doc"] for m in [c, e]]
    allids = set(by[c]) | set(by[e])
    assert len(allids) <= n
    ret = {}
    for t in [c, e, *grid]:
        esc = n - len(allids) if isinstance(t, int) else 0
        att = tp = 0
        for d in allids:
            low, high = by[c][d], by[e][d]
            y = high if t == e else low
            if isinstance(t, int) and (not low or min(v[1] for v in low.values()) < t):
                esc += 1
                y = {
                    **low,
                    **{l: v for l, v in high.items() if l not in low or low[l][1] < t},
                }
            att += len(y)
            tp += sum(z[0] for z in y.values())
        ret[t] = (2 * tp / (att + N), ep if t == e else cp + ep * esc / n, esc / n)
    return ret


trans = []
for c in ["qwen", "flash", "haiku", "mini"]:
    e = "sonnet"
    dd = {
        d: ds_policy(d, s, n, N, c, e)
        for d, s, n, N in [
            ("cuad", "test102", 102, 605),
            ("kleister", "kleister-dev0", 440, 3423),
            ("extractbench", "extractbench-short", 252, 7440),
        ]
    }
    for source, A in dd.items():
        for target, D in dd.items():
            if target == source:
                continue
            for margin in [0, 0.01, 0.02]:
                # Only thresholds eligible here, solo rows are benchmarks.
                ok = [k for k in grid if A[k][0] >= max(A[c][0], A[e][0]) - margin]
                if not ok:
                    trans.append(
                        {
                            "cheap": c,
                            "source": source,
                            "target": target,
                            "tolerance": margin,
                            "threshold": "infeasible",
                            "f1": "",
                            "cost": "",
                            "escalation": "",
                            "cheap_f1": D[c][0],
                            "exp_f1": D[e][0],
                            "meets": "",
                            "less_than_sonnet": "",
                        }
                    )
                    continue
                k = min(ok, key=lambda k: (A[k][1], -A[k][0], k))
                f, price, esc = D[k]
                trans.append(
                    {
                        "cheap": c,
                        "source": source,
                        "target": target,
                        "tolerance": margin,
                        "threshold": k,
                        "f1": f,
                        "cost": price,
                        "escalation": esc,
                        "cheap_f1": D[c][0],
                        "exp_f1": D[e][0],
                        "meets": int(f >= max(D[c][0], D[e][0]) - margin),
                        "less_than_sonnet": int(price < D[e][1]),
                    }
                )
save("transfer", trans)
for tol in [0, 0.01, 0.02]:
    t = [v for v in trans if v["tolerance"] == tol and v["f1"] != ""]
    print(
        tol,
        len(t),
        sum(v["meets"] for v in t),
        sum(v["meets"] * v["less_than_sonnet"] for v in t),
    )
