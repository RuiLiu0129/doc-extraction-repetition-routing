"""Reference coverage audit. Python 3.10+, NumPy. No API calls."""

import hashlib
import json
import re
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np


def norm(t):
    return re.sub(r"[\s,$£€¥]", "", t.lower())


def words(t):
    return set(re.sub("[.,;:]", "", t).lower().replace("/", " ").split(" "))


def audit(file, data):
    stats = []
    distances = []
    for doc in data:
        (para,) = doc["paragraphs"]
        groups = defaultdict(dict)
        offsets = defaultdict(dict)
        for q in para["qas"]:
            label = re.sub(r"_\d+$", "", q["id"].split("__")[-1])
            for a in q["answers"]:
                offsets[label].setdefault(norm(a["text"]), a["answer_start"])
                groups[label].setdefault(norm(a["text"]), a["text"])
        row = np.zeros(25)
        row[0] = len(groups)
        for label, g in groups.items():
            n = len(g)
            if n < 2:
                continue
            row[1] += 1
            if label in ["Parties", "Effective Date"]:
                continue
            s = list(g.values())
            w = list(map(words, s))
            positions = sorted(
                (pos, pos + len(g[key])) for key, pos in offsets[label].items()
            )
            ctx = para["context"]
            assert all(
                ctx[pos : pos + len(g[key])] == g[key]
                for key, pos in offsets[label].items()
            )
            hull = ctx[positions[0][0] : max(b for a, b in positions[:2])]
            z = words(hull)
            matches = sum(len(z & a) / len(z | a) >= 0.5 for a in w)
            distances.append((positions[1][0] - positions[0][1], int(matches > 0)))
            row[18:25] += [
                norm(hull) in g,
                matches > 0,
                matches,
                matches >= 2,
                positions[1][0] - positions[0][1] <= 200,
                (positions[1][0] - positions[0][1] <= 200) and matches > 0,
                positions[0][1] > positions[1][0],
            ]
            sim = np.array([[len(a & b) / len(a | b) for a in w] for b in w])
            hits = (sim >= 0.5).sum(axis=1)
            row[2:9] += [
                1,
                n,
                hits[0],
                hits.mean(),
                hits.max(),
                hits.max() == n,
                hits.max() == 1,
            ]
            row[9:13] += [min(k, n) for k in [2, 3, 4, 5]]
            row[13:16] += [(sim >= t).sum(axis=1).max() for t in [0.3, 0.7, 1]]
            row[16] += sum(para["context"].count(t) > 1 for t in s)
            row[17] += sum(t not in para["context"] for t in s)
        stats.append(row)
    stats = np.array(stats)
    total = stats.sum(0)
    rng = np.random.default_rng(20261216)
    boot = rng.multinomial(len(data), np.ones(len(data)) / len(data), 10000) @ stats
    print(file, len(data), "documents. Eligible documents", sum(stats[:, 2] > 0))
    print(
        "fields, multi, clean, spans, first, uniform, best, all, isolated, k2-k5, t30/70/100, repeated raw, absent raw"
    )
    print(
        "then hull exact, overlap, covered, multiple, nearby, nearby overlap, overlapping offsets"
    )
    print(total.round(4))
    for j in [18, 19, 21]:
        print(
            j,
            round(total[j] / total[2], 5),
            np.quantile(boot[:, j] / boot[:, 2], [0.025, 0.975]).round(4),
        )
    for j in [2, 4, 5, 6, 9, 10, 11, 12, 13, 14, 15]:
        print(
            j,
            round(total[j] / total[3], 5),
            np.quantile(boot[:, j] / boot[:, 3], [0.025, 0.975]).round(4),
        )
    print("gap interval, overlap hits, total, rate")
    for lo, hi in [
        (-np.inf, 0),
        (0, 50),
        (50, 200),
        (200, 500),
        (500, 2000),
        (2000, np.inf),
    ]:
        flags = [hit for gap, hit in distances if lo < gap <= hi]
        print(
            lo, hi, sum(flags), len(flags), round(np.mean(flags), 4) if flags else "-"
        )
    print(
        "best minus uniform",
        np.quantile((boot[:, 6] - boot[:, 5]) / boot[:, 3], [0.025, 0.975]).round(4),
    )


if __name__ == "__main__":
    archive = Path(sys.argv[1] if len(sys.argv) > 1 else "data.zip")
    if not archive.exists():
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/The-Atticus-Project/cuad/main/data.zip",
            archive,
        )
    assert (
        hashlib.sha256(archive.read_bytes()).hexdigest()
        == "f8161d18bea4e9c05e78fa6dda61c19c846fb8087ea969c172753bc2f45b999a"
    )
    for filename in ["test.json", "train_separate_questions.json"]:
        audit(filename, json.loads(zipfile.ZipFile(archive).read(filename))["data"])
