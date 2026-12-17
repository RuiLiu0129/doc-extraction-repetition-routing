"""Adapt MultiSpanQA BIO labels to the same reference audit used on CUAD."""

import hashlib
import json
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

from audit import audit

p = Path(sys.argv[1] if len(sys.argv) > 1 else "valid.json")
if not p.exists():
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/haonan-li/MultiSpanQA/master/data/MultiSpanQA_data/valid.json",
        p,
    )
assert (
    hashlib.sha256(p.read_bytes()).hexdigest()
    == "9cbb0cfcc88ecbc2cbd6db699676de91b0d6fff11f60d3b9c5472a4f68e1f55a"
)
groups = defaultdict(list)
for k, item in enumerate(json.loads(p.read_bytes())["data"]):
    t, y = item["context"], item["label"]
    assert (
        len(t) == len(y)
        and y.count("B") == item["num_span"]
        and y[0] != "I"
        and "OI" not in "".join(y)
    )
    a = []
    for j, tag in enumerate(y):
        if tag != "B":
            continue
        end = j + 1
        while end < len(t) and y[end] == "I":
            end += 1
        a.append(
            {"text": " ".join(t[j:end]), "answer_start": sum(len(v) + 1 for v in t[:j])}
        )
    groups[" ".join(t)].append({"id": "q" + str(k), "answers": a})
audit(
    "MultiSpanQA validation",
    [{"paragraphs": [{"context": c, "qas": q}]} for c, q in groups.items()],
)
