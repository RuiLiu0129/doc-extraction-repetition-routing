# Field agreement and reference coverage

Run the scripts from this directory with Python 3.12 and NumPy 2.1.1. They do not call model APIs. Run Python with assertions enabled so the archive and replication checks run.

## Public annotation controls

    python audit.py
    python external.py

The scripts download [CUAD](https://github.com/The-Atticus-Project/cuad) and [MultiSpanQA](https://github.com/haonan-li/MultiSpanQA) respectively if their input is absent. Each accepts a local path as the first argument (CUAD data.zip or MultiSpanQA valid.json). SHA-256 checks pin the input contents. Use the original archives without reformatting them.

For CUAD test, expect 367 eligible fields and 1,311 references. The joined passage passes overlap in 203 fields. On MultiSpanQA validation, expect 653 questions, 1,911 distinct references and 172 overlap hits. These controls examine scoring behavior with known answers. They do not estimate model quality.

The summary vector uses zero-based positions. Entries 0–3 count fields, multi-span fields, eligible fields and references. Entries 4–8 summarize first, uniform and best overlap hits, fully coverable fields and fields with no candidate covering two references. Entries 9–12 are capped exact counts at budgets 2–5. Entries 13–15 give best coverage at overlap thresholds .3, .7 and 1. Entries 16–17 count repeated and absent raw strings. Entries 18–24 describe passage joins in the printed order. Bootstrap rows 18, 19 and 21 divide by fields. Other numbered rows divide by references.

## Archived prediction replay

    python replay.py /path/to/input-root

The input root must contain the CUAD data.zip and the December 16 results/ directory. The prediction archive is separate from this public repository. The script reads the full-text schema JSONL runs, legA_fulllabel, dec16_cuad41 and listspans runs, plus the review_official, dec16_expensive_standardised, offline_analyses_schema and w346_offline JSON summaries. Missing or mismatched archives should fail validation. Running again overwrites the ten CSVs in the local tables/ directory.

- multi367, gaps and errors cover literal strings, normalized agreement, overlap and disjoint error categories. The standardized gaps use 366 multi-span fields and 507 singles with 34 shared labels. The replay checks the original normalized and overlap intervals.
- lists compares direct extraction against the first nonempty list item. It also scores full-list recall. This is an exploratory analysis of existing responses.
- baselines, policies, folds, repeats and routing_labels give solo scores, threshold comparisons, selected actions, repeated five-fold estimates and label flips. The fixed model pair was previously selected on these documents.
- transfer evaluates post-output thresholds across ordered dataset pairs. For Kleister and ExtractBench the script aggregates archived hit flags with raw keys. It does not independently rescore their gold annotations. These results do not assess pre-inference classifiers.

## Manuscript

The revised draft lives in paper/. Place acl.sty and acl_natbib.bst from the [ACL style files](https://github.com/acl-org/acl-style-files/tree/d5adc823ff0f80f98c80405ca0ab66c68e684409) there, then run the following inside paper/.

    pdflatex main.tex
    bibtex main
    pdflatex main.tex
    pdflatex main.tex
    pdflatex main.tex

The manuscript distinguishes the public controls from the API normalization rules. Human judgments of legal acceptability remain future work. This directory contains no human annotations or model response archives.
