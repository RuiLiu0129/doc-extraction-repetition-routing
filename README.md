# Repetition-stratified document extraction

Anonymous review snapshot: code and prompts, no git history. Stored model outputs, strata/repetition annotations, the Form 990 documents, and offline analysis files are provided in the separate anonymous data archive submitted with this paper.

AI assistants were used to write and review analysis code; the authors verified all results.

## Setup

- Python 3 with `pip install -r requirements.txt`.
- System tools, needed only to rebuild the ExtractBench text with OCR (`src/ocr_extractbench_short.py`): `tesseract` (tesseract-ocr) and `pdftoppm` (poppler-utils).
- Scripts that call models read `OPENROUTER_API_KEY` from the environment or from a `.env` file at the repository root (`src/check_keys.py` checks it). Some docstrings mention a local key-runner wrapper (`run_with_key.py`); it is not included. Offline analyses need no key.

Run every script from the repository root, e.g. `python src/analyze_w3_2026-12-16.py`.

## Data layout

Copy the contents of the data archive's `data-clean/` folder (`results/` and `data/`) into the repository root, next to `src/`. Then add the public datasets, which are not redistributed here (Kleister Charity has no licence file permitting it):

| Dataset | Source | Expected location |
|---|---|---|
| CUAD v1 | The Atticus Project `data.zip` (GitHub) | `data/test.json` (102 test contracts); `data/train_separate_questions.json` (only for few-shot examples) |
| Kleister Charity | `applicaai/kleister-charity` (GitHub) | clone into `data/kleister-charity/` (dev-0 split) |
| ExtractBench | `llamaindex/ExtractBench` (Hugging Face), split `short` | PDFs in `data/extractbench/docs/short/` |

ExtractBench ships no text. To rebuild the text used by every run:

1. Download the short-split PDFs, e.g. `huggingface_hub.snapshot_download(repo_id="llamaindex/ExtractBench", repo_type="dataset", allow_patterns="docs/short/*.pdf", local_dir="data/extractbench")`.
2. `python src/step1_multipage_smoke.py --dry-run --dataset extractbench --n 252` caches the pypdf text as `<name>.txt` next to each PDF.
3. `python src/ocr_extractbench_short.py --thin` replaces the text of 111 of the 252 documents with tesseract OCR: 69 scanned PDFs with no text layer and 42 with fewer than 300 characters per page. OCR output can differ slightly across tesseract versions.

## Script names

Script names with internal working labels (`review*`, `mustfix`, `before_submit_checks`) are dated analysis scripts from the project history, kept so every reported number can be traced to the script that produced it. For example, the set-valued Sonnet–Qwen confidence interval in Section 4 comes from `src/mustfix_setvalued_semantic_2026-12-16.py`, which writes `results/mustfix_setvalued_semantic_2026-12-16.json`.
