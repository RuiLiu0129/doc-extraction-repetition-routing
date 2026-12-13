#!/bin/bash
# Schema-prompt cheap-4 full-text re-run driver (Paper 3, Dec 10, 2026).
# Runs 12 legs sequentially: 4 models (qwen, mini, flash-3, haiku) x 3 datasets
# (CUAD test102, Kleister dev-0, ExtractBench short), full text, --schema prompt.
# Outputs go to *_fulltext_schema.jsonl only; the no-schema _fulltext files are
# never touched. Per-leg spend caps are enforced mid-leg by a watchdog; the
# run stops on a guardrail trip, a leg failure, >tolerance missing docs
# (tolerance: max(2, 5% of the split) unparseable docs, after one resume
# attempt — matches how the Nov runs treated such docs), or the $26 total cap. Safe to re-run: resume_fulltext.py only runs missing docs.
set -u
cd ~/workspace/goals/goal/paper3-doc-extraction || exit 1

RUNNER="$HOME/workspace/custom-connectors/custom.openrouter/bin/run_with_key.py"
LEDGER="logs/stage1_schema_spend_ledger.md"
TOTAL_CAP="26"

# Ledger is append-only across relaunches; TOTAL is seeded from the actuals
# already recorded, so a relaunch never double-counts a finished leg.
if [ ! -f "$LEDGER" ]; then
  {
    echo "# Schema cheap-4 spend ledger"
    echo "started: $(date -u +%FT%TZ)"
    echo "balance before run: \$65.89 (checked via OpenRouter credits API)"
    echo ""
    echo "| leg | est | cap | actual | docs | status |"
    echo "|---|---|---|---|---|---|"
  } > "$LEDGER"
  TOTAL="0"
else
  TOTAL=$(python3 - "$LEDGER" <<'EOF'
import re, sys
tot = 0.0
for line in open(sys.argv[1]):
    m = re.match(r'\| [^|]+ \| \$[0-9.]+ \| \$[0-9.]+ \| \$([0-9.]+) \|', line)
    if m:
        tot += float(m.group(1))
print(f"{tot:.4f}")
EOF
)
  echo "resumed driver: seeded total=\$$TOTAL from existing ledger"
fi
STOP_REASON=""

# leg: shortname | model | dataset | split | out | est | cap | expected_docs | log
run_leg() {
  local name="$1" model="$2" dataset="$3" split="$4" out="$5" est="$6" cap="$7" expected="$8" log="$9"
  echo "=== LEG $name model=$model dataset=$dataset est=\$$est cap=\$$cap ==="
  setsid python3 "$RUNNER" .venv/bin/python src/resume_fulltext.py \
    --dataset "$dataset" --split "$split" --model "$model" --schema \
    --out "$out" > "$log" 2>&1 &
  local LPID=$!
  local PGID
  PGID=$(ps -o pgid= -p "$LPID" 2>/dev/null | tr -d ' ')
  local TRIPPED=0
  while kill -0 "$LPID" 2>/dev/null; do
    sleep 20
    local LAST
    LAST=$(grep -o '\$[0-9.]* total so far' "$log" 2>/dev/null | tail -1 | tr -dc '0-9.')
    if [ -n "$LAST" ]; then
      local OVER
      OVER=$(python3 -c "print(1 if float('$LAST') > float('$cap') else 0)")
      if [ "$OVER" = "1" ]; then
        if [ -n "$PGID" ]; then kill -- "-$PGID" 2>/dev/null; else kill "$LPID" 2>/dev/null; fi
        TRIPPED=1
        break
      fi
    fi
  done
  wait "$LPID" 2>/dev/null
  local EC=$?

  # Actual spend: final "total cost=$X" line, else last "total so far".
  local ACTUAL
  ACTUAL=$(grep -o 'total cost=\$[0-9.]*' "$log" 2>/dev/null | tail -1 | tr -dc '0-9.')
  if [ -z "$ACTUAL" ]; then
    ACTUAL=$(grep -o '\$[0-9.]* total so far' "$log" 2>/dev/null | tail -1 | tr -dc '0-9.')
  fi
  if [ -z "$ACTUAL" ]; then ACTUAL="0"; fi

  # Verify output: parses as JSONL, distinct docs == expected.
  local CHECK
  CHECK=$(python3 - "$out" "$expected" <<'EOF'
import json, sys
out, expected = sys.argv[1], int(sys.argv[2])
docs, n, ok = set(), 0, True
try:
    with open(out) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            n += 1
            try:
                docs.add(json.loads(line)["doc"])
            except Exception:
                ok = False
except FileNotFoundError:
    ok = False
print(f"rows={n} docs={len(docs)}/{expected} parse_ok={ok}")
EOF
)
  local NDOCS
  NDOCS=$(echo "$CHECK" | grep -o 'docs=[0-9]*/[0-9]*' | cut -d= -f2 | cut -d/ -f1)
  # Unparseable model output (bad JSON escaping, known haiku flakiness) leaves
  # a few docs rowless with no error. One resume attempt often recovers them;
  # a small remainder (<= max(2, 5% of the split)) is accepted as unparseable
  # and documented, matching how the Nov runs treated such docs (they count
  # as missed in scoring). Only a larger gap stops the run.
  if [ "$NDOCS" != "$expected" ] && [ "$TRIPPED" != "1" ]; then
    echo "leg $name incomplete ($NDOCS/$expected) — one resume attempt for missing docs"
    local RLOG="${log%.log}_resume.log"
    python3 "$RUNNER" .venv/bin/python src/resume_fulltext.py \
      --dataset "$dataset" --split "$split" --model "$model" --schema \
      --out "$out" > "$RLOG" 2>&1
    local RCOST
    RCOST=$(grep -o 'total cost=\$[0-9.]*' "$RLOG" 2>/dev/null | tail -1 | tr -dc '0-9.')
    if [ -z "$RCOST" ]; then RCOST="0"; fi
    ACTUAL=$(awk "BEGIN{print $ACTUAL + $RCOST}")
    CHECK=$(python3 - "$out" "$expected" <<'EOF'
import json, sys
out, expected = sys.argv[1], int(sys.argv[2])
docs, n, ok = set(), 0, True
try:
    with open(out) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            n += 1
            try:
                docs.add(json.loads(line)["doc"])
            except Exception:
                ok = False
except FileNotFoundError:
    ok = False
print(f"rows={n} docs={len(docs)}/{expected} parse_ok={ok}")
EOF
)
    NDOCS=$(echo "$CHECK" | grep -o 'docs=[0-9]*/[0-9]*' | cut -d= -f2 | cut -d/ -f1)
    echo "after resume: $CHECK (resume cost \$$RCOST)"
  fi
  local STATUS="done"
  if [ "$TRIPPED" = "1" ]; then STATUS="GUARDRAIL-TRIPPED"; fi
  if [ "$EC" != "0" ] && [ "$TRIPPED" != "1" ]; then STATUS="FAILED ec=$EC"; fi
  local MISSING=0
  if [ "$NDOCS" != "$expected" ]; then
    MISSING=$((expected - NDOCS))
    local TOLERANCE=$((expected / 20))
    if [ "$TOLERANCE" -lt 2 ]; then TOLERANCE=2; fi
    if [ "$MISSING" -gt "$TOLERANCE" ]; then
      STATUS="$STATUS INCOMPLETE"
    else
      STATUS="$STATUS done, $MISSING doc(s) unparseable"
    fi
  fi
  echo "$name | est \$$est cap \$$cap | actual \$$ACTUAL | $CHECK | $STATUS"
  echo "| $name | \$$est | \$$cap | \$$ACTUAL | $CHECK | $STATUS |" >> "$LEDGER"
  TOTAL=$(awk "BEGIN{print $TOTAL + $ACTUAL}")
  echo "cumulative total so far: \$$TOTAL (cap \$$TOTAL_CAP)"

  if [ "$TRIPPED" = "1" ]; then STOP_REASON="guardrail tripped on $name (cap \$$cap)"; return 1; fi
  if [ "$EC" != "0" ]; then STOP_REASON="leg $name failed (exit $EC)"; return 1; fi
  case "$STATUS" in
    *INCOMPLETE*) STOP_REASON="leg $name incomplete ($CHECK, missing $MISSING > tolerance)"; return 1;;
  esac
  local OVER_TOTAL
  OVER_TOTAL=$(python3 -c "print(1 if float('$TOTAL') > float('$TOTAL_CAP') else 0)")
  if [ "$OVER_TOTAL" = "1" ]; then STOP_REASON="total cap \$$TOTAL_CAP exceeded (\$$TOTAL)"; return 1; fi
  return 0
}

# ---- CUAD test102 (102 docs) — cheap validation across all 4 models first ----
run_leg "qwen-cuad"    "openrouter/qwen/qwen3-235b-a22b-2507"        "cuad" "test" "results/openrouter_qwen_qwen3-235b-a22b-2507_test102_fulltext_schema.jsonl"               "0.13" "0.20" "102" "logs/stage1_schema_qwen_cuad.log"    || { echo "STOPPED: $STOP_REASON"; exit 1; }
run_leg "mini-cuad"    "openrouter/openai/gpt-5-mini"                "cuad" "test" "results/openrouter_openai_gpt-5-mini_test102_fulltext_schema.jsonl"                        "0.70" "1.05" "102" "logs/stage1_schema_mini_cuad.log"    || { echo "STOPPED: $STOP_REASON"; exit 1; }
run_leg "flash-cuad"   "openrouter/google/gemini-3-flash-preview"    "cuad" "test" "results/openrouter_google_gemini-3-flash-preview_test102_fulltext_schema.jsonl"          "0.60" "0.90" "102" "logs/stage1_schema_flash_cuad.log"   || { echo "STOPPED: $STOP_REASON"; exit 1; }
run_leg "haiku-cuad"   "openrouter/anthropic/claude-haiku-4.5"       "cuad" "test" "results/openrouter_anthropic_claude-haiku-4.5_test102_fulltext_schema.jsonl"             "1.29" "1.94" "102" "logs/stage1_schema_haiku_cuad.log"   || { echo "STOPPED: $STOP_REASON"; exit 1; }

# ---- Kleister dev-0 (440 docs) ----
run_leg "qwen-kleister"  "openrouter/qwen/qwen3-235b-a22b-2507"      "kleister" "test" "results/openrouter_qwen_qwen3-235b-a22b-2507_kleister-dev0_fulltext_schema.jsonl"     "0.66" "0.99" "440" "logs/stage1_schema_qwen_kleister.log"  || { echo "STOPPED: $STOP_REASON"; exit 1; }
run_leg "mini-kleister"  "openrouter/openai/gpt-5-mini"              "kleister" "test" "results/openrouter_openai_gpt-5-mini_kleister-dev0_fulltext_schema.jsonl"              "2.81" "4.22" "440" "logs/stage1_schema_mini_kleister.log"  || { echo "STOPPED: $STOP_REASON"; exit 1; }
run_leg "flash-kleister" "openrouter/google/gemini-3-flash-preview"  "kleister" "test" "results/openrouter_google_gemini-3-flash-preview_kleister-dev0_fulltext_schema.jsonl"        "3.24" "4.86" "440" "logs/stage1_schema_flash_kleister.log" || { echo "STOPPED: $STOP_REASON"; exit 1; }
run_leg "haiku-kleister" "openrouter/anthropic/claude-haiku-4.5"     "kleister" "test" "results/openrouter_anthropic_claude-haiku-4.5_kleister-dev0_fulltext_schema.jsonl"           "6.06" "9.09" "440" "logs/stage1_schema_haiku_kleister.log" || { echo "STOPPED: $STOP_REASON"; exit 1; }

# ---- ExtractBench short (252 docs) ----
# CAP REVISION (Dec 11): qwen-eb tripped its $0.33 cap at 155/252 docs ($0.3318).
# Cause is an estimate error, not a runaway: the schema lifts attempt recall,
# so output tokens grow — qwen-eb runs $0.00204/doc vs $0.00075/doc in stage 1
# (2.7x). True spend verified against the OpenRouter credits API (usage $99.80,
# balance $50.20 — matches the ledger). Revised caps below keep the projected
# total (~$22) inside the $26 cap; the total cap is unchanged and still binds.
run_leg "qwen-eb"    "openrouter/qwen/qwen3-235b-a22b-2507"        "extractbench" "test" "results/openrouter_qwen_qwen3-235b-a22b-2507_extractbench-short_fulltext_schema.jsonl"     "0.53" "0.65" "252" "logs/stage1_schema_qwen_eb.log"    || { echo "STOPPED: $STOP_REASON"; exit 1; }
run_leg "mini-eb"    "openrouter/openai/gpt-5-mini"                "extractbench" "test" "results/openrouter_openai_gpt-5-mini_extractbench-short_fulltext_schema.jsonl"              "2.35" "5.00" "252" "logs/stage1_schema_mini_eb.log"    || { echo "STOPPED: $STOP_REASON"; exit 1; }
run_leg "flash-eb"   "openrouter/google/gemini-3-flash-preview"    "extractbench" "test" "results/openrouter_google_gemini-3-flash-preview_extractbench-short_fulltext_schema.jsonl"        "1.09" "2.50" "252" "logs/stage1_schema_flash_eb.log"   || { echo "STOPPED: $STOP_REASON"; exit 1; }
run_leg "haiku-eb"   "openrouter/anthropic/claude-haiku-4.5"       "extractbench" "test" "results/openrouter_anthropic_claude-haiku-4.5_extractbench-short_fulltext_schema.jsonl"           "1.84" "4.00" "252" "logs/stage1_schema_haiku_eb.log"   || { echo "STOPPED: $STOP_REASON"; exit 1; }

echo ""
echo "ALL 12 LEGS COMPLETE. Total spend: \$$TOTAL (estimate was ~\$21.00, cap \$26)."
echo "finished: $(date -u +%FT%TZ)" >> "$LEDGER"
echo "" >> "$LEDGER"
echo "ALL 12 LEGS COMPLETE. Total spend: \$$TOTAL." >> "$LEDGER"
