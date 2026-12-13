#!/bin/bash
# Schema-prompt EXPENSIVE-3 full-text driver (Paper 3, Dec 12, 2026).
# Runs 9 legs sequentially, cheapest first: GPT-5, Sonnet-4.5, Gemini-3.1-pro x 3 datasets
# (CUAD test102, Kleister dev-0, ExtractBench short), full text, --schema prompt.
# Outputs go to *_fulltext_schema.jsonl only; the no-schema _fulltext files are
# never touched. Per-leg spend caps are enforced mid-leg by a watchdog; the
# run stops on a guardrail trip, a leg failure, >tolerance missing docs
# (tolerance: max(2, 5% of the split) unparseable docs, after one resume
# attempt — matches how the Nov runs treated such docs), or the $26 total cap. Safe to re-run: resume_fulltext.py only runs missing docs.
set -u
cd ~/workspace/goals/goal/paper3-doc-extraction || exit 1

RUNNER="$HOME/workspace/custom-connectors/custom.openrouter/bin/run_with_key.py"
LEDGER="logs/stage2_schema_expensive3_spend_ledger.md"
TOTAL_CAP="158"

# Ledger is append-only across relaunches; TOTAL is seeded from the actuals
# already recorded, so a relaunch never double-counts a finished leg.
if [ ! -f "$LEDGER" ]; then
  {
    echo "# Schema expensive-3 spend ledger"
    echo "started: $(date -u +%FT%TZ)"
    echo "balance before run: \$160.13 (checked via OpenRouter credits API Dec 12)"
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

# ---- Expensive-3 legs, cheapest first (balance $160.13, est total ~$154, cap $158) ----
run_leg "sonnet-eb"       "openrouter/anthropic/claude-sonnet-4.5"      "extractbench" "test" "results/openrouter_anthropic_claude-sonnet-4.5_extractbench-short_fulltext_schema.jsonl"      "10.7" "16" "252" "logs/stage2_schema_sonnet_eb.log"       || { echo "STOPPED: $STOP_REASON"; exit 1; }
run_leg "sonnet-cuad"     "openrouter/anthropic/claude-sonnet-4.5"      "cuad"         "test" "results/openrouter_anthropic_claude-sonnet-4.5_test102_fulltext_schema.jsonl"               "5"  "8"  "102" "logs/stage2_schema_sonnet_cuad.log"     || { echo "STOPPED: $STOP_REASON"; exit 1; }
run_leg "gemini-eb"       "openrouter/google/gemini-3.1-pro-preview"    "extractbench" "test" "results/openrouter_google_gemini-3.1-pro-preview_extractbench-short_fulltext_schema.jsonl"    "26.8" "24" "252" "logs/stage2_schema_gemini_eb.log"       || { echo "STOPPED: $STOP_REASON"; exit 1; }
run_leg "sonnet-kleister" "openrouter/anthropic/claude-sonnet-4.5"      "kleister"     "test" "results/openrouter_anthropic_claude-sonnet-4.5_kleister-dev0_fulltext_schema.jsonl"           "22" "35" "440" "logs/stage2_schema_sonnet_kleister.log" || { echo "STOPPED: $STOP_REASON"; exit 1; }
run_leg "gemini-cuad"     "openrouter/google/gemini-3.1-pro-preview"    "cuad"         "test" "results/openrouter_google_gemini-3.1-pro-preview_test102_fulltext_schema.jsonl"               "6"  "10" "102" "logs/stage2_schema_gemini_cuad.log"     || { echo "STOPPED: $STOP_REASON"; exit 1; }
run_leg "gpt5-eb"         "openrouter/openai/gpt-5"                     "extractbench" "test" "results/openrouter_openai_gpt-5_extractbench-short_fulltext_schema.jsonl"                      "30.4" "45" "252" "logs/stage2_schema_gpt5_eb.log"         || { echo "STOPPED: $STOP_REASON"; exit 1; }
run_leg "gemini-kleister" "openrouter/google/gemini-3.1-pro-preview"    "kleister"     "test" "results/openrouter_google_gemini-3.1-pro-preview_kleister-dev0_fulltext_schema.jsonl"           "26" "42" "440" "logs/stage2_schema_gemini_kleister.log" || { echo "STOPPED: $STOP_REASON"; exit 1; }
run_leg "gpt5-cuad"       "openrouter/openai/gpt-5"                     "cuad"         "test" "results/openrouter_openai_gpt-5_test102_fulltext_schema.jsonl"                                  "14" "22" "102" "logs/stage2_schema_gpt5_cuad.log"       || { echo "STOPPED: $STOP_REASON"; exit 1; }
run_leg "gpt5-kleister"   "openrouter/openai/gpt-5"                     "kleister"     "test" "results/openrouter_openai_gpt-5_kleister-dev0_fulltext_schema.jsonl"                            "55" "85" "440" "logs/stage2_schema_gpt5_kleister.log"   || { echo "STOPPED: $STOP_REASON"; exit 1; }

echo ""
echo "ALL 9 LEGS COMPLETE. Total spend: \$$TOTAL (estimate was ~\$154, cap \$158)."
echo "finished: $(date -u +%FT%TZ)" >> "$LEDGER"
echo "" >> "$LEDGER"
echo "ALL 9 LEGS COMPLETE. Total spend: \$$TOTAL." >> "$LEDGER"
