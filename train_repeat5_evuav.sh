#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

RUNS="${1:-5}"
RESULT_DIR="$ROOT_DIR/results"
TMP_DIR="$RESULT_DIR/.repeat_tmp"
TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$RESULT_DIR/evuav_repeat${RUNS}_test_${TS}.log"

mkdir -p "$RESULT_DIR" "$TMP_DIR"

{
  echo "[repeat-run] dataset=EVUAV"
  echo "[repeat-run] runs=$RUNS"
  echo "[repeat-run] mode=same-seed-from-config"
  echo "[repeat-run] start=$(date '+%F %T')"
  echo
} > "$LOG_FILE"

extract_test_summary() {
  local test_out="$1"
  # Keep metric/threshold style lines from test output.
  grep -E "Fixed-tau|IoU=|Acc=|Pd=|Fa=|AUC|ROC|best|threshold|tau=|sweep" "$test_out" || true
}

for i in $(seq 1 "$RUNS"); do
  echo "[repeat-run] ($i/$RUNS) train.py ..."
  train_out="$TMP_DIR/train_run${i}.out"
  if ! python train.py > "$train_out" 2>&1; then
    {
      echo "===== RUN $i/$RUNS : TRAIN FAILED @ $(date '+%F %T') ====="
      tail -n 120 "$train_out" || true
      echo
    } >> "$LOG_FILE"
    echo "[repeat-run] train failed at run $i, see: $LOG_FILE"
    exit 1
  fi

  echo "[repeat-run] ($i/$RUNS) test.py ..."
  test_out="$TMP_DIR/test_run${i}.out"
  if ! python test.py > "$test_out" 2>&1; then
    {
      echo "===== RUN $i/$RUNS : TEST FAILED @ $(date '+%F %T') ====="
      tail -n 120 "$test_out" || true
      echo
    } >> "$LOG_FILE"
    echo "[repeat-run] test failed at run $i, see: $LOG_FILE"
    exit 1
  fi

  {
    echo "===== RUN $i/$RUNS : TEST SUMMARY @ $(date '+%F %T') ====="
    summary="$(extract_test_summary "$test_out")"
    if [[ -n "$summary" ]]; then
      echo "$summary"
    else
      # Fallback if pattern did not match current test print format.
      tail -n 120 "$test_out" || true
    fi
    echo
  } >> "$LOG_FILE"

  rm -f "$train_out" "$test_out"
done

{
  echo "[repeat-run] end=$(date '+%F %T')"
  echo "[repeat-run] test_log=$LOG_FILE"
} >> "$LOG_FILE"

echo "[repeat-run] done. test summary log: $LOG_FILE"
