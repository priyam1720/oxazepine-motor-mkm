#!/bin/bash
# Runs the 8 steps one after the other, each inside its own folder. Stops at the first failure.
cd "$(dirname "$0")"
PY=$(command -v python3 || command -v python)
for s in step1_check_inputs step2_full_model step3_assumption_tests step4_R1_scan step5_water_amount \
         step6_small_model step7_functionals step8_qrrho; do
    ( cd "$s" && "$PY" "$s.py" ) || { echo "STOPPED at $s"; exit 1; }
    grep -q '"all_checks_passed": true' "$s/results/summary.json" || { echo "CHECKS FAILED in $s -- see $s/results/report.txt"; exit 1; }
done
echo "All 8 steps finished, all checks passed."
