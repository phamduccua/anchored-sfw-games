#!/bin/bash
# EXPLORATORY moving-anchor pilot (outside protocol v1), resumable.  Run inside tmux:
#   tmux new-session -d -s d2_recenter "bash direction2/pilot_recenter.sh"
# Training starts at once (4 CPU processes, alongside the main campaign).  The pilot's exact
# evaluator starts only after the DH3 evaluator has exited, so that at most two exact
# evaluators run at the same time.
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
ROOT=$PWD
P=.pixi/envs/default/bin/python
X=direction2_gpu/exploratory/recenter
mkdir -p $X/runs
L=$X/pilot.log
stamp() { date '+%F %T'; }

(
  while tmux has-session -t d2_eval_dh3 2>/dev/null; do sleep 120; done
  echo "[$(stamp)] DH3 evaluator gone -> starting pilot evaluator" >> $L
  $P direction2/evaluate.py --game classical_phantom_ttt --watch $X/runs 2>&1 | grep -v traverser.cpp >> $X/evaluator.log
) &
EVAL_SUB=$!

echo "[$(stamp)] pilot training start" >> $L
$P direction2/pilot_recenter.py run --parallel 6 2>&1 | tee -a $L

# wait until every checkpoint of the pilot has its evaluation
while :; do
  n=0
  for ck in $X/runs/*/checkpoints/step_*.pt; do
    [ -e "$ck" ] || continue
    ev="$(dirname "$(dirname "$ck")")/evals/$(basename "${ck%.pt}").json"
    [ -f "$ev" ] || n=$((n+1))
  done
  [ "$n" -eq 0 ] && break
  echo "[$(stamp)] waiting for $n pilot evaluations" >> $L; sleep 120
done
pkill -P $EVAL_SUB 2>/dev/null; kill $EVAL_SUB 2>/dev/null
pkill -f "evaluate.py --game classical_phantom_ttt --watch $X/runs" 2>/dev/null
$P direction2/pilot_recenter.py report 2>&1 | tee -a $L
echo "[$(stamp)] PILOT_DONE" | tee -a $L
