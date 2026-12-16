#!/bin/bash
# Whole direction-2 campaign, resumable. Run inside tmux:
#   tmux new -d -s d2_campaign "bash direction2/pipeline.sh 2>&1 | tee -a direction2_gpu/logs/pipeline.log"
# (from the IIG-RL-Benchmark checkout that contains direction2/).
# Re-running it after any interruption continues where it stopped (completed runs are skipped,
# partial runs resume from their last checkpoint, evaluated checkpoints are not re-evaluated).
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
ROOT=$PWD
P=.pixi/envs/default/bin/python
L=direction2_gpu/logs
mkdir -p $L
stamp() { date '+%F %T'; }

start_evaluator() {  # $1 = game, $2 = tmux session name
  tmux has-session -t "$2" 2>/dev/null || \
    tmux new-session -d -s "$2" "cd '$ROOT'; find direction2_gpu/runs direction2_gpu/eval_cache -name '*.lock' -delete 2>/dev/null; $P direction2/evaluate.py --game $1 --watch direction2_gpu/runs 2>&1 | grep -v traverser.cpp >> $L/evaluator_$1.log"
}

wait_evals() {  # $1 = run-id prefix
  while :; do
    n=0
    for ck in direction2_gpu/runs/$1*/checkpoints/step_*.pt; do
      [ -e "$ck" ] || continue
      ev="$(dirname "$(dirname "$ck")")/evals/$(basename "${ck%.pt}").json"
      [ -f "$ev" ] || n=$((n+1))
    done
    [ $n -eq 0 ] && break
    echo "[$(stamp)] waiting for $n evaluations ($1)"; sleep 120
  done
}

sync() { echo "[$(stamp)] $1"; }

echo "[$(stamp)] pipeline start"
start_evaluator classical_phantom_ttt d2_eval_pttt

$P direction2/campaign.py run --phase pttt_tuning || { sync "tuning incomplete"; exit 1; }
sync "PTTT tuning runs done"
$P direction2/campaign.py run --phase pttt_report_baselines || { sync "baselines incomplete"; exit 1; }
sync "PTTT Adam/MMD report runs done"

wait_evals "pttt__ppo_sgfw__"; wait_evals "pttt__ppo_projected__"
if [ ! -f direction2_gpu/analysis/tuning_selection.json ] || ! grep -q selected_cell direction2_gpu/protocol.yaml; then
  $P direction2/select_cell.py --record; rc=$?
else
  $P direction2/select_cell.py; rc=$?
fi
sync "tuning selection"
if [ $rc -eq 3 ]; then
  echo "[$(stamp)] STOP: selected r is on the edge of the grid -> extend the grid or confirm the cell before the report runs"; exit 3
elif [ $rc -ne 0 ]; then
  echo "[$(stamp)] STOP: selection failed (rc=$rc)"; exit $rc
fi
CELL=$($P -c "import json;c=json.load(open('direction2_gpu/analysis/tuning_selection.json'))['chosen'];print(f\"{c['r']},{c['eta1']}\")")
echo "[$(stamp)] selected cell r,eta1 = $CELL"

$P direction2/campaign.py run --phase pttt_report --cell $CELL || { sync "PTTT report incomplete"; exit 1; }
sync "PTTT SGFW/projected report runs done"

start_evaluator classical_dark_hex d2_eval_dh3
$P direction2/campaign.py run --phase dh3_transfer --cell $CELL || { sync "DH3 incomplete"; exit 1; }
sync "DH3 transfer runs done"

wait_evals "pttt__"; wait_evals "dh3__"
tmux kill-session -t d2_eval_pttt 2>/dev/null; tmux kill-session -t d2_eval_dh3 2>/dev/null
sync "all runs and evaluations done"
echo "[$(stamp)] PIPELINE_DONE"
