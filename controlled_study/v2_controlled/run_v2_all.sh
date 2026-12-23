#!/bin/bash
# v2 campaign: (5a) extended grids at init gain 2, (5b) the whole study at init gain 0.01
cd "$(dirname "$0")"
# results go to $SFW_RESULTS/Controlled_v2 (default: <repo>/results/Controlled_v2)
LOG="${SFW_RESULTS:-../../results}/Controlled_v2/run_v2.log"
mkdir -p "$(dirname "$LOG")"
python3 -W ignore run_matrix_study.py all --gains 2 --betas 1,1.5,2,3,5 --workers 2 >> "$LOG" 2>&1
python3 -W ignore run_matrix_study.py all --gains 0.01 --betas 1,1.5,2,3,5 --workers 2 >> "$LOG" 2>&1
echo ALLDONE >> "$LOG"
