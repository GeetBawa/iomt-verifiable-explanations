#!/usr/bin/env bash
# Reproduces all experiments, tables and figures. Expected runtime: about 15-25 minutes on one CPU core.
set -euo pipefail
cd "$(dirname "$0")/src"
python run_ablation.py        # leakage ablation: protocols P1-P5 x RF/HGB/MLP on both datasets
python run_explain.py         # Shapley estimator validation, explanations, faithfulness, alternate model
python run_nn_leakage.py      # test-to-train nearest-neighbour leakage measure
python run_ledger.py          # tamper-detection coverage and ledger overhead
python make_report.py         # tables (results/tables) and figures (figures)
python make_paper_figures.py  # compact figures used in the paper (figures/paper)
echo "Done. See results/ and figures/."
