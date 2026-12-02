# Verifiable Explanations: blockchain-anchored audit trail for explainable attack detection in healthcare IoT

Code, results and figures for the paper *"Verifiable Explanations: A Blockchain-Anchored Audit Trail for Explainable Attack Detection in Healthcare IoT under Leakage-Controlled Evaluation"*.

The repository does two things:

1. **Leakage-controlled evaluation.** It audits two public healthcare-IoT intrusion datasets (WUSTL-EHMS-2020 and ECU-IoHT) and measures how identifier fields, temporal adjacency and duplicate records inflate reported detection performance (protocols P1 to P5).
2. **Verifiable explanations.** It computes Shapley-value explanations for alerts and anchors the alert, the explanation and the model fingerprint in a simulated, Merkle-batched, hash-chained permissioned ledger. It then measures which tampering each anchoring scheme (A: alert only, B: alert and explanation, C: alert, explanation and model fingerprint) detects, and the cost of anchoring.

## Repository layout

```
src/        all code
  common.py            data loading, feature sets, split protocols, models, metrics
  shapley.py           sampling-based and exact Shapley value estimators
  ledger.py            simulated permissioned ledger (Merkle batches, hash chain, quorum approval, audit)
  run_ablation.py      leakage ablation (P1-P5 x RF/HGB/MLP, both datasets)
  run_explain.py       estimator validation, alert explanations, faithfulness test
  run_nn_leakage.py    test-to-train nearest-neighbour leakage measure
  run_ledger.py        tamper-detection coverage and ledger overhead
  make_report.py       tables and figures
  make_paper_figures.py  compact figures used in the paper
data/       place the datasets here (not included, see data/README.md)
results/    result files produced by the code (JSON, CSV) and results/tables/
figures/    figures (figures/paper/ holds the compact paper versions)
docs/       results_summary.md: all key numbers and limitations
run_all.sh  runs everything
```

## Quick start

```bash
pip install -r requirements.txt
# download the datasets into data/ (see data/README.md)
bash run_all.sh        # about 15-25 minutes on one CPU core
```

Set `IOMT_DATA_DIR` to read the datasets from another folder. `run_ablation.py` starts afresh by default; set `RESUME=1` to continue an interrupted run.

## Main results (5-fold, pooled out-of-fold predictions, seed 42)

Macro-F1 (accuracy) of the best-performing model family per protocol is in `results/tables/table1_leakage_ablation_all.csv`; the full set is in `docs/results_summary.md`. In short:

- **WUSTL-EHMS-2020:** macro-F1 falls from about 0.999 (naive random split with identifiers) to 0.72-0.73 under the controlled blocked split. Data-alteration attacks are detected almost perfectly, spoofing mostly is not, and the eight biometrics alone reach only about 0.38 macro-F1.
- **ECU-IoHT:** only 5,803 of 111,207 packets are unique. Blocked splitting alone still gives macro-F1 of about 1.000; after deduplication it falls to 0.795 (RF, HGB) and 0.663 (MLP), driven by ARP spoofing (3 unique patterns) and Smurf (21).
- **Tamper detection (simulated ledger):** anchoring alert, explanation and model fingerprint (scheme C) detected every tested tampering except a rewrite by an attacker who controls a validator quorum. Alert-only anchoring (A) missed every explanation edit; only C detected a silently replaced model file.
- **Cost:** hashing and committing an alert takes about 0.01 ms of computation; a 256-permutation Shapley explanation takes about 15 to 90 ms.

## Reproducibility notes

- All random seeds are fixed (`SEED = 42` in `src/common.py`). Metrics, tampering rates and explanations should reproduce on the same library versions. Timing results (latency, throughput) depend on the machine.
- Tested with Python 3.12, numpy 2.5.4, pandas 3.0.6, scipy 1.18.1, scikit-learn 1.9.1, matplotlib 3.11.2 and openpyxl 3.1.5.
- Network delay in the ledger overhead results is an assumed parameter (three message phases of one-way delay L), not a measurement.

## Limitations

- The ledger is a single-process simulation: no real network or consensus messaging, no Hyperledger or Ethereum deployment, and HMAC-SHA256 tags stand in for digital signatures.
- The tampering detection rates follow from hash collision resistance and the quorum rule; they validate the implementation and compare the coverage of the three schemes. A compromised validator quorum defeats the guarantee.
- Shapley values come from the sampling estimator in `src/shapley.py` (interventional value function, 256 permutations, 100 background rows), validated against exact values on a small model. The SHAP library is not used.
- Only 100 (WUSTL-EHMS-2020) and 62 (ECU-IoHT) alerts are explained and anchored. Each dataset comes from a single testbed.

## Authors

Geet Bawa (School of Computer Science, Khalsa University, Amritsar; Department of Computer Applications, CT University, Ludhiana) and Rakesh Kumar (School of Computer Science, Khalsa University, Amritsar). Contact: geetbawa_mca@yahoo.co.in

## Licence

Code: MIT (see `LICENSE`). The datasets are subject to their own licences and are not redistributed here.
