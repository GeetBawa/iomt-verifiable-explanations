# Experimental results: Verifiable Explanations for Healthcare-IoT Attack Detection

Datasets: WUSTL-EHMS-2020 (16,318 flows, 3 classes, network + biometrics) and ECU-IoHT (111,207 packets, 5 classes, network only).
Models: Random Forest (RF), Histogram Gradient Boosting (HGB), MLP. All numbers are pooled out-of-fold results from 5-fold CV unless stated. Seed 42.

## 1. Leakage audit (dataset findings)

| Finding | WUSTL-EHMS-2020 | ECU-IoHT |
|---|---|---|
| Label recoverable from an identifier | `SrcMac` separates attack/normal perfectly (labels were derived from the attacker's MAC) | Attacker IP/MAC fields dominate attack traffic |
| Exact duplicates (identifier-free features) | 0 | 105,404 of 111,207 rows are redundant: only **5,803 unique** patterns |
| Unique patterns per class after dedup | n/a | Normal 4,397 · Nmap 1,295 · DoS 87 · Smurf **21** · ARP Spoofing **3** |
| Ordering | rows come in 169 contiguous same-label blocks | time-ordered capture |
| Test→train nearest-neighbour distance (median) | random 0.28 → blocked 0.68 (2.4x farther) | 95.5% of test rows have an exact twin in train (random split); still 84.2% under blocked split without dedup |

## 2. Leakage ablation (macro-F1, accuracy in brackets, best of 3 models shown in text; all in `table1_leakage_ablation_all.csv`)

**WUSTL-EHMS-2020**

| Protocol | RF | HGB | MLP |
|---|---|---|---|
| P1 naive random split, all fields | 0.999 (0.9998) | 0.999 (0.9999) | 0.996 (0.9990) |
| P2 random split, identifiers removed | 0.743 (0.939) | 0.812 (0.898) | 0.727 (0.939) |
| P4 blocked split (controlled; no duplicates exist) | 0.723 (0.937) | 0.729 (0.880) | 0.728 (0.937) |

Controlled per-class recall (Normal / Spoofing / Data Alteration): RF 0.998 / 0.117 / 0.996, HGB 0.918 / 0.303 / 0.999, MLP 0.996 / 0.130 / 0.999.
Attack-vs-normal F1: RF 0.673, HGB 0.564 (FPR 8.2%), MLP 0.676.
**Data Alteration is detected almost perfectly; Spoofing is mostly missed.** Spoofing is passive sniffing, so it barely changes the traffic.

Feature groups under the controlled protocol (macro-F1): all features 0.72-0.73 · network only 0.70-0.73 · **biometrics only 0.38-0.39**. Biometrics add little.

**ECU-IoHT**

| Protocol | RF | HGB | MLP |
|---|---|---|---|
| P1 naive random, all fields | 1.000 | 1.000 | 1.000 |
| P2 random, identifier-free | 1.000 | 1.000 | 1.000 |
| P3 random, identifier-free, deduplicated | 0.990 | 0.995 | 0.710 |
| P4 blocked, identifier-free, no dedup | 1.000 | 1.000 | 1.000 |
| **P5 controlled: blocked + dedup** | **0.795** | **0.795** | **0.663** |

P5 accuracy is 0.9993 (RF/HGB) and attack-vs-normal F1 is 0.999. The macro-F1 fall comes from the two classes with almost no distinct patterns: ARP Spoofing (3 unique rows, recall 0.0 in blocked CV) and Smurf (21 unique rows; MLP recall 0.19). Removing `Protocol` lowers macro-F1 to 0.64-0.73.
**Blocking alone does not remove ECU leakage (P4 = 1.000); deduplication is what exposes it.**

## 3. Explanations (own sampling-Shapley estimator; SHAP library not installable offline)

- Efficiency property holds to machine precision (max error 7.8e-16).
- Convergence: relative error vs exact Shapley (8-feature tree model) 0.55 @16 permutations, 0.31 @64, 0.15 @256, 0.11 @512; mean Spearman rank agreement with exact 0.75 / 0.89 / 0.97 / 0.98. Linear closed-form check: 0.41 / 0.23 / 0.12 / 0.05 at 16 / 64 / 256 / 1024.
- Explanations use 256 permutations, 100 background rows, explaining the predicted-class probability.
- **Explanations expose shortcuts (Fig. 3):** under the naive protocol the top WUSTL feature is `SrcMac` (mean |φ| 0.61, about 5x the next feature); under the controlled protocol the model relies on `Flgs` and `SrcLoad`, with biometrics ranked lower. ECU controlled models rely on TCP flags (`tcp_RST`, `tcp_FIN`), not addresses.
- **Faithfulness (deletion test):** replacing the single top-|φ| feature with its training median drops the predicted-class probability by 0.70 (WUSTL) and 0.78 (ECU), versus 0.04 and 0.06 for a random feature. With 5 features removed: 0.78 vs 0.18 (WUSTL), 0.94 vs 0.26 (ECU).
- Models used for explanations: WUSTL HGB (best macro-F1; note its FPR is 8.2%), ECU RF. Explained alerts: 100 (WUSTL), 62 (ECU), sampled from fold-0 test predictions.

## 4. Blockchain audit trail (simulated permissioned ledger; Python, SHA-256, Merkle batches, n=4 validators, quorum 3, HMAC tags in place of signatures)

Detection rates over 100-300 trials per row (WUSTL; ECU identical except T3 = 100% for scheme A):

| Tamper | A: alert only | B: + explanation | C: + model hash (proposed) |
|---|---|---|---|
| T1 flip/suppress alert | 100% | 100% | 100% |
| T2 alter explanation | **0%** | 100% | 100% |
| T3 model swap, outputs regenerated | 98.3% | 100% | 100% |
| T4 silent model-file replacement | 0% | 0% | **100%** |
| T5a-c ledger edit / block rehash / suffix rewrite without keys | 100% | 100% | 100% |
| T5d suffix rewrite with f=1 compromised key | 100% | 100% | 100% |
| T5e rewrite with quorum (3 of 4) keys compromised | 0% | 0% | 0% |
| T6 delete stored alert | 100% | 100% | 100% |
| T7 forged never-anchored alert | 100% | 100% | 100% |
| False alarms on untampered records / chain | 0 | 0 | 0 |

These rates follow from hash collision resistance and the BFT quorum rule, so they validate the implementation and the coverage of each scheme, not a surprising empirical finding. T5e is an explicit threat-model boundary.

Overhead (WUSTL records; 37-value explanation vector; compute measured on 1 CPU core):
- Leaf hashing: 3.7 us (A), 10.8 us (B), 11.0 us (C). Off-chain record 428 bytes.
- Block commit computation: 0.03 ms (10 alerts) to 0.91 ms (500 alerts), assuming validators run in parallel (0.06-1.72 ms sequential).
- Network delay is **assumed, not measured** (3 phases x one-way delay L): with L = 1 / 10 / 50 ms, 10-alert blocks commit in 3.0 / 30 / 150 ms (about 3,300 / 330 / 67 alerts/s); 500-alert blocks give 128,000 / 16,200 / 3,300 alerts/s.
- On-chain storage: 568 bytes per alert at 1 alert/block, 66 at 10, 14 at 500. Merkle proof 128 bytes at 10 alerts/block, 288 at 500.
- Record verification: 11-18 us. Full chain verification: 0.069 s for 5,000 blocks (50,000 alerts), 3.3 MB on chain.
- Per-alert cost: model inference 1.1 ms (HGB) / 4.7 ms (RF); Shapley explanation 90 ms (WUSTL, 256 permutations) / 15 ms (ECU); hash + commit about 0.01 ms. **The explanation, not the ledger, dominates the cost.**

## 5. Limitations to state in the paper

1. The ledger is a single-process simulation. There is no real network, consensus messaging, or Hyperledger/Ethereum deployment; HMAC replaces digital signatures.
2. Only 100 (WUSTL) and 62 (ECU) alerts were explained and anchored.
3. Each dataset comes from one testbed. Spoofing in WUSTL is largely undetectable; ARP Spoofing and Smurf in ECU have too few distinct patterns for meaningful evaluation.
4. Explanations come from a sampling estimator (not the SHAP library) and use interventional (marginal) values; correlated features can yield off-manifold coalitions.
5. Datasets have different features, so the pipeline was run independently on each; no cross-dataset transfer is claimed.
6. Controlled CV uses 50 contiguous chunks with a purge gap; it removes temporal and duplicate leakage but cannot remove testbed-specific artefacts.

## Files
Figures are in `../figures/`, tables in `../results/tables/`, code in `../src/`.
