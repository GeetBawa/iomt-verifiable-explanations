"""Quantify leakage geometrically: distance from each test record to its nearest training record, per split protocol."""
import json
import numpy as np, pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from common import *
from run_ablation import build

rng = np.random.RandomState(SEED)
rows = []
for D, protos in ((load_wustl(), [("P2 random", False, "random"), ("P4 blocked", False, "blocked")]),
                  (load_ecu(), [("P2 random", False, "random"), ("P3 random+dedup", True, "random"),
                                ("P4 blocked", False, "blocked"), ("P5 blocked+dedup (controlled)", True, "blocked")])):
    for name, dd, split in protos:
        X, y, folds, idx = build(D, "free", dd, split)
        Z = StandardScaler().fit_transform(signed_log1p(X))
        tr, te = folds[0]
        tr_s = rng.choice(tr, min(30000, len(tr)), replace=False); te_s = rng.choice(te, min(2000, len(te)), replace=False)
        nn = NearestNeighbors(n_neighbors=1, algorithm="kd_tree").fit(Z[tr_s])
        d = nn.kneighbors(Z[te_s])[0][:, 0]
        rows.append(dict(dataset=D.name, protocol=name, n_train=len(tr), n_test=len(te), median_nn=float(np.median(d)),
                         p90_nn=float(np.quantile(d, .9)), frac_exact_twin=float((d < 1e-9).mean())))
        print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"{RES}/nn_leakage.csv", index=False)
