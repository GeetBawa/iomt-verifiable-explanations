"""Leakage ablation: same models, different evaluation protocols.
P1 naive random split, all fields (identifiers, index/time, post-hoc annotations)
P2 identifier-free features, random split
P3 identifier-free + duplicates removed, random split            (ECU only: WUSTL has no duplicates, P3 == P2)
P4 identifier-free, blocked chronological CV with purge gap       (no dedup)
P5 identifier-free + duplicates removed + blocked CV (CONTROLLED) (WUSTL: P5 == P4)
"""
import os, sys, json, time
import numpy as np
from common import *

OUT = f"{RES}/ablation.jsonl"
done = set()   # filled in main(); set RESUME=1 to continue an interrupted run instead of starting afresh


def build(D, feats, dedup, split):
    idx = np.arange(len(D.y))
    if dedup:
        idx = idx[dedup_mask(D, D.groups["free"])]
    X = D.X.iloc[idx][D.groups[feats]].values; y = D.y[idx]
    folds = random_folds(y) if split == "random" else blocked_folds(len(y))
    return X, y, folds, idx


def run(D, proto, feats, dedup, split, models):
    X, y, folds, idx = build(D, feats, dedup, split)
    for mname in models:
        if (D.name, proto, mname) in done:
            continue
        oof = np.full(len(y), -1); fold_m = []; fit_t = 0
        for tr, te in folds:
            t = time.time(); m = make_model(mname).fit(X[tr], y[tr]); fit_t += time.time() - t
            oof[te] = m.predict(X[te]); fold_m.append(metrics(y[te], oof[te]))
        seen = oof >= 0
        pooled = metrics(y[seen], oof[seen]); rec, cm = per_class_recall(y[seen], oof[seen], len(D.classes))
        rec_row = dict(dataset=D.name, protocol=proto, model=mname, features=feats, n=int(len(y)), n_features=int(X.shape[1]),
                       dedup=dedup, split=split, fit_s=round(fit_t, 1),
                       pooled=pooled, per_fold={k: [float(f[k]) for f in fold_m] for k in fold_m[0]},
                       per_class_recall=[float(v) for v in rec], support=[int(v) for v in cm.sum(1)], cm=cm.tolist())
        with open(OUT, "a") as fh:
            fh.write(json.dumps(rec_row) + "\n")
        if proto in ("P5", "P4") :
            np.savez_compressed(f"{RES}/oof_{D.name}_{proto}_{mname}.npz", y=y, oof=oof, idx=idx)
        print(f"{D.name} {proto} {feats} {mname}: acc={pooled['acc']:.4f} macroF1={pooled['macro_f1']:.4f} "
              f"attF1={pooled['att_f1']:.4f} ({fit_t:.0f}s)", flush=True)


MODELS = ["RF", "HGB", "MLP"]
if __name__ == "__main__":
    if os.environ.get("RESUME") == "1" and os.path.exists(OUT):
        for l in open(OUT):
            r = json.loads(l); done.add((r["dataset"], r["protocol"], r["model"]))
    elif os.path.exists(OUT):
        os.remove(OUT)
    W, E = load_wustl(), load_ecu()
    # WUSTL
    run(W, "P1", "naive", False, "random", MODELS)
    run(W, "P2", "free", False, "random", MODELS)
    run(W, "P4", "free", False, "blocked", MODELS)
    # feature-group ablation on WUSTL (controlled protocol)
    run(W, "P4-netonly", "net_only", False, "blocked", ["RF", "HGB"])
    run(W, "P4-bioonly", "bio_only", False, "blocked", ["RF", "HGB"])
    # ECU: small controlled protocols first
    run(E, "P5", "free", True, "blocked", MODELS)
    run(E, "P5-noproto", "free_noproto", True, "blocked", ["RF", "HGB"])
    run(E, "P3", "free", True, "random", MODELS)
    run(E, "P1", "naive", False, "random", MODELS)
    run(E, "P2", "free", False, "random", MODELS)
    run(E, "P4", "free", False, "blocked", MODELS)
    print("ALL DONE", flush=True)
