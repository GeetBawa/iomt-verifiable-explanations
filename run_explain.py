"""Explanation experiments.
1) validate the Shapley estimator (closed-form linear case; exact enumeration on a tree model)
2) train naive-protocol and controlled-protocol models, explain their alerts
3) faithfulness (deletion) test and explanation latency
Outputs results/explanations.pkl, results/expl_*.csv
"""
import json, pickle, hashlib, time, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from common import *
from shapley import sampling_shapley, exact_shapley
from run_ablation import build

rng0 = np.random.RandomState(SEED)
N_PERM = 256
MAX_PER_CLASS = 50


def best_model(dsname, proto):
    best = None
    for l in open(f"{RES}/ablation.jsonl"):
        r = json.loads(l)
        if r["dataset"] == dsname and r["protocol"] == proto and r["model"] in ("RF", "HGB", "MLP"):
            if best is None or r["pooled"]["macro_f1"] > best[1]:
                best = (r["model"], r["pooled"]["macro_f1"])
    return best[0]


def validate_estimator(W):
    out = {}
    # (a) linear model: closed form phi_i = w_i * (x_i - mean_b x_i) on the decision function
    cols = W.groups["free"][:12]
    X = W.X[cols].values; y = (W.y != 0).astype(int)
    sc = StandardScaler().fit(X); Xs = sc.transform(X)
    lr = LogisticRegression(max_iter=500).fit(Xs, y)
    f = lambda A: lr.decision_function(A)
    B = Xs[rng0.choice(len(Xs), 50, replace=False)]; inst = Xs[rng0.choice(len(Xs), 40, replace=False)]
    true = lr.coef_[0][None, :] * (inst - B.mean(0)[None, :])
    lin = {}
    for n in (16, 64, 256, 1024):
        est = np.array([sampling_shapley(f, x, B, n, np.random.RandomState(i))[0] for i, x in enumerate(inst)])
        lin[n] = dict(mae=float(np.abs(est - true).mean()), rel_mae=float(np.abs(est - true).sum() / np.abs(true).sum()))
    out["linear"] = lin
    # (b) exact enumeration on a small tree model (8 features)
    imp = pd.Series(RandomForestClassifier(50, random_state=0).fit(W.X[W.groups["free"]].values, y).feature_importances_,
                    index=W.groups["free"]).sort_values(ascending=False)
    cols8 = list(imp.index[:8])
    X8 = W.X[cols8].values
    rf = RandomForestClassifier(60, random_state=1, class_weight="balanced_subsample", n_jobs=1).fit(X8, y)
    f2 = lambda A: rf.predict_proba(A)[:, 1]
    B2 = X8[rng0.choice(len(X8), 12, replace=False)]; inst2 = X8[rng0.choice(len(X8), 25, replace=False)]
    exact = np.array([exact_shapley(f2, x, B2)[0] for x in inst2])
    tree = {}
    for n in (8, 16, 32, 64, 128, 256, 512):
        est = np.array([sampling_shapley(f2, x, B2, n, np.random.RandomState(i))[0] for i, x in enumerate(inst2)])
        rho = np.mean([spearmanr(est[i], exact[i])[0] for i in range(len(inst2))])
        tree[n] = dict(mae=float(np.abs(est - exact).mean()), rel_mae=float(np.abs(est - exact).sum() / np.abs(exact).sum()),
                       spearman=float(rho))
    out["tree_exact"] = tree
    # (c) efficiency
    errs = []
    for x in inst2[:15]:
        phi, base, fx = sampling_shapley(f2, x, B2, 256, np.random.RandomState(1))
        errs.append(abs(phi.sum() - (fx - base)))
    out["efficiency_max_abs_err"] = float(max(errs))
    return out


def explain_setting(D, proto_label, feats, dedup, split, model_name, n_perm=N_PERM):
    X, y, folds, idx = build(D, feats, dedup, split)
    tr, te = folds[0]
    model = make_model(model_name).fit(X[tr], y[tr])
    names = D.groups[feats]
    pred = model.predict(X[te]); proba = model.predict_proba(X[te])
    classes = list(model.classes_)
    # alerts = test instances the model flags as attack; stratified sample by predicted class
    rng = np.random.RandomState(SEED)
    sel = []
    for c in sorted(set(pred) - {0}):
        pool = np.where(pred == c)[0]
        sel += list(rng.choice(pool, min(MAX_PER_CLASS, len(pool)), replace=False))
    bg = X[tr][rng.choice(len(tr), 100, replace=False)]
    med = np.median(X[tr], axis=0)
    alerts = []; t_expl = []
    for k, i in enumerate(sel):
        c = int(pred[i]); cp = classes.index(c)
        f = lambda A, cp=cp: model.predict_proba(A)[:, cp]
        t = time.perf_counter()
        phi, base, fx = sampling_shapley(f, X[te][i], bg, n_perm, np.random.RandomState(1000 + k))
        t_expl.append(time.perf_counter() - t)
        alerts.append(dict(alert_id=f"{D.name[:4]}-{proto_label}-{k:04d}", row=int(idx[te[i]]), true=int(y[te][i]), pred=c,
                           score=float(proba[i][cp]), phi=phi, base=base, fx=fx))
    # faithfulness: delete top-k |phi| features (-> background median) vs random-k
    faith = {}
    for kk in (1, 3, 5):
        d_top, d_rand = [], []
        for a in alerts:
            x = X[te][np.where(idx[te] == a["row"])[0][0]]
            cp = classes.index(a["pred"])
            order = np.argsort(-np.abs(a["phi"]))
            xt = x.copy(); xt[order[:kk]] = med[order[:kk]]
            d_top.append(a["score"] - model.predict_proba(xt[None])[0][cp])
            rr = []
            for _ in range(10):
                xr = x.copy(); ch = rng.choice(len(x), kk, replace=False); xr[ch] = med[ch]
                rr.append(a["score"] - model.predict_proba(xr[None])[0][cp])
            d_rand.append(np.mean(rr))
        faith[kk] = dict(top=float(np.mean(d_top)), rand=float(np.mean(d_rand)))
    # inference latency (single sample)
    xs = X[te][:200]; t = time.perf_counter()
    for r in xs:
        model.predict_proba(r[None])
    lat = (time.perf_counter() - t) / len(xs)
    # explanation latency vs number of sampled permutations (first 20 alerts)
    lat_np = {}
    for npm in (16, 32, 64, 128, 256):
        t = time.perf_counter()
        for k, i in enumerate(sel[:20]):
            cp = classes.index(int(pred[i])); f = lambda A, cp=cp: model.predict_proba(A)[:, cp]
            sampling_shapley(f, X[te][i], bg, npm, np.random.RandomState(7 + k))
        lat_np[npm] = (time.perf_counter() - t) / min(20, len(sel)) * 1e3
    # alternate model (different family) re-scoring + re-explaining the same inputs -> used for the model-swap tamper test
    alt_name = "MLP" if model_name != "MLP" else "RF"
    alt = make_model(alt_name).fit(X[tr], y[tr]); alt_classes = list(alt.classes_); alt_alerts = []
    for k, i in enumerate(sel[:60]):
        pa = alt.predict_proba(X[te][i][None])[0]; ca = int(alt_classes[int(np.argmax(pa))]); cpa = alt_classes.index(ca)
        fa = lambda A, cpa=cpa: alt.predict_proba(A)[:, cpa]
        phia, basea, fxa = sampling_shapley(fa, X[te][i], bg, n_perm, np.random.RandomState(1000 + k))
        alt_alerts.append(dict(alert_id=alerts[k]["alert_id"], pred=ca, score=float(pa[cpa]), phi=phia, base=basea))
    alt_hash = hashlib.sha256(pickle.dumps(alt)).hexdigest()
    mbytes = pickle.dumps(model)
    glob = pd.Series(np.mean([np.abs(a["phi"]) for a in alerts], axis=0), index=names).sort_values(ascending=False)
    return dict(dataset=D.name, setting=proto_label, model=model_name, feats=names, alerts=alerts, faith=faith,
                expl_ms=float(np.mean(t_expl) * 1e3), infer_ms=float(lat * 1e3), model_bytes=len(mbytes),
                model_hash=hashlib.sha256(mbytes).hexdigest(), global_imp=glob.to_dict(),
                n_alerts=len(alerts), n_perm=n_perm, lat_by_nperm=lat_np, alt_name=alt_name,
                alt_alerts=alt_alerts, alt_hash=alt_hash, model_bytes_raw=(mbytes if proto_label == "controlled" else None))


if __name__ == "__main__":
    W, E = load_wustl(), load_ecu()
    t0 = time.time()
    val = validate_estimator(W)
    json.dump(val, open(f"{RES}/shapley_validation.json", "w"), indent=1)
    print("validation done", round(time.time() - t0), "s", flush=True)
    results = {}
    for D, ded in ((W, False), (E, True)):
        for label, feats, dd, split, protoname in (("controlled", "free", ded, "blocked", "P5" if ded else "P4"),
                                                   ("naive", "naive", False, "random", "P1")):
            mn = best_model(D.name, protoname)
            r = explain_setting(D, label, feats, dd, split, mn)
            results[(D.name, label)] = r
            print(D.name, label, mn, "alerts", r["n_alerts"], "expl_ms", round(r["expl_ms"], 1),
                  "top5:", list(r["global_imp"])[:5], flush=True)
    pickle.dump(results, open(f"{RES}/explanations.pkl", "wb"))
    print("EXPLAIN DONE", round(time.time() - t0), "s", flush=True)
