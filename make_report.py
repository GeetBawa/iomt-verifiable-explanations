import json, pickle, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from common import RES, FIG_DIR

FIG = FIG_DIR; TAB = f"{RES}/tables"
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight"})
PAL = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]

abl = [json.loads(l) for l in open(f"{RES}/ablation.jsonl")]
val = json.load(open(f"{RES}/shapley_validation.json"))
ex = pickle.load(open(f"{RES}/explanations.pkl", "rb"))
tam = pd.read_csv(f"{RES}/tamper_coverage.csv")
ov = json.load(open(f"{RES}/ledger_overhead.json"))
nn = pd.read_csv(f"{RES}/nn_leakage.csv")
DS = ["WUSTL-EHMS-2020", "ECU-IoHT"]
PNAME = {"P1": "P1 naive random\n(all fields)", "P2": "P2 random,\nno identifiers", "P3": "P3 random, no ids,\ndeduplicated",
         "P4": "P4 blocked,\nno identifiers", "P5": "P5 CONTROLLED\n(blocked + dedup)"}

# ------------------------------------------------------------------ Table 1: ablation
rows = []
for r in abl:
    pf = r["per_fold"]; p = r["pooled"]
    rows.append(dict(Dataset=r["dataset"], Protocol=r["protocol"], Model=r["model"], Features=r["features"], N=r["n"],
                     Accuracy=round(p["acc"], 4), Macro_F1=round(p["macro_f1"], 4), Macro_F1_fold_std=round(float(np.std(pf["macro_f1"])), 4),
                     Attack_Precision=round(p["att_prec"], 4), Attack_Recall=round(p["att_rec"], 4), Attack_F1=round(p["att_f1"], 4),
                     FPR=round(p["fpr"], 4), Recall_per_class=str([round(v, 3) for v in r["per_class_recall"]]),
                     Support=str(r["support"])))
T1 = pd.DataFrame(rows); T1.to_csv(f"{TAB}/table1_leakage_ablation_all.csv", index=False)

# ------------------------------------------------------------------ Fig 1: ablation bars
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [3, 5]})
for ax, ds, protos in zip(axs, DS, (["P1", "P2", "P4"], ["P1", "P2", "P3", "P4", "P5"])):
    w = 0.26
    for j, m in enumerate(["RF", "HGB", "MLP"]):
        v, e = [], []
        for pr in protos:
            r = next(x for x in abl if x["dataset"] == ds and x["protocol"] == pr and x["model"] == m)
            v.append(r["pooled"]["macro_f1"]); e.append(np.std(r["per_fold"]["macro_f1"]))
        ax.bar(np.arange(len(protos)) + (j - 1) * w, v, w, yerr=e, capsize=2, label=m, color=PAL[j])
    ax.set_xticks(range(len(protos))); ax.set_xticklabels([PNAME[p] for p in protos], fontsize=7)
    ax.set_ylim(0, 1.08); ax.set_ylabel("Macro-F1"); ax.set_title(ds, fontsize=10, fontweight="bold")
    ax.axhline(1, color="grey", lw=.5, ls=":")
fig.legend([plt.Rectangle((0,0),1,1,color=PAL[i]) for i in range(3)], ["Random Forest","Gradient Boosting","MLP"], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5,-.06))
fig.suptitle("Effect of the evaluation protocol on reported detection performance", y=1.02, fontsize=11)
fig.savefig(f"{FIG}/fig1_leakage_ablation.png"); plt.close(fig)

# ------------------------------------------------------------------ Fig 2: NN-distance leakage
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
for ax, ds in zip(axs, DS):
    d = nn[nn.dataset == ds]; lab = [p.replace(" (controlled)", "\n(controlled)").replace("+", "+\n") for p in d.protocol]
    ax2 = ax.twinx(); ax2.spines["right"].set_visible(True)
    ax.bar(np.arange(len(d)) - .18, d.median_nn, .36, color=PAL[0], label="median NN distance")
    ax2.bar(np.arange(len(d)) + .18, d.frac_exact_twin * 100, .36, color=PAL[3], label="% exact twins in train")
    ax.set_xticks(range(len(d))); ax.set_xticklabels(lab, fontsize=7); ax.set_ylabel("Median test→train NN distance")
    ax2.set_ylabel("% test rows with exact twin"); ax2.set_ylim(0, 105); ax.set_title(ds, fontsize=10, fontweight="bold")
h1, l1 = axs[0].get_legend_handles_labels()
fig.legend([plt.Rectangle((0, 0), 1, 1, color=PAL[0]), plt.Rectangle((0, 0), 1, 1, color=PAL[3])],
           ["median NN distance (standardised features)", "% test rows with exact twin in training set"], loc="lower center",
           ncol=2, frameon=False, bbox_to_anchor=(.5, -.08))
fig.tight_layout(); fig.savefig(f"{FIG}/fig2_nn_leakage.png"); plt.close(fig)

# ------------------------------------------------------------------ Fig 3: global importance naive vs controlled
fig, axs = plt.subplots(2, 2, figsize=(10, 6.2))
for i, ds in enumerate(DS):
    for j, st_ in enumerate(["naive", "controlled"]):
        r = ex[(ds, st_)]; g = pd.Series(r["global_imp"]).sort_values(ascending=False).head(8)[::-1]
        ax = axs[i, j]; ax.barh(g.index, g.values, color=PAL[3] if st_ == "naive" else PAL[0])
        ax.set_title(f"{ds} - {st_} protocol ({r['model']})", fontsize=9, fontweight="bold"); ax.set_xlabel("mean |Shapley value|")
fig.suptitle("Which features drive alerts? Explanations expose shortcut reliance", y=1.0, fontsize=11)
fig.tight_layout(); fig.savefig(f"{FIG}/fig3_feature_importance.png"); plt.close(fig)
imp_rows = []
for (ds, st_), r in ex.items():
    for k, (f, v) in enumerate(sorted(r["global_imp"].items(), key=lambda kv: -kv[1])[:10], 1):
        imp_rows.append(dict(Dataset=ds, Protocol=st_, Model=r["model"], Rank=k, Feature=f, Mean_abs_Shapley=round(v, 5)))
pd.DataFrame(imp_rows).to_csv(f"{TAB}/table_top_features.csv", index=False)

# ------------------------------------------------------------------ Fig 4: confusion matrices (controlled)
best = {}
for ds, pr in (("WUSTL-EHMS-2020", "P4"), ("ECU-IoHT", "P5")):
    best[ds] = max((x for x in abl if x["dataset"] == ds and x["protocol"] == pr and x["model"] in ("RF", "HGB", "MLP")),
                   key=lambda x: x["pooled"]["macro_f1"])
cls = {"WUSTL-EHMS-2020": ["Normal", "Spoofing", "Data Alter."], "ECU-IoHT": ["No Attack", "ARP Spoof.", "DoS", "Nmap Scan", "Smurf"]}
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, ds in zip(axs, DS):
    cm = np.array(best[ds]["cm"]); pct = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
    for a in range(cm.shape[0]):
        for b in range(cm.shape[1]):
            ax.text(b, a, f"{cm[a, b]}\n({pct[a, b]*100:.0f}%)", ha="center", va="center", fontsize=7,
                    color="white" if pct[a, b] > .55 else "black")
    ax.set_xticks(range(len(cls[ds]))); ax.set_xticklabels(cls[ds], rotation=30, ha="right"); ax.set_yticks(range(len(cls[ds])))
    ax.set_yticklabels(cls[ds]); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{ds}: {best[ds]['model']}, protocol {best[ds]['protocol']}", fontsize=9, fontweight="bold")
    for s in ax.spines.values():
        s.set_visible(False)
fig.tight_layout(); fig.savefig(f"{FIG}/fig4_confusion_controlled.png"); plt.close(fig)

# ------------------------------------------------------------------ Fig 5: example explanations
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, ds in zip(axs, DS):
    r = ex[(ds, "controlled")]; a = r["alerts"][0] if ds == DS[0] else r["alerts"][len(r["alerts"]) // 2]
    o = np.argsort(-np.abs(a["phi"]))[:8][::-1]; names = np.array(r["feats"])[o]; v = a["phi"][o]
    ax.barh(names, v, color=[PAL[2] if x > 0 else PAL[3] for x in v]); ax.axvline(0, color="k", lw=.6)
    cn = {"WUSTL-EHMS-2020": ["Normal", "Spoofing", "Data Alteration"], "ECU-IoHT": ["No Attack", "ARP Spoofing", "DoS", "Nmap Port Scan", "Smurf"]}[ds]
    ax.set_title(f"{ds}\nalert {a['alert_id']}: predicted {cn[a['pred']]} (p={a['score']:.2f}); true {cn[a['true']]}", fontsize=8.5)
    ax.set_xlabel("Shapley value (effect on predicted-class probability)")
fig.tight_layout(); fig.savefig(f"{FIG}/fig5_example_alert_explanations.png"); plt.close(fig)

# ------------------------------------------------------------------ Fig 6: estimator validation
fig, axs = plt.subplots(1, 2, figsize=(9, 3.3))
lin = val["linear"]; tr = val["tree_exact"]
axs[0].plot([int(k) for k in lin], [v["rel_mae"] for v in lin.values()], "o-", color=PAL[0], label="linear model (closed form)")
axs[0].plot([int(k) for k in tr], [v["rel_mae"] for v in tr.values()], "s-", color=PAL[1], label="tree model (exact enumeration)")
axs[0].set_xscale("log", base=2); axs[0].set_xlabel("sampled permutations"); axs[0].set_ylabel("relative absolute error"); axs[0].legend(frameon=False, fontsize=8)
axs[1].plot([int(k) for k in tr], [v["spearman"] for v in tr.values()], "s-", color=PAL[2])
axs[1].set_xscale("log", base=2); axs[1].set_xlabel("sampled permutations"); axs[1].set_ylabel("mean Spearman ρ vs exact"); axs[1].set_ylim(0, 1)
fig.tight_layout(); fig.savefig(f"{FIG}/fig6_shapley_estimator_validation.png"); plt.close(fig)

# ------------------------------------------------------------------ Fig 7: faithfulness
fig, axs = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
faith_rows = []
for ax, ds in zip(axs, DS):
    f = ex[(ds, "controlled")]["faith"]; ks = sorted(f)
    ax.bar(np.arange(3) - .18, [f[k]["top"] for k in ks], .36, color=PAL[0], label="remove top-k by |Shapley|")
    ax.bar(np.arange(3) + .18, [f[k]["rand"] for k in ks], .36, color=PAL[4], label="remove k random features")
    ax.set_xticks(range(3)); ax.set_xticklabels([f"k={k}" for k in ks]); ax.set_title(ds, fontsize=9, fontweight="bold")
    for k in ks:
        faith_rows.append(dict(Dataset=ds, k=k, drop_top_k=round(f[k]["top"], 4), drop_random_k=round(f[k]["rand"], 4)))
axs[0].set_ylabel("Drop in predicted-class probability"); axs[0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(f"{FIG}/fig7_faithfulness.png"); plt.close(fig)
pd.DataFrame(faith_rows).to_csv(f"{TAB}/table_faithfulness.csv", index=False)

# ------------------------------------------------------------------ Fig 8: ledger overhead
S = pd.DataFrame(ov[DS[0]]["seal"]); S.to_csv(f"{TAB}/table_ledger_overhead_WUSTL.csv", index=False)
pd.DataFrame(ov[DS[1]]["seal"]).to_csv(f"{TAB}/table_ledger_overhead_ECU.csv", index=False)
fig, axs = plt.subplots(1, 3, figsize=(12, 3.3))
for k, Ld in enumerate((1, 10, 50)):
    axs[0].plot(S.batch, S[f"latency_ms_L{Ld}"], "o-", color=PAL[k], label=f"one-way delay {Ld} ms (assumed)")
axs[0].plot(S.batch, S.seal_parallel_ms, "k--", lw=1, label="computation only")
axs[0].set_xscale("log"); axs[0].set_yscale("log"); axs[0].set_xlabel("alerts per block"); axs[0].set_ylabel("block commit latency (ms)")
axs[0].legend(frameon=False, fontsize=7)
for k, Ld in enumerate((1, 10, 50)):
    axs[1].plot(S.batch, S[f"throughput_alerts_s_L{Ld}"], "o-", color=PAL[k])
axs[1].set_xscale("log"); axs[1].set_yscale("log"); axs[1].set_xlabel("alerts per block"); axs[1].set_ylabel("anchoring throughput (alerts/s)")
axs[2].plot(S.batch, S.onchain_bytes_per_alert, "o-", color=PAL[3]); axs[2].set_xscale("log"); axs[2].set_yscale("log")
axs[2].set_xlabel("alerts per block"); axs[2].set_ylabel("on-chain bytes per alert")
fig.tight_layout(); fig.savefig(f"{FIG}/fig8_ledger_overhead.png"); plt.close(fig)

# ------------------------------------------------------------------ Fig 9: tamper coverage heatmap
tw = tam[(tam.dataset == DS[0]) & ~tam.tamper.str.contains("Untampered")]
M = tw.pivot_table(index="tamper", columns="scheme", values="rate", sort=False)
fig, ax = plt.subplots(figsize=(6.6, 4.6)); ax.imshow(M.values, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
for a in range(M.shape[0]):
    for b in range(M.shape[1]):
        ax.text(b, a, f"{M.values[a, b]*100:.0f}%", ha="center", va="center", fontsize=8)
ax.set_xticks(range(3)); ax.set_xticklabels(["A: alert only", "B: alert +\nexplanation", "C: alert + expl.\n+ model hash"])
ax.set_yticks(range(M.shape[0])); ax.set_yticklabels(M.index, fontsize=7.5)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_title("Tamper-detection rate by anchoring scheme (WUSTL-EHMS-2020 alerts)", fontsize=9, fontweight="bold")
fig.tight_layout(); fig.savefig(f"{FIG}/fig9_tamper_detection.png"); plt.close(fig)
tam_t = tam.pivot_table(index=["dataset", "tamper"], columns="scheme", values="rate", sort=False).round(3).reset_index()
tam_t.to_csv(f"{TAB}/table_tamper_detection.csv", index=False)

# ------------------------------------------------------------------ Fig 10: per-alert cost breakdown
cost = []
for ds in DS:
    r = ex[(ds, "controlled")]; s10 = next(x for x in ov[ds]["seal"] if x["batch"] == 10)
    leaf = next(m for m in ov[ds]["micro"] if m["scheme"] == "C")["leaf_hash_us"] / 1e3
    cost.append(dict(Dataset=ds, Model=r["model"], inference_ms=r["infer_ms"], shapley_ms_256perm=r["expl_ms"],
                     shapley_ms_by_perm=str({k: round(v, 1) for k, v in r["lat_by_nperm"].items()}),
                     ledger_ms_per_alert_batch10=s10["seal_parallel_ms"] / 10 + leaf, model_bytes=r["model_bytes"], n_alerts_explained=r["n_alerts"]))
C = pd.DataFrame(cost); C.to_csv(f"{TAB}/table_per_alert_cost.csv", index=False)
fig, ax = plt.subplots(figsize=(6.5, 3.3)); x = np.arange(2)
for j, (col, lab) in enumerate([("inference_ms", "model inference"), ("shapley_ms_256perm", "Shapley explanation (256 perms)"),
                                ("ledger_ms_per_alert_batch10", "hash + block commit (computation)")]):
    ax.bar(x + (j - 1) * .26, C[col], .26, label=lab, color=PAL[j])
ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(C.Dataset); ax.set_ylabel("ms per alert (log scale)"); ax.legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(f"{FIG}/fig10_per_alert_cost.png"); plt.close(fig)

# ------------------------------------------------------------------ Fig 0: architecture
fig, ax = plt.subplots(figsize=(11.5, 3.2)); ax.axis("off"); ax.set_xlim(0, 10.6); ax.set_ylim(0.05, 3.05)
W_ = 1.95
boxes = [(0.05, "Healthcare IoT\ntraffic + biometrics", PAL[0]), (2.15, "Leakage-controlled\nfeatures and\nML classifier", PAL[1]),
         (4.25, "Alert +\nShapley\nexplanation", PAL[2]), (6.35, "Canonical record\nSHA-256 leaf of\nalert + expl. + model hash", PAL[4]),
         (8.45, "Merkle root per batch\nPermissioned ledger\n(2f+1 validators)", PAL[3])]
for x0, t, c in boxes:
    ax.add_patch(FancyBboxPatch((x0, 1.7), W_, 1.2, boxstyle="round,pad=0.03", fc=c, ec="none", alpha=.92))
    ax.text(x0 + W_ / 2, 2.3, t, ha="center", va="center", color="white", fontsize=7.6, fontweight="bold")
for x0 in (2.0, 4.1, 6.2, 8.3):
    ax.add_patch(FancyArrowPatch((x0 - .02, 2.3), (x0 + .17, 2.3), arrowstyle="-|>", mutation_scale=11, color="k"))
ax.add_patch(FancyBboxPatch((6.35, 0.2), W_, .95, boxstyle="round,pad=0.03", fc="#EEEEEE", ec="grey"))
ax.text(6.35 + W_ / 2, .675, "Off-chain store\n(full alert + explanation)", ha="center", va="center", fontsize=7.6)
ax.add_patch(FancyArrowPatch((6.35 + W_ / 2, 1.7), (6.35 + W_ / 2, 1.18), arrowstyle="-|>", mutation_scale=11, color="k"))
ax.add_patch(FancyBboxPatch((8.45, 0.2), W_, .95, boxstyle="round,pad=0.03", fc="#EEEEEE", ec="grey"))
ax.text(8.45 + W_ / 2, .675, "Auditor: recompute leaf,\nMerkle proof, chain,\nmodel hash", ha="center", va="center", fontsize=7.6)
ax.add_patch(FancyArrowPatch((8.45 + W_ / 2, 1.7), (8.45 + W_ / 2, 1.18), arrowstyle="<|-|>", mutation_scale=11, color="k"))
ax.add_patch(FancyArrowPatch((8.43, .675), (8.33, .675), arrowstyle="-|>", mutation_scale=11, color="k"))
ax.add_patch(FancyArrowPatch((8.43, .675), (8.33, .675), arrowstyle="<|-", mutation_scale=11, color="k"))
fig.savefig(f"{FIG}/fig0_framework.png"); plt.close(fig)

# ------------------------------------------------------------------ other tables
pd.DataFrame(nn).round(4).to_csv(f"{TAB}/table_nn_leakage.csv", index=False)
vr = [dict(Test="linear (closed form)", Permutations=int(k), Rel_abs_error=round(v["rel_mae"], 4), MAE=round(v["mae"], 5), Spearman="") for k, v in lin.items()]
vr += [dict(Test="tree (exact enumeration, 8 features)", Permutations=int(k), Rel_abs_error=round(v["rel_mae"], 4), MAE=round(v["mae"], 5),
            Spearman=round(v["spearman"], 3)) for k, v in tr.items()]
vr.append(dict(Test="efficiency: max |sum(phi) - (f(x)-E f(b))|", Permutations=256, Rel_abs_error="", MAE=val["efficiency_max_abs_err"], Spearman=""))
pd.DataFrame(vr).to_csv(f"{TAB}/table_shapley_validation.csv", index=False)
print(C.to_string()); print("report done")
