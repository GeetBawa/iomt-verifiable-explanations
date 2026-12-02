import json, pickle, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from common import RES, FIG_DIR

OUT = os.path.join(FIG_DIR, "paper"); os.makedirs(OUT, exist_ok=True)
names = {f.name for f in font_manager.fontManager.ttflist}
SERIF = next((f for f in ("Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif") if f in names), "DejaVu Serif")
print("font:", SERIF)
plt.rcParams.update({"font.family": SERIF, "font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6, "savefig.dpi": 300, "savefig.bbox": "tight",
                     "savefig.pad_inches": .02})
PAL = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3"]
abl = [json.loads(l) for l in open(f"{RES}/ablation.jsonl")]
ex = pickle.load(open(f"{RES}/explanations.pkl", "rb"))
nn = pd.read_csv(f"{RES}/nn_leakage.csv")
DS = ["WUSTL-EHMS-2020", "ECU-IoHT"]
W, N = 6.2, 2.95   # inches: two-column width, single-column width

# ---------------- Fig 1: framework
fig, ax = plt.subplots(figsize=(W, 1.75)); ax.axis("off"); ax.set_xlim(0, 10.6); ax.set_ylim(0.05, 3.05)
bw = 1.95
boxes = [(0.05, "Healthcare IoT\ntraffic + biometrics", PAL[0]), (2.15, "Leakage-controlled\nfeatures and\nML classifier", PAL[1]),
         (4.25, "Alert +\nShapley\nexplanation", PAL[2]), (6.35, "Canonical record;\nSHA-256 leaf of alert,\nexplanation, model hash", PAL[4]),
         (8.45, "Merkle root per batch\nin permissioned\nledger (2f+1 validators)", PAL[3])]
for x0, t, c in boxes:
    ax.add_patch(FancyBboxPatch((x0, 1.7), bw, 1.2, boxstyle="round,pad=0.03", fc=c, ec="none", alpha=.93))
    ax.text(x0 + bw / 2, 2.3, t, ha="center", va="center", color="white", fontsize=6.3, fontweight="bold")
for x0 in (2.0, 4.1, 6.2, 8.3):
    ax.add_patch(FancyArrowPatch((x0 - .02, 2.3), (x0 + .17, 2.3), arrowstyle="-|>", mutation_scale=7, color="k", lw=.7))
for x0, t in ((6.35, "Off-chain store\n(full alert + explanation)"), (8.45, "Auditor: recompute leaf,\nMerkle proof, chain,\nmodel hash")):
    ax.add_patch(FancyBboxPatch((x0, 0.2), bw, .95, boxstyle="round,pad=0.03", fc="#EEEEEE", ec="grey", lw=.6))
    ax.text(x0 + bw / 2, .675, t, ha="center", va="center", fontsize=6.3)
ax.add_patch(FancyArrowPatch((6.35 + bw / 2, 1.7), (6.35 + bw / 2, 1.18), arrowstyle="-|>", mutation_scale=7, color="k", lw=.7))
ax.add_patch(FancyArrowPatch((8.45 + bw / 2, 1.7), (8.45 + bw / 2, 1.18), arrowstyle="<|-|>", mutation_scale=7, color="k", lw=.7))
ax.add_patch(FancyArrowPatch((8.43, .675), (8.33, .675), arrowstyle="<|-|>", mutation_scale=7, color="k", lw=.7))
fig.savefig(f"{OUT}/f1_framework.png"); plt.close(fig)

# ---------------- Fig 2: leakage evidence
fig, axs = plt.subplots(1, 3, figsize=(W, 2.15), gridspec_kw={"width_ratios": [5, 1.3, 2.2], "wspace": .45})
ax = axs[0]; groups = [("WUSTL-EHMS-2020", p) for p in ("P1", "P2", "P4")] + [("ECU-IoHT", p) for p in ("P1", "P2", "P3", "P4", "P5")]
xs, labs, pos = [], [], 0
for k, (ds, pr) in enumerate(groups):
    if k == 3:
        pos += .7
    for j, m in enumerate(["RF", "HGB", "MLP"]):
        r = next(x for x in abl if x["dataset"] == ds and x["protocol"] == pr and x["model"] == m)
        ax.bar(pos + (j - 1) * .26, r["pooled"]["macro_f1"], .26, color=PAL[j], label=m if k == 0 else None,
               yerr=np.std(r["per_fold"]["macro_f1"]), error_kw=dict(lw=.5, capsize=1))
    xs.append(pos); labs.append(pr); pos += 1
ax.set_xticks(xs); ax.set_xticklabels(labs); ax.set_ylim(0, 1.12); ax.set_ylabel("Macro-F1")
ax.text(np.mean(xs[:3]), 1.06, "WUSTL-EHMS-2020", ha="center", fontsize=6.5, fontweight="bold")
ax.text(np.mean(xs[3:]), 1.06, "ECU-IoHT", ha="center", fontsize=6.5, fontweight="bold")
ax.legend(frameon=False, ncol=3, fontsize=6, loc="upper center", bbox_to_anchor=(.5, -.13)); ax.set_title("(a)", fontsize=7, loc="left")
d = nn[nn.dataset == DS[0]]
axs[1].bar([0, 1], d.median_nn, color=[PAL[0], PAL[3]], width=.6); axs[1].set_xticks([0, 1]); axs[1].set_xticklabels(["P2", "P4"])
axs[1].set_ylabel("Median NN distance"); axs[1].set_title("(b)", fontsize=7, loc="left")
d = nn[nn.dataset == DS[1]]
axs[2].bar(range(len(d)), d.frac_exact_twin * 100, color=PAL[3], width=.6); axs[2].set_xticks(range(len(d)))
axs[2].set_xticklabels(["P2", "P3", "P4", "P5"]); axs[2].set_ylabel("% test rows with exact twin"); axs[2].set_ylim(0, 105)
axs[2].set_title("(c)", fontsize=7, loc="left")
fig.savefig(f"{OUT}/f2_leakage.png"); plt.close(fig)

# ---------------- Fig 3: feature importance
fig, axs = plt.subplots(2, 2, figsize=(W, 3.0))
for i, ds in enumerate(DS):
    for j, st in enumerate(["naive", "controlled"]):
        r = ex[(ds, st)]; g = pd.Series(r["global_imp"]).sort_values(ascending=False).head(6)[::-1]
        a = axs[i, j]; a.barh(g.index, g.values, color=PAL[3] if st == "naive" else PAL[0], height=.65)
        a.set_title(f"{ds}, {'P1 (naive)' if st == 'naive' else 'controlled'} [{r['model']}]", fontsize=6.8)
        a.tick_params(axis="y", labelsize=6.3)
        if i == 1:
            a.set_xlabel("mean |Shapley value|")
fig.tight_layout(h_pad=.8, w_pad=1.2); fig.savefig(f"{OUT}/f3_importance.png"); plt.close(fig)

# ---------------- Fig 4: confusion (WUSTL controlled best)
best = max((x for x in abl if x["dataset"] == DS[0] and x["protocol"] == "P4" and x["features"] == "free"), key=lambda x: x["pooled"]["macro_f1"])
cm = np.array(best["cm"]); pct = cm / np.maximum(cm.sum(1, keepdims=True), 1)
fig, ax = plt.subplots(figsize=(N, 2.45)); ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
for a in range(3):
    for b in range(3):
        ax.text(b, a, f"{cm[a, b]}\n({pct[a, b]*100:.0f}%)", ha="center", va="center", fontsize=6.3, color="white" if pct[a, b] > .55 else "black")
lab = ["Normal", "Spoofing", "Data alt."]
ax.set_xticks(range(3)); ax.set_xticklabels(lab); ax.set_yticks(range(3)); ax.set_yticklabels(lab)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
for s in ax.spines.values():
    s.set_visible(False)
fig.savefig(f"{OUT}/f4_confusion.png"); plt.close(fig); print("confusion model:", best["model"])

# ---------------- Fig 5: example explanation
r = ex[(DS[0], "controlled")]; a = next(x for x in r["alerts"] if x["pred"] == x["true"] == 2)
o = np.argsort(-np.abs(a["phi"]))[:7][::-1]; nm = np.array(r["feats"])[o]; v = a["phi"][o]
fig, ax = plt.subplots(figsize=(N, 2.0)); ax.barh(nm, v, color=[PAL[2] if x > 0 else PAL[3] for x in v], height=.65); ax.axvline(0, color="k", lw=.5)
ax.set_xlabel("Shapley value (predicted-class probability)"); ax.tick_params(axis="y", labelsize=6.3)
cn = ["Normal", "Spoofing", "Data Alteration"]
ax.set_title(f"{a['alert_id']}: predicted {cn[a['pred']]} (p = {a['score']:.2f})", fontsize=6.8)
fig.savefig(f"{OUT}/f5_example.png"); plt.close(fig)
print(a["alert_id"], a["pred"], a["true"], round(a["score"], 3), list(zip(nm[::-1], np.round(v[::-1], 3))))
