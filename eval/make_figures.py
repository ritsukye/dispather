"""Figures for the paper from eval/final_evaluation.py outputs.

python eval/make_figures.py RESULTS_DIR

Writes fig1..fig5 (.png at 300 dpi and .pdf) into RESULTS_DIR/figures. Light mode, print-friendly.
Palette: validated categorical slots (blue, orange, aqua, yellow) and a one-hue blue ramp.
"""
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

RES = sys.argv[1]
OUT = os.path.join(RES, "figures")
os.makedirs(OUT, exist_ok=True)

INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed order, validated
BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
LABELS = ["police", "social_services", "fire", "medical", "traffic", "general_update"]
NICE = {"police": "Police", "social_services": "Social services", "fire": "Fire", "medical": "Medical",
        "traffic": "Traffic", "general_update": "General update"}
SETTINGS = ["synthetic random split (80/20)", "synthetic grouped split (5-fold by template)",
            "real calls 0-49 (consensus)", "real calls 0-517 (all)"]
SHORT = {SETTINGS[0]: "Synthetic\nrandom split", SETTINGS[1]: "Synthetic\ngrouped split",
         SETTINGS[2]: "Real calls 0–49\n(consensus, n=50)", SETTINGS[3]: "Real calls 0–517\n(all, n=518)"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.facecolor": SURF,
                     "figure.facecolor": SURF, "axes.titleweight": "bold", "axes.titlesize": 10,
                     "axes.titlecolor": INK, "axes.titlelocation": "left"})

S = pd.read_csv(os.path.join(RES, "metrics_summary.csv"))
PL = pd.read_csv(os.path.join(RES, "per_label_metrics.csv"))
C = pd.read_csv(os.path.join(RES, "confusion_matrices.csv"))
v0 = S[S.model == "v0"].set_index("setting")


def style(ax, ygrid=True):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=0)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def bars(ax, groups, series, values, colors, width=0.24, labels=True, fmt="{:.2f}"):
    x = np.arange(len(groups))
    n = len(series)
    for j, (sname, col) in enumerate(zip(series, colors)):
        xs = x + (j - (n - 1) / 2) * (width + 0.02)  # 2pt gap between adjacent bars
        vals = values[j]
        ax.bar(xs, vals, width, color=col, label=sname, edgecolor=SURF, linewidth=1)
        if labels:
            for xi, v in zip(xs, vals):
                ax.text(xi, v + 0.015, fmt.format(v), ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x, groups)


# Fig 1: headline metrics across the four evaluation settings
fig, ax = plt.subplots(figsize=(7.2, 3.4))
mets = [("micro_f1", "Micro F1"), ("macro_f1", "Macro F1"), ("exact_match", "Exact match")]
bars(ax, [SHORT[s] for s in SETTINGS], [m[1] for m in mets],
     [[v0.loc[s, m[0]] for s in SETTINGS] for m in mets], SERIES[:3])
style(ax)
ax.set_ylim(0, 1.12)
ax.set_ylabel("Score")
ax.set_title("Fig. 1  v0 model: performance collapses from synthetic to real calls")
ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=8)
save(fig, "fig1_headline_metrics")

# Fig 2: per-category F1 heatmap (categories x settings)
v0pl = PL[PL.model == "v0"]
M = np.array([[v0pl[(v0pl.setting == s) & (v0pl.label == l)].f1.iloc[0] for s in SETTINGS] for l in LABELS])
fig, ax = plt.subplots(figsize=(6.4, 3.6))
im = ax.imshow(M, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(SETTINGS)), [SHORT[s] for s in SETTINGS], fontsize=8)
ax.set_yticks(range(len(LABELS)), [NICE[l] for l in LABELS])
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8,
                color=SURF if M[i, j] > 0.55 else INK)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.outline.set_visible(False)
cb.ax.tick_params(length=0, labelsize=7)
cb.set_label("F1", color=INK2)
ax.set_title("Fig. 2  Per-category F1 by evaluation setting (v0)")
save(fig, "fig2_per_category_f1_heatmap")

# Fig 3: precision vs recall per category on all 518 real calls
r = v0pl[v0pl.setting == SETTINGS[3]].set_index("label").loc[LABELS]
fig, ax = plt.subplots(figsize=(7.2, 3.3))
bars(ax, [NICE[l] for l in LABELS], ["Precision", "Recall"], [r.precision.values, r.recall.values], SERIES[:2], width=0.36)
for i, l in enumerate(LABELS):
    ax.text(i, -0.13, f"n={int(r.loc[l, 'support'])}", ha="center", va="top", fontsize=7, color=INK2,
            transform=ax.get_xaxis_transform())
style(ax)
ax.set_ylim(0, 1.15)
ax.set_ylabel("Score")
ax.set_title("Fig. 3  Real calls (n=518): high precision, very low recall (v0)")
ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=8)
save(fig, "fig3_precision_recall_real518")

# Fig 4: multilabel confusion matrices on all 518 real calls
cm = C[(C.model == "v0") & (C.setting == SETTINGS[3])].set_index("label").loc[LABELS]
fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.8))
for ax, l in zip(axes.ravel(), LABELS):
    m = np.array([[cm.loc[l, "TN"], cm.loc[l, "FP"]], [cm.loc[l, "FN"], cm.loc[l, "TP"]]])
    ax.imshow(m, cmap=BLUES, vmin=0, vmax=518)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=10, fontweight="bold",
                    color=SURF if m[i, j] > 280 else INK)
    ax.set_xticks([0, 1], ["Pred. no", "Pred. yes"], fontsize=7)
    ax.set_yticks([0, 1], ["True no", "True yes"], fontsize=7)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(NICE[l], fontsize=9, loc="center")
fig.suptitle("Fig. 4  Per-category confusion matrices, real calls 0–517 (v0)", x=0.02, ha="left",
             fontweight="bold", fontsize=10, color=INK)
fig.tight_layout()
save(fig, "fig4_confusion_matrices_real518")

# Fig 5 (supplementary): frozen improved models vs v0 on real calls, micro F1 with 95% bootstrap CI
models = [m for m in ["v0", "ensemble_lr", "ensemble_lr_svm_cost"] if m in set(S.model)]
mnames = {"v0": "v0 (template data, 0.5 cutoff)", "ensemble_lr": "Ensemble, logistic regression",
          "ensemble_lr_svm_cost": "Ensemble + SVM, cost cutoffs"}
sets = [SETTINGS[2], SETTINGS[3]]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
x = np.arange(len(sets))
w = 0.24
for j, (mname, col) in enumerate(zip(models, SERIES)):
    sub = S[S.model == mname].set_index("setting")
    vals = [sub.loc[s, "micro_f1"] for s in sets]
    cis = [eval(sub.loc[s, "micro_f1_ci"]) if isinstance(sub.loc[s, "micro_f1_ci"], str) else sub.loc[s, "micro_f1_ci"] for s in sets]
    lo = [v - c[0] for v, c in zip(vals, cis)]
    hi = [c[1] - v for v, c in zip(vals, cis)]
    xs = x + (j - (len(models) - 1) / 2) * (w + 0.02)
    ax.bar(xs, vals, w, color=col, label=mnames[mname], edgecolor=SURF, linewidth=1)
    ax.errorbar(xs, vals, yerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
    for xi, v, c in zip(xs, vals, cis):
        ax.text(xi, c[1] + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
ax.set_xticks(x, [SHORT[s] for s in sets])
style(ax)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Micro F1 (95% bootstrap CI)")
ax.set_title("Fig. 5  Supplementary: frozen improved models on real calls")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=7.5)
save(fig, "fig5_supplementary_models")
print("figures written to", OUT, sorted(os.listdir(OUT)))
