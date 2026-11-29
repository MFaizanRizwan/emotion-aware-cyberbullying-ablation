"""Figures and extra tables for the paper, from saved outputs only (no training).

Needs: outputs/ensemble/per_run.csv (scripts/ensemble.py), data/ablation_run/results, data/domain_run, data/base_run.
    python scripts/make_paper_figures.py   -> outputs/paper/{fig_*.png, per_class_ext_test.csv, confusion_ext_test.csv}
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "paper"; OUT.mkdir(parents=True, exist_ok=True)
BLUE, ORANGE, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#9aa0a6", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})
CLASSES = ["not_cyberbullying", "ethnicity", "gender", "religion"]

def grid(ax, axis="x"): ax.grid(axis=axis, color=GRID, lw=0.6); ax.set_axisbelow(True)

# ---- Fig 1: external accuracy, raw vs calibrated -------------------------------------------------------
E = pd.read_csv(ROOT / "outputs" / "ensemble" / "per_run.csv")
show = [("TF-IDF+SVM", "TF-IDF+SVM"), ("TF-IDF+BERT+XGBoost", "TF-IDF+BERT+XGBoost"), ("Base V1", "Base paper model (V1)"),
        ("RoBERTa FT", "RoBERTa fine-tuned"), ("HateRoBERTa V3 (proposed encoder)", "HateRoBERTa V3"),
        ("PROPOSED ensemble: HateRoBERTa V3 + RoBERTa FT", "Proposed ensemble")]
fig, ax = plt.subplots(figsize=(6.6, 3.4)); y = np.arange(len(show)); h = 0.36
for j, (pipe, col, lab) in enumerate([("raw", ORANGE, "No calibration"), ("calib", BLUE, "Ext-dev calibration")]):
    g = E[E.pipeline == pipe].groupby("model")["ext_acc"]; m, sd = g.mean(), g.std()
    vals = [m[k] for k, _ in show]; err = [sd[k] for k, _ in show]
    ax.barh(y + (j - 0.5) * h, vals, h * 0.92, xerr=err, color=col, label=lab, error_kw={"ecolor": INK2, "lw": 0.8, "capsize": 2})
    for yi, v, e in zip(y, vals, err): ax.text(v + e + 0.001, yi + (j - 0.5) * h, f"{v:.4f}", va="center", fontsize=7, color=INK)
ax.set_yticks(y, [l for _, l in show]); ax.set_xlim(0.82, 0.892); ax.set_xlabel("External test accuracy (mean ± SD, 5 seeds)")
ax.legend(frameon=False, loc="lower right", fontsize=8); grid(ax)
fig.savefig(OUT / "fig_external_accuracy.png"); plt.close(fig)

# ---- Fig 2: per-seed external accuracy -----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.2, 3.0))
for (mdl, pipe), col, lab, mk in [(("PROPOSED ensemble: HateRoBERTa V3 + RoBERTa FT", "calib"), BLUE, "Proposed ensemble (calibrated)", "o"),
                                  (("RoBERTa FT", "calib"), ORANGE, "RoBERTa FT (calibrated)", "s"),
                                  (("RoBERTa FT", "raw"), GRAY, "RoBERTa FT (raw)", "^")]:
    d = E[(E.model == mdl) & (E.pipeline == pipe)].sort_values("seed")
    ax.plot(d.seed, d.ext_acc, color=col, lw=2, marker=mk, ms=6, label=lab)
ax.set_xticks([1, 2, 3, 4, 5]); ax.set_xlabel("Seed (data split)"); ax.set_ylabel("External test accuracy")
ax.legend(frameon=False, fontsize=8); grid(ax, "y")
fig.savefig(OUT / "fig_per_seed_external.png"); plt.close(fig)

# ---- Fig 3: ablation V1-V7, frozen vs fine-tuned encoder ---------------------------------------------
A = pd.read_csv(ROOT / "data" / "ablation_run" / "results" / "summary_by_model.csv")
vs = ["V1", "V2", "V3", "V4", "V6", "V7"]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8), sharey=False)
for ax, met, title in [(axs[0], "test_macro_f1_mean", "Internal test macro-F1"), (axs[1], "ext4_macro_f1_mean", "External macro-F1")]:
    x = np.arange(len(vs)); w = 0.38
    for j, (tr, col, lab) in enumerate([("frozen", ORANGE, "Frozen roberta-base"), ("ft", BLUE, "Fine-tuned roberta-base")]):
        v = [A[(A.track == tr) & (A.model == m)][met].iloc[0] for m in vs]
        ax.bar(x + (j - 0.5) * w, v, w * 0.92, color=col, label=lab)
    ax.set_xticks(x, vs); ax.set_title(title, fontsize=9, color=INK); ax.set_ylim(0.70 if "ext" in met else 0.88, 1.0 if "test" in met else 0.87); grid(ax, "y")
axs[0].legend(frameon=False, fontsize=7, loc="upper left")
fig.text(0.5, -0.04, "V5 (emotion + sentiment only, no context) omitted: macro-F1 0.473 internal / 0.351 external", ha="center", fontsize=7, color=INK2)
fig.savefig(OUT / "fig_ablation_variants.png"); plt.close(fig)

# ---- Fig 4: internal vs external trade-off -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(5.2, 3.4))
for k, lab in show:
    pts = [E[(E.model == k) & (E.pipeline == pp)][["int_test_acc", "ext_acc"]].mean() for pp in ("raw", "calib")]
    ax.annotate("", xy=tuple(pts[1]), xytext=tuple(pts[0]), arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 0.8}, zorder=2)
    for pipe, col, mk in [("raw", ORANGE, "o"), ("calib", BLUE, "s")]:
        d = E[(E.model == k) & (E.pipeline == pipe)]; ax.scatter(d.int_test_acc.mean(), d.ext_acc.mean(), color=col, marker=mk, s=40, zorder=3)
        if pipe == "calib": ax.annotate(lab, (d.int_test_acc.mean(), d.ext_acc.mean()), xytext=(4, 3), textcoords="offset points", fontsize=7, color=INK)
ax.scatter([], [], color=ORANGE, marker="o", label="No calibration"); ax.scatter([], [], color=BLUE, marker="s", label="Ext-dev calibration")
ax.set_xlabel("Internal test accuracy"); ax.set_ylabel("External test accuracy"); ax.legend(frameon=False, fontsize=8, loc="lower left"); grid(ax, "both")
fig.savefig(OUT / "fig_internal_vs_external.png"); plt.close(fig)

# ---- per-class F1 and confusion on ext-test (all seeds pooled) ----------------------------------------
BASE = ROOT / "data" / "base_run"
ext = pd.read_parquet(BASE / "splits" / "clean_external.parquet"); M = ext["label4_id"].notna().to_numpy()
Y4 = ext.loc[M, "label4_id"].astype(int).to_numpy()
dev, test = train_test_split(np.arange(len(Y4)), test_size=0.5, stratify=Y4, random_state=2026); dev, test = np.sort(dev), np.sort(test)
def fit_bias(lp, y):
    def nll(b):
        z = lp + np.r_[0.0, b]; z = z - z.max(1, keepdims=True); return float((np.log(np.exp(z).sum(1)) - z[np.arange(len(y)), y]).mean())
    return np.r_[0.0, minimize(nll, np.zeros(3), method="L-BFGS-B").x]
prop = json.load(open(ROOT / "data" / "domain_run" / "results" / "proposed_selection.json"))["proposed"]
def probs(name, s):
    if name == "ens": return (probs("dom", s) + probs("rob", s)) / 2
    f = ROOT / "data" / ("domain_run" if name == "dom" else "ablation_run") / "preds" / (f"dom__{prop}__s{s}.npz" if name == "dom" else f"baseline__RoBERTa_fine_tuned__s{s}.npz")
    return np.load(f)["ext_proba"][M].astype(np.float64)
rows, cms = [], {}
for name, lab, calib in [("rob", "RoBERTa FT (raw)", False), ("rob", "RoBERTa FT (calibrated)", True), ("ens", "Proposed ensemble (calibrated)", True)]:
    cm = np.zeros((4, 4), int); pr_all, yt_all = [], []
    for s in [1, 2, 3, 4, 5]:
        lp = np.log(np.clip(probs(name, s), 1e-9, 1)); b = fit_bias(lp[dev], Y4[dev]) if calib else 0.0
        pr = (lp + b).argmax(1)[test]; cm += confusion_matrix(Y4[test], pr, labels=range(4)); pr_all.append(pr); yt_all.append(Y4[test])
    p, r, f, _ = precision_recall_fscore_support(np.concatenate(yt_all), np.concatenate(pr_all), labels=range(4), zero_division=0)
    for c in range(4): rows.append({"model": lab, "class": CLASSES[c], "precision": p[c], "recall": r[c], "f1": f[c]})
    cms[lab] = cm
pd.DataFrame(rows).round(4).to_csv(OUT / "per_class_ext_test.csv", index=False)
pd.concat({k: pd.DataFrame(v, index=CLASSES, columns=CLASSES) for k, v in cms.items()}).to_csv(OUT / "confusion_ext_test.csv")

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1))
for ax, lab in zip(axs, ["RoBERTa FT (raw)", "Proposed ensemble (calibrated)"]):
    cm = cms[lab]; n = cm / cm.sum(1, keepdims=True)
    ax.imshow(n, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4): ax.text(j, i, f"{n[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if n[i, j] > 0.6 else INK)
    short = ["not_cb", "ethnicity", "gender", "religion"]
    ax.set_xticks(range(4), short, fontsize=7); ax.set_yticks(range(4), short, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(lab, fontsize=9, color=INK)
    for sp in ax.spines.values(): sp.set_visible(False)
fig.subplots_adjust(wspace=0.45)   # caption (in the paper): external test half, 5 seeds pooled, row-normalised
fig.savefig(OUT / "fig_confusion_external.png"); plt.close(fig)
print(pd.DataFrame(rows).round(4).to_string(index=False)); print("written:", OUT)
