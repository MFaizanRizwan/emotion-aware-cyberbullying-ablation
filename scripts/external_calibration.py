"""External-domain calibration with a held-out external dev split (no GPU, uses saved predictions).

Rule, fixed before looking at any calibrated result:
  1. The 4-class external posts are split once, stratified by label, 50 % ext-dev / 50 % ext-test (random_state 2026).
  2. For every saved run (model x seed), a class-bias correction b (4 offsets, b[not_cyberbullying] = 0) is fitted on
     ext-dev only, by minimising the log-loss of softmax(log p + b). This corrects the class-prior shift between the
     primary and the external data.
  3. The same procedure is applied to every model (proposed, base V1, all baselines).
  4. Only ext-test is reported: accuracy, macro-F1 and accuracy on ext-test posts not seen in that seed's training rows,
     before and after calibration. Internal test results are untouched.

    python scripts/external_calibration.py [preds_dir ...]   (default: data/ablation_run/preds)
Outputs go to outputs/external_calibration/.
"""
import sys, re, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "data" / "base_run" / "splits"
PRED_DIRS = [Path(p) for p in sys.argv[1:]] or [ROOT / "data" / "ablation_run" / "preds"]
OUT = ROOT / "outputs" / "external_calibration"; OUT.mkdir(parents=True, exist_ok=True)
K, SEEDS, EXT_SPLIT_SEED = 4, [1, 2, 3, 4, 5], 2026
CLASSES = ["not_cyberbullying", "ethnicity", "gender", "religion"]

# ---- data and splits (same split function as the notebooks) ------------------------------------------
prim = pd.read_parquet(BASE / "clean_primary.parquet"); ext = pd.read_parquet(BASE / "clean_external.parquet")
y_all = prim["label_id"].to_numpy().astype(np.int64)
def make_split(y, seed):
    idx = np.arange(len(y))
    trv, te = train_test_split(idx, test_size=0.20, stratify=y, random_state=seed)
    tr, va = train_test_split(trv, test_size=0.125, stratify=y[trv], random_state=seed)
    return np.sort(tr), np.sort(va), np.sort(te)
EXT4 = ext["label4_id"].notna().to_numpy(); Y4 = ext.loc[EXT4, "label4_id"].astype(int).to_numpy()
ext_text4 = ext.loc[EXT4, "text_clean"].to_numpy()
pos = np.arange(EXT4.sum())
dev, test = train_test_split(pos, test_size=0.5, stratify=Y4, random_state=EXT_SPLIT_SEED)
dev, test = np.sort(dev), np.sort(test)
SEEN = {}
for s in SEEDS:
    tr = make_split(y_all, s)[0]; SEEN[s] = pd.Series(ext_text4).isin(set(prim["text_clean"].iloc[tr])).to_numpy()
print(f"external 4-class posts: {len(pos):,} -> ext-dev {len(dev):,} / ext-test {len(test):,}")

# ---- calibration --------------------------------------------------------------------------------
def fit_bias(logp, y):
    def nll(b4):
        z = logp + np.r_[0.0, b4]; z = z - z.max(1, keepdims=True)
        lse = np.log(np.exp(z).sum(1)); return float((lse - z[np.arange(len(y)), y]).mean())
    return np.r_[0.0, minimize(nll, np.zeros(K - 1), method="L-BFGS-B").x]

def scores(pred, y, seen):
    return {"acc": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro", labels=list(range(K)), zero_division=0),
            "acc_unseen": float((pred[~seen] == y[~seen]).mean())}

rows = []
for d in PRED_DIRS:
    for f in sorted(d.glob("*.npz")):
        m = re.match(r"(.+?)__(.+)__s(\d+)\.npz$", f.name)
        if not m: continue
        track, model, seed = m.group(1), m.group(2), int(m.group(3))
        if track == "frozen": continue
        p = np.load(f)["ext_proba"][EXT4].astype(np.float64); logp = np.log(np.clip(p, 1e-9, 1))
        b = fit_bias(logp[dev], Y4[dev])
        before, after = logp.argmax(1), (logp + b).argmax(1)
        sb, sa = scores(before[test], Y4[test], SEEN[seed][test]), scores(after[test], Y4[test], SEEN[seed][test])
        rows.append({"track": track, "model": model, "seed": seed, **{f"{k}_before": v for k, v in sb.items()},
                     **{f"{k}_after": v for k, v in sa.items()}, "bias": np.round(b, 3).tolist(),
                     "pred_share_not_cb_before": float((before[test] == 0).mean()), "pred_share_not_cb_after": float((after[test] == 0).mean())})
R = pd.DataFrame(rows); R.to_csv(OUT / "per_run.csv", index=False)
print(f"true share of not_cyberbullying in ext-test: {(Y4[test] == 0).mean():.3f}")

# ---- summary -----------------------------------------------------------------------------------
mets = ["acc", "macro_f1", "acc_unseen"]
S = R.groupby(["track", "model"]).agg(n_seeds=("seed", "size"),
                                     **{f"{m}_{w}_mean": (f"{m}_{w}", "mean") for m in mets for w in ("before", "after")},
                                     acc_after_sd=("acc_after", "std"),
                                     not_cb_share_before=("pred_share_not_cb_before", "mean"),
                                     not_cb_share_after=("pred_share_not_cb_after", "mean")).reset_index()
S = S.sort_values("acc_after_mean", ascending=False); S.to_csv(OUT / "summary.csv", index=False)
with pd.option_context("display.width", 250, "display.max_columns", 30):
    print("\nExternal TEST half (mean over seeds), before -> after calibration:")
    print(S.round(4).to_string(index=False))

# ---- paired comparisons on calibrated ext-test accuracy ----------------------------------------------
def paired(a, b, metric="acc_after"):
    A = R[(R.track == a[0]) & (R.model == a[1])].set_index("seed")[metric]
    B = R[(R.track == b[0]) & (R.model == b[1])].set_index("seed")[metric]
    c = sorted(set(A.index) & set(B.index)); d = (A[c] - B[c]).to_numpy()
    p = float(stats.ttest_rel(A[c], B[c]).pvalue) if len(c) > 1 and d.std() > 0 else np.nan
    return {"n_seeds": len(c), "mean_diff": float(d.mean()) if len(c) else np.nan, "t_p": p}

sel = ROOT / "data" / "ablation_run" / "results" / "proposed_selection.json"
props = [("ft", json.load(open(sel))["proposed_ft"])] if sel.exists() else []
dsel = ROOT / "data" / "domain_run" / "results" / "proposed_selection.json"   # hate-encoder run, chosen on validation
if dsel.exists() and (R.track == "dom").any(): props.append(("dom", json.load(open(dsel))["proposed"]))
P = []
for pt, pm in props:
    for (t, m) in R[["track", "model"]].drop_duplicates().itertuples(index=False):
        if (t, m) == (pt, pm): continue
        for metric in ["acc_after", "acc_unseen_after", "macro_f1_after"]:
            P.append({"proposed": f"{pt} {pm}", "reference": f"{t} {m}", "metric": metric, **paired((pt, pm), (t, m), metric)})
P = pd.DataFrame(P)
if len(P):
    P.to_csv(OUT / "paired.csv", index=False)
    print("\nProposed minus reference on calibrated ext-test (positive = proposed better):")
    print(P[P.metric == "acc_after"].round(5).to_string(index=False))
print(f"\nwritten: {OUT}")
