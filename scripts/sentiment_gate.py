"""Whole pipeline = encoder prediction -> (optional) ext-dev calibration -> sentiment gate on not_cyberbullying predictions.

Rule, fixed before any result was seen:
  * Sentiment = cardiffnlp/twitter-roberta-base-sentiment probabilities from the base reproduction (column 0 = negative).
  * Gate: a post the model labels not_cyberbullying is relabelled to its most probable bullying class (ethnicity, gender,
    religion) if its negative-sentiment probability >= tau.
  * tau is chosen per model and seed on ext-dev only, from {0.50, 0.55, ..., 0.95, 'never'} by ext-dev accuracy.
    True labels of ext-test are never used; the rows the model got wrong are NOT looked up.
  * Same external split as scripts/external_calibration.py (stratified 50/50, random_state 2026); only ext-test reported.
  * Every model gets the same four pipelines: raw, +calib, +gate, +calib+gate (calibration fitted on ext-dev, then tau
    fitted on ext-dev after calibration). The internal primary test is scored with the same fitted bias and tau.
  * Proposed = the hate-encoder run's validation-chosen model (data/domain_run/results/proposed_selection.json).

    python scripts/sentiment_gate.py   -> outputs/sentiment_gate/{per_run,summary,paired}.csv
"""
import re, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "data" / "base_run"
OUT = ROOT / "outputs" / "sentiment_gate"; OUT.mkdir(parents=True, exist_ok=True)
PRED_DIRS = [ROOT / "data" / "ablation_run" / "preds", ROOT / "data" / "domain_run" / "preds"]
K, SEEDS, TAUS = 4, [1, 2, 3, 4, 5], [round(t, 2) for t in np.arange(0.50, 0.951, 0.05)] + [None]

prim = pd.read_parquet(BASE / "splits" / "clean_primary.parquet"); ext = pd.read_parquet(BASE / "splits" / "clean_external.parquet")
y_prim = prim["label_id"].to_numpy().astype(np.int64)
neg_p = np.load(BASE / "features" / "primary_sent.npy")[:, 0]; neg_e_all = np.load(BASE / "features" / "external_sent.npy")[:, 0]
def make_split(y, seed):
    idx = np.arange(len(y)); trv, te = train_test_split(idx, test_size=0.20, stratify=y, random_state=seed)
    tr, va = train_test_split(trv, test_size=0.125, stratify=y[trv], random_state=seed); return np.sort(tr), np.sort(va), np.sort(te)
EXT4 = ext["label4_id"].notna().to_numpy(); Y4 = ext.loc[EXT4, "label4_id"].astype(int).to_numpy(); NEG = neg_e_all[EXT4]
etext = ext.loc[EXT4, "text_clean"].to_numpy()
dev, test = train_test_split(np.arange(len(Y4)), test_size=0.5, stratify=Y4, random_state=2026); dev, test = np.sort(dev), np.sort(test)
SEEN = {s: pd.Series(etext).isin(set(prim["text_clean"].iloc[make_split(y_prim, s)[0]])).to_numpy() for s in SEEDS}

def fit_bias(logp, y):
    def nll(b4):
        z = logp + np.r_[0.0, b4]; z = z - z.max(1, keepdims=True); return float((np.log(np.exp(z).sum(1)) - z[np.arange(len(y)), y]).mean())
    return np.r_[0.0, minimize(nll, np.zeros(K - 1), method="L-BFGS-B").x]

def gate(z, neg, tau):
    pred = z.argmax(1)
    if tau is None: return pred
    m = (pred == 0) & (neg >= tau); pred = pred.copy(); pred[m] = 1 + z[m, 1:].argmax(1); return pred

def fit_tau(z, neg, y):
    return max(TAUS, key=lambda t: (accuracy_score(y, gate(z, neg, t)), t is None))   # ties -> prefer no gate

rows = []
for d in PRED_DIRS:
    for f in sorted(d.glob("*.npz")):
        m = re.match(r"(.+?)__(.+)__s(\d+)\.npz$", f.name)
        if not m or m.group(1) == "frozen" or m.group(2) == "V5": continue
        track, model, seed = m.group(1), m.group(2), int(m.group(3)); a = np.load(f)
        le = np.log(np.clip(a["ext_proba"][EXT4].astype(np.float64), 1e-9, 1))
        lt = np.log(np.clip(a["test_proba"].astype(np.float64), 1e-9, 1)); yt, nt = y_prim[a["test_idx"]], neg_p[a["test_idx"]]
        b = fit_bias(le[dev], Y4[dev])
        for pipe, bias in (("raw", None), ("calib", b)):
            ze, zt = (le, lt) if bias is None else (le + bias, lt + bias)
            for use_gate in (False, True):
                tau = fit_tau(ze[dev], NEG[dev], Y4[dev]) if use_gate else None
                pe, pt = gate(ze, NEG, tau), gate(zt, nt, tau)
                name = pipe + ("+gate" if use_gate else "")
                rows.append({"track": track, "model": model, "seed": seed, "pipeline": name, "tau": tau,
                             "ext_acc": accuracy_score(Y4[test], pe[test]),
                             "ext_macro_f1": f1_score(Y4[test], pe[test], average="macro", labels=list(range(K))),
                             "ext_acc_unseen": float((pe[test][~SEEN[seed][test]] == Y4[test][~SEEN[seed][test]]).mean()),
                             "int_test_acc": accuracy_score(yt, pt), "int_test_macro_f1": f1_score(yt, pt, average="macro")})
R = pd.DataFrame(rows); R.to_csv(OUT / "per_run.csv", index=False)

S = (R.groupby(["track", "model", "pipeline"]).agg(n=("seed", "size"), ext_acc=("ext_acc", "mean"), ext_acc_sd=("ext_acc", "std"),
     ext_macro_f1=("ext_macro_f1", "mean"), ext_acc_unseen=("ext_acc_unseen", "mean"), int_test_acc=("int_test_acc", "mean"),
     int_test_macro_f1=("int_test_macro_f1", "mean"), taus=("tau", lambda t: list(t))).reset_index().sort_values("ext_acc", ascending=False))
S.to_csv(OUT / "summary.csv", index=False)
with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_rows", 200):
    print(S.round(4).to_string(index=False))

prop = json.load(open(ROOT / "data" / "domain_run" / "results" / "proposed_selection.json"))["proposed"]
A = R[(R.track == "dom") & (R.model == prop) & (R.pipeline == "calib+gate")].set_index("seed")
P = []
for (t, m, pl), B in R.groupby(["track", "model", "pipeline"]):
    if (t, m, pl) == ("dom", prop, "calib+gate"): continue
    B = B.set_index("seed"); c = sorted(set(A.index) & set(B.index))
    for met in ("ext_acc", "ext_acc_unseen", "ext_macro_f1", "int_test_acc"):
        dl = (A.loc[c, met] - B.loc[c, met]).to_numpy()
        p = float(stats.ttest_rel(A.loc[c, met], B.loc[c, met]).pvalue) if len(c) > 1 and dl.std() > 0 else np.nan
        P.append({"reference": f"{t} {m} [{pl}]", "metric": met, "n_seeds": len(c), "mean_diff": dl.mean(),
                  "wins": int((dl > 0).sum()), "t_p": p})
P = pd.DataFrame(P); P.to_csv(OUT / "paired.csv", index=False)
with pd.option_context("display.width", 250, "display.max_rows", 200):
    print(f"\nWhole pipeline (dom {prop} + calib + gate) minus reference, ext-test accuracy:")
    print(P[P.metric == "ext_acc"].sort_values("mean_diff").round(5).to_string(index=False))
print(f"\nwritten: {OUT}")
