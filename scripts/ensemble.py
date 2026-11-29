"""Encoder ensemble: average the probabilities of the hate-speech encoder model and the fine-tuned roberta-base.

Design, fixed before any result was seen:
  * PROPOSED ensemble = equal-weight mean of class probabilities of (a) the hate-encoder run's validation-chosen model
    (dom V3, data/domain_run/results/proposed_selection.json) and (b) fine-tuned roberta-base (baseline RoBERTa FT),
    same seed. No weights are tuned.
  * Control ensembles, built the same way, so a gain can be attributed to the hate encoder and not to ensembling itself:
      - RoBERTa FT + TF-IDF+BERT+XGBoost (best non-transformer baseline),
      - RoBERTa FT + base V1 (two roberta-base models),
      - HateRoBERTa classifier alone + RoBERTa FT.
  * Every model and ensemble is scored raw and with ext-dev class-bias calibration (as in external_calibration.py).
    Same stratified 50/50 external split (random_state 2026); only ext-test is reported. The internal primary test is
    scored with the same probabilities (and the same fitted bias for '+calib').

    python scripts/ensemble.py   -> outputs/ensemble/{per_run,summary,paired}.csv
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "data" / "base_run"; A_P, D_P = ROOT / "data" / "ablation_run" / "preds", ROOT / "data" / "domain_run" / "preds"
OUT = ROOT / "outputs" / "ensemble"; OUT.mkdir(parents=True, exist_ok=True)
K, SEEDS = 4, [1, 2, 3, 4, 5]
PROP = json.load(open(ROOT / "data" / "domain_run" / "results" / "proposed_selection.json"))["proposed"]

prim = pd.read_parquet(BASE / "splits" / "clean_primary.parquet"); ext = pd.read_parquet(BASE / "splits" / "clean_external.parquet")
y_prim = prim["label_id"].to_numpy().astype(np.int64)
def make_split(y, seed):
    idx = np.arange(len(y)); trv, te = train_test_split(idx, test_size=0.20, stratify=y, random_state=seed)
    tr, va = train_test_split(trv, test_size=0.125, stratify=y[trv], random_state=seed); return np.sort(tr), np.sort(va), np.sort(te)
EXT4 = ext["label4_id"].notna().to_numpy(); Y4 = ext.loc[EXT4, "label4_id"].astype(int).to_numpy()
etext = ext.loc[EXT4, "text_clean"].to_numpy()
dev, test = train_test_split(np.arange(len(Y4)), test_size=0.5, stratify=Y4, random_state=2026); dev, test = np.sort(dev), np.sort(test)
SEEN = {s: pd.Series(etext).isin(set(prim["text_clean"].iloc[make_split(y_prim, s)[0]])).to_numpy() for s in SEEDS}

def fit_bias(logp, y):
    def nll(b4):
        z = logp + np.r_[0.0, b4]; z = z - z.max(1, keepdims=True); return float((np.log(np.exp(z).sum(1)) - z[np.arange(len(y)), y]).mean())
    return np.r_[0.0, minimize(nll, np.zeros(K - 1), method="L-BFGS-B").x]

SRC = {"HateRoBERTa V3 (proposed encoder)": (D_P, f"dom__{PROP}"), "HateRoBERTa alone": (D_P, "dom__HateRoBERTa_fine_tuned"),
       "RoBERTa FT": (A_P, "baseline__RoBERTa_fine_tuned"), "Base V1": (A_P, "ft__V1"),
       "TF-IDF+BERT+XGBoost": (A_P, "baseline__TF_IDF_BERT_XGBoost"), "TF-IDF+SVM": (A_P, "baseline__TF_IDF_SVM")}
ENS = {"PROPOSED ensemble: HateRoBERTa V3 + RoBERTa FT": ["HateRoBERTa V3 (proposed encoder)", "RoBERTa FT"],
       "control: RoBERTa FT + XGBoost": ["RoBERTa FT", "TF-IDF+BERT+XGBoost"],
       "control: RoBERTa FT + Base V1": ["RoBERTa FT", "Base V1"],
       "control: HateRoBERTa alone + RoBERTa FT": ["HateRoBERTa alone", "RoBERTa FT"]}

rows = []
for seed in SEEDS:
    P = {}
    for name, (d, stem) in SRC.items():
        a = np.load(d / f"{stem}__s{seed}.npz"); P[name] = (a["ext_proba"][EXT4].astype(np.float64), a["test_proba"].astype(np.float64), a["test_idx"])
    ti = P["RoBERTa FT"][2]
    assert all((v[2] == ti).all() for v in P.values()), "test rows differ between runs"
    for en, members in ENS.items(): P[en] = (np.mean([P[m][0] for m in members], 0), np.mean([P[m][1] for m in members], 0), ti)
    yt = y_prim[ti]
    for name, (pe, pt, _) in P.items():
        le, lt = np.log(np.clip(pe, 1e-9, 1)), np.log(np.clip(pt, 1e-9, 1)); b = fit_bias(le[dev], Y4[dev])
        for pipe, bb in (("raw", 0.0), ("calib", b)):
            qe, qt = (le + bb).argmax(1), (lt + bb).argmax(1); s = SEEN[seed][test]
            rows.append({"model": name, "pipeline": pipe, "seed": seed, "ext_acc": accuracy_score(Y4[test], qe[test]),
                         "ext_macro_f1": f1_score(Y4[test], qe[test], average="macro", labels=list(range(K))),
                         "ext_acc_unseen": float((qe[test][~s] == Y4[test][~s]).mean()),
                         "int_test_acc": accuracy_score(yt, qt), "int_test_macro_f1": f1_score(yt, qt, average="macro")})
R = pd.DataFrame(rows); R.to_csv(OUT / "per_run.csv", index=False)
S = (R.groupby(["model", "pipeline"]).agg(ext_acc=("ext_acc", "mean"), ext_acc_sd=("ext_acc", "std"), ext_macro_f1=("ext_macro_f1", "mean"),
     ext_acc_unseen=("ext_acc_unseen", "mean"), int_test_acc=("int_test_acc", "mean"), int_test_macro_f1=("int_test_macro_f1", "mean"))
     .reset_index().sort_values("ext_acc", ascending=False)); S.to_csv(OUT / "summary.csv", index=False)
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(S.round(4).to_string(index=False))

PNAME = "PROPOSED ensemble: HateRoBERTa V3 + RoBERTa FT"; out = []
for pipe in ("raw", "calib"):
    A = R[(R.model == PNAME) & (R.pipeline == pipe)].set_index("seed")
    for (m, pl), B in R.groupby(["model", "pipeline"]):
        if m == PNAME: continue
        B = B.set_index("seed")
        for met in ("ext_acc", "ext_acc_unseen", "ext_macro_f1", "int_test_acc"):
            dl = (A[met] - B.loc[A.index, met]).to_numpy()
            out.append({"proposed": f"ensemble [{pipe}]", "reference": f"{m} [{pl}]", "metric": met, "mean_diff": dl.mean(),
                        "wins": int((dl > 0).sum()), "t_p": float(stats.ttest_rel(A[met], B.loc[A.index, met]).pvalue) if dl.std() > 0 else np.nan})
O = pd.DataFrame(out); O.to_csv(OUT / "paired.csv", index=False)
with pd.option_context("display.width", 250, "display.max_rows", 200):
    print("\nProposed ensemble minus reference, same pipeline (positive = ensemble better):")
    sm = O[[r.endswith(p[p.index("["):]) for r, p in zip(O.reference, O.proposed)]]
    print(sm[sm.metric.isin(["ext_acc", "int_test_acc"])].round(5).to_string(index=False))
print(f"\nwritten: {OUT}")
