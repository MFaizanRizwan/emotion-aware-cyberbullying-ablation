"""Two-stage 'reassess the not_cyberbullying flags' cascade on top of the fine-tuned RoBERTa (no GPU, saved outputs only).

Design, fixed before any result was seen:
  * Same external split as scripts/external_calibration.py: 4-class external posts, stratified 50 % ext-dev / 50 % ext-test
    (random_state 2026). Only ext-dev labels are used for fitting; only ext-test is reported.
  * Stage 1 = fine-tuned RoBERTa (baseline__RoBERTa_fine_tuned, per seed). A post is 'flagged' if stage 1 predicts
    not_cyberbullying.
  * PROPOSED (RoBERTa+Reassess): stage 2 = multinomial logistic regression on [standardised 768-d RoBERTa embedding of the
    same seed's fine-tuned encoder, stage-1 log-probabilities], trained on the flagged ext-dev posts. C is picked from
    {0.01, 0.1, 1} by 5-fold stratified CV inside that ext-dev subset (accuracy). Stage 2 relabels flagged posts only;
    every other post keeps its stage-1 label.
  * Controls (so the gain can be attributed honestly):
      - every model with ext-dev class-bias calibration (same as external_calibration.py);
      - the SAME cascade idea applied to every other model, with model-agnostic features [TF-IDF 1-2 gram, that model's
        log-probabilities] (also applied to RoBERTa, for a like-for-like comparison);
      - target-only classifiers trained on all ext-dev posts (RoBERTa embedding LR; TF-IDF LR), i.e. 'just use the ext-dev
        labels' without a cascade.
  * The internal primary test set is also scored with the proposed cascade (stage 2 applied to its flagged test posts),
    so any damage to in-domain accuracy is visible.

    python scripts/reassess_not_cb.py   -> outputs/reassess_not_cb/{per_run,summary,paired}.csv
"""
import re, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from scipy.sparse import hstack, csr_matrix
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
BASE, RUN = ROOT / "data" / "base_run" / "splits", ROOT / "data" / "ablation_run"
OUT = ROOT / "outputs" / "reassess_not_cb"; OUT.mkdir(parents=True, exist_ok=True)
K, SEEDS, CS = 4, [1, 2, 3, 4, 5], [0.01, 0.1, 1.0]

prim = pd.read_parquet(BASE / "clean_primary.parquet"); ext = pd.read_parquet(BASE / "clean_external.parquet")
y_prim = prim["label_id"].to_numpy().astype(np.int64)
def make_split(y, seed):
    idx = np.arange(len(y)); trv, te = train_test_split(idx, test_size=0.20, stratify=y, random_state=seed)
    tr, va = train_test_split(trv, test_size=0.125, stratify=y[trv], random_state=seed); return np.sort(tr), np.sort(va), np.sort(te)
EXT4 = ext["label4_id"].notna().to_numpy(); Y4 = ext.loc[EXT4, "label4_id"].astype(int).to_numpy()
etext = ext.loc[EXT4, "text_clean"].to_numpy()
dev, test = train_test_split(np.arange(len(Y4)), test_size=0.5, stratify=Y4, random_state=2026); dev, test = np.sort(dev), np.sort(test)
SEEN = {s: pd.Series(etext).isin(set(prim["text_clean"].iloc[make_split(y_prim, s)[0]])).to_numpy() for s in SEEDS}
tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000, sublinear_tf=True).fit(etext[dev])  # unsupervised fit on ext-dev text
T_ext = tfidf.transform(etext)

def fit_bias(logp, y):
    def nll(b4):
        z = logp + np.r_[0.0, b4]; z = z - z.max(1, keepdims=True); return float((np.log(np.exp(z).sum(1)) - z[np.arange(len(y)), y]).mean())
    return np.r_[0.0, minimize(nll, np.zeros(K - 1), method="L-BFGS-B").x]

def fit_lr(X, y, seed):
    if len(np.unique(y)) < 2: return None
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    best = max(CS, key=lambda c: cross_val_score(LogisticRegression(C=c, max_iter=2000), X, y, cv=cv, scoring="accuracy").mean())
    return LogisticRegression(C=best, max_iter=2000).fit(X, y), best

def reassess(pred, X, seed, X_other=None):
    """Train stage 2 on flagged ext-dev posts, relabel flagged posts of ext (and optionally another matrix)."""
    flag = pred == 0; trn = dev[flag[dev]]
    clf, c = fit_lr(X[trn], Y4[trn], seed); out = pred.copy(); f = np.where(flag)[0]
    out[f] = clf.predict(X[f]); return out, clf, c

def score(pred, seed):
    p, y, s = pred[test], Y4[test], SEEN[seed][test]
    return {"acc": accuracy_score(y, p), "macro_f1": f1_score(y, p, average="macro", labels=list(range(K)), zero_division=0),
            "acc_unseen": float((p[~s] == y[~s]).mean()), "not_cb_share": float((p == 0).mean())}

rows = []; add = lambda name, seed, pred, **kw: rows.append({"model": name, "seed": seed, **score(pred, seed), **kw})
files = {}
for f in sorted((RUN / "preds").glob("*.npz")):
    m = re.match(r"(.+?)__(.+)__s(\d+)\.npz$", f.name)
    if m and m.group(1) != "frozen" and (m.group(1) == "baseline" or m.group(2) in ("V1", "V6")):
        files[(f"{m.group(1)} {m.group(2)}", int(m.group(3)))] = f

for (name, seed), f in sorted(files.items(), key=lambda kv: (kv[0][1], kv[0][0])):
    d = np.load(f); logp = np.log(np.clip(d["ext_proba"][EXT4].astype(np.float64), 1e-9, 1)); pred = logp.argmax(1)
    add(name, seed, pred, kind="raw")
    add(name + " +calib", seed, (logp + fit_bias(logp[dev], Y4[dev])).argmax(1), kind="calibrated")
    Xg = hstack([T_ext, csr_matrix(logp)]).tocsr()
    add(name + " +reassess(tfidf)", seed, reassess(pred, Xg, seed)[0], kind="cascade_generic")
    print(f"s{seed} {name} done", flush=True)

for seed in SEEDS:
    d = np.load(RUN / "preds" / f"baseline__RoBERTa_fine_tuned__s{seed}.npz")
    logp = np.log(np.clip(d["ext_proba"][EXT4].astype(np.float64), 1e-9, 1)); pred = logp.argmax(1)
    E = np.load(RUN / "features" / f"external_ctx_ft_s{seed}.npy")[EXT4].astype(np.float32)
    sc = StandardScaler().fit(E[dev]); X = np.hstack([sc.transform(E), logp])
    out, clf, c = reassess(pred, X, seed)
    # internal primary test, same stage-2 model, no refit
    tp = np.log(np.clip(d["test_proba"].astype(np.float64), 1e-9, 1)); ti = d["test_idx"]; yt = y_prim[ti]
    Ep = np.load(RUN / "features" / f"primary_ctx_ft_s{seed}.npy")[ti].astype(np.float32); Xp = np.hstack([sc.transform(Ep), tp])
    pp = tp.argmax(1); pc = pp.copy(); fl = np.where(pp == 0)[0]; pc[fl] = clf.predict(Xp[fl])
    add("PROPOSED RoBERTa+Reassess(emb)", seed, out, kind="proposed", C=c,
        int_test_acc=accuracy_score(yt, pc), int_test_macro_f1=f1_score(yt, pc, average="macro"),
        int_test_acc_stage1=accuracy_score(yt, pp), int_test_macro_f1_stage1=f1_score(yt, pp, average="macro"))
    # target-only controls (all ext-dev posts, no cascade)
    clf_t, _ = fit_lr(X[dev][:, :768], Y4[dev], seed); add("target-only LR(emb, ext-dev)", seed, clf_t.predict(X[:, :768]), kind="target_only")
    clf_w, _ = fit_lr(T_ext[dev], Y4[dev], seed); add("target-only LR(tfidf, ext-dev)", seed, clf_w.predict(T_ext), kind="target_only")
    print(f"s{seed} proposed + target-only done (C={c})", flush=True)

R = pd.DataFrame(rows); R.to_csv(OUT / "per_run.csv", index=False)
S = (R.groupby(["model", "kind"]).agg(n_seeds=("seed", "size"), acc=("acc", "mean"), acc_sd=("acc", "std"), macro_f1=("macro_f1", "mean"),
                                       acc_unseen=("acc_unseen", "mean"), not_cb_share=("not_cb_share", "mean")).reset_index()
     .sort_values("acc", ascending=False)); S.to_csv(OUT / "summary.csv", index=False)
print(f"\ntrue not_cb share in ext-test: {(Y4[test] == 0).mean():.3f}")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(S.round(4).to_string(index=False))
    pr = R[R.kind == "proposed"]
    print("\ninternal primary test, proposed cascade vs stage 1 (mean over seeds):")
    print(pr[["int_test_acc_stage1", "int_test_acc", "int_test_macro_f1_stage1", "int_test_macro_f1"]].mean().round(5).to_string())

P = []; A = R[R.kind == "proposed"].set_index("seed")
for ref in R.model.unique():
    if ref.startswith("PROPOSED"): continue
    B = R[R.model == ref].set_index("seed"); c = sorted(set(A.index) & set(B.index))
    for met in ("acc", "acc_unseen", "macro_f1"):
        dlt = (A.loc[c, met] - B.loc[c, met]).to_numpy()
        p = float(stats.ttest_rel(A.loc[c, met], B.loc[c, met]).pvalue) if len(c) > 1 and dlt.std() > 0 else np.nan
        P.append({"reference": ref, "metric": met, "n_seeds": len(c), "mean_diff": dlt.mean(), "min_diff": dlt.min(), "t_p": p})
P = pd.DataFrame(P); P.to_csv(OUT / "paired.csv", index=False)
with pd.option_context("display.width", 250):
    print("\nPROPOSED minus reference, ext-test accuracy (positive = proposed better):")
    print(P[P.metric == "acc"].sort_values("mean_diff").round(5).to_string(index=False))
print(f"\nwritten: {OUT}")
