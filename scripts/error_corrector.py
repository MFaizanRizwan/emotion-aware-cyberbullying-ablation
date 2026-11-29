"""Two-stage error-correcting classifier on top of the Kaggle notebook predictions (no GPU, saved outputs only).

Design (all tuning strictly inside ext-dev via 5-fold StratifiedKFold OOF; ext-test is never touched until evaluation):
  * Same external split as scripts/external_calibration.py: 4-class external posts, stratified 50% ext-dev / 50% ext-test
    (random_state 2026).
  * Stage 1 = saved Kaggle predictions (domain_run and ablation_run).
  * Features for Stage 2:
      - Text: TF-IDF word (1-2 gram, max 50k) + char_wb (3-5 gram, max 50k), fitted on ext-dev only.
      - Stage-1 meta: log(p), p, max(p), margin(p1 - p2), entropy, one-hot(pred1).
      - Affective features from base_run: GoEmotions (28-d) + Twitter-RoBERTa sentiment (3-d).
  * Pipelines compared per (track, model, seed):
      1. raw            : Stage-1 Kaggle prediction as-is.
      2. calib          : Ext-dev class-bias calibration (log p + b).
      3. target_only    : LogisticRegression on [TF-IDF, Emo28, Sent3] trained on ext-dev (no Stage-1 features).
      4. err_specialist : Error Detector g(x) -> P(Stage-1 wrong | x); if >= tau, route to Specialist h_err(x)
                          trained exclusively on the ext-dev rows that Stage 1 got wrong.
      5. err_weighted   : Error Detector g(x) -> P(Stage-1 wrong | x); if >= tau, route to h_w(x) trained on ext-dev
                          with 3x sample weight on Stage-1 errors (tau=0.0 means always use Stage-2).

    python scripts/error_corrector.py   -> outputs/error_corrector/{per_run,summary,paired}.csv
"""
import re
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "data" / "base_run"
OUT = ROOT / "outputs" / "error_corrector"
OUT.mkdir(parents=True, exist_ok=True)

K = 4
SEEDS = [1, 2, 3, 4, 5]
MODELS = [
    ("dom", ROOT / "data" / "domain_run" / "preds", "V3"),
    ("dom", ROOT / "data" / "domain_run" / "preds", "V7"),
    ("dom", ROOT / "data" / "domain_run" / "preds", "HateRoBERTa_fine_tuned"),
    ("ft", ROOT / "data" / "ablation_run" / "preds", "V1"),
    ("baseline", ROOT / "data" / "ablation_run" / "preds", "RoBERTa_fine_tuned"),
]

# ---- Data & Splits (identical to external_calibration.py / sentiment_gate.py) ----
prim = pd.read_parquet(BASE / "splits" / "clean_primary.parquet")
ext = pd.read_parquet(BASE / "splits" / "clean_external.parquet")
y_prim = prim["label_id"].to_numpy().astype(np.int64)


def make_split(y, seed):
    idx = np.arange(len(y))
    trv, te = train_test_split(idx, test_size=0.20, stratify=y, random_state=seed)
    tr, va = train_test_split(trv, test_size=0.125, stratify=y[trv], random_state=seed)
    return np.sort(tr), np.sort(va), np.sort(te)


EXT4 = ext["label4_id"].notna().to_numpy()
Y4 = ext.loc[EXT4, "label4_id"].astype(int).to_numpy()
TEXTS = ext.loc[EXT4, "text_clean"].to_numpy()
EMO = np.load(BASE / "features" / "external_emo.npy")[EXT4]
SENT = np.load(BASE / "features" / "external_sent.npy")[EXT4]

pos = np.arange(EXT4.sum())
DEV, TEST = train_test_split(pos, test_size=0.5, stratify=Y4, random_state=2026)
DEV, TEST = np.sort(DEV), np.sort(TEST)
SEEN = {
    s: pd.Series(TEXTS).isin(set(prim["text_clean"].iloc[make_split(y_prim, s)[0]])).to_numpy()
    for s in SEEDS
}

# Precompute TF-IDF on ext-dev (fitted once on ext-dev text only; zero ext-test leakage)
vw_full = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20_000, sublinear_tf=True).fit(TEXTS[DEV])
vc_full = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=20_000, sublinear_tf=True).fit(TEXTS[DEV])
X_TXT_DEV = hstack([vw_full.transform(TEXTS[DEV]), vc_full.transform(TEXTS[DEV])]).tocsr()
X_TXT_TEST = hstack([vw_full.transform(TEXTS[TEST]), vc_full.transform(TEXTS[TEST])]).tocsr()

AFFECT = np.hstack([EMO, SENT])
sc_aff = StandardScaler().fit(AFFECT[DEV])
X_TARGET_DEV = hstack([X_TXT_DEV, csr_matrix(sc_aff.transform(AFFECT[DEV]))]).tocsr()
X_TARGET_TEST = hstack([X_TXT_TEST, csr_matrix(sc_aff.transform(AFFECT[TEST]))]).tocsr()


def fit_bias(logp, y):
    def nll(b4):
        z = logp + np.r_[0.0, b4]
        z = z - z.max(1, keepdims=True)
        return float((np.log(np.exp(z).sum(1)) - z[np.arange(len(y)), y]).mean())

    return np.r_[0.0, minimize(nll, np.zeros(K - 1), method="L-BFGS-B").x]


def stage1_meta(p):
    lp = np.log(np.clip(p, 1e-9, 1.0))
    sp = np.sort(p, axis=1)
    maxp = sp[:, -1:]
    margin = sp[:, -1:] - sp[:, -2:-1]
    ent = -(p * lp).sum(axis=1, keepdims=True)
    oh = np.eye(K)[p.argmax(1)]
    return np.hstack([lp, p, maxp, margin, ent, oh])


def tune_tau(y_true, p1, oof_err_prob, oof_p2, taus):
    best_t, best_acc = taus[0], -1.0
    for t in taus:
        pred = np.where(oof_err_prob >= t, oof_p2, p1)
        acc = accuracy_score(y_true, pred)
        if acc > best_acc:
            best_t, best_acc = float(t), acc
    return best_t


def eval_row(track, model, seed, pipe, pred_test, y_test, pred1_test, seen_test, tau=np.nan, det_auc=np.nan, routed_mask=None):
    routed = float(routed_mask.mean()) if routed_mask is not None else np.nan
    s1_wrong = pred1_test != y_test
    fixed = int((s1_wrong & (pred_test == y_test)).sum())
    broken = int((~s1_wrong & (pred_test != y_test)).sum())
    return {
        "track": track,
        "model": model,
        "seed": seed,
        "pipeline": pipe,
        "ext_acc": float(accuracy_score(y_test, pred_test)),
        "ext_macro_f1": float(f1_score(y_test, pred_test, average="macro", labels=list(range(K)))),
        "ext_acc_unseen": float((pred_test[~seen_test] == y_test[~seen_test]).mean()),
        "tau": tau,
        "det_auc": det_auc,
        "routed_frac": routed,
        "errors_fixed": fixed,
        "correct_broken": broken,
        "net_gain": fixed - broken,
    }


# Target-only control (independent of Stage 1, same for all models)
target_clf = LogisticRegression(C=1.0, max_iter=60, tol=5e-3).fit(X_TARGET_DEV, Y4[DEV])
pred_target_test = target_clf.predict(X_TARGET_TEST)

rows = []
preds_store = {}
y_dev, y_test = Y4[DEV], Y4[TEST]

for track, pdir, model in MODELS:
    for seed in SEEDS:
        npz_path = pdir / f"{track}__{model}__s{seed}.npz"
        if not npz_path.exists():
            continue
        p1_all = np.load(npz_path)["ext_proba"][EXT4].astype(np.float64)
        p1_dev, p1_test = p1_all[DEV], p1_all[TEST]
        pred1_dev, pred1_test = p1_dev.argmax(1), p1_test.argmax(1)
        seen_test = SEEN[seed][TEST]

        # 1. Raw
        rows.append(eval_row(track, model, seed, "raw", pred1_test, y_test, pred1_test, seen_test))
        preds_store[(track, model, seed, "raw")] = pred1_test

        # 2. Calibrated
        logp_dev = np.log(np.clip(p1_dev, 1e-9, 1.0))
        logp_test = np.log(np.clip(p1_test, 1e-9, 1.0))
        b = fit_bias(logp_dev, y_dev)
        pred_calib = (logp_test + b).argmax(1)
        rows.append(eval_row(track, model, seed, "calib", pred_calib, y_test, pred1_test, seen_test))
        preds_store[(track, model, seed, "calib")] = pred_calib

        # 3. Target-only control
        rows.append(eval_row(track, model, seed, "target_only", pred_target_test, y_test, pred1_test, seen_test))
        preds_store[(track, model, seed, "target_only")] = pred_target_test

        # Build Stage-2 features (fit scaler on ext-dev only)
        meta_dev = np.hstack([stage1_meta(p1_dev), AFFECT[DEV]])
        meta_test = np.hstack([stage1_meta(p1_test), AFFECT[TEST]])
        sc = StandardScaler().fit(meta_dev)
        X_dev = hstack([X_TXT_DEV, csr_matrix(sc.transform(meta_dev))]).tocsr()
        X_test = hstack([X_TXT_TEST, csr_matrix(sc.transform(meta_test))]).tocsr()

        # 5-fold OOF inside ext-dev to tune tau without touching ext-test
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof_err_prob = np.zeros(len(DEV))
        oof_spec_pred = np.zeros(len(DEV), dtype=int)
        oof_w_pred = np.zeros(len(DEV), dtype=int)

        y_err_dev = (pred1_dev != y_dev).astype(int)
        for tr_i, va_i in skf.split(DEV, y_dev):
            det_cv = LogisticRegression(C=0.5, solver="liblinear", max_iter=60, tol=5e-3, class_weight="balanced").fit(X_dev[tr_i], y_err_dev[tr_i])
            oof_err_prob[va_i] = det_cv.predict_proba(X_dev[va_i])[:, 1]

            err_tr = y_err_dev[tr_i] == 1
            spec_cv = LogisticRegression(C=1.0, max_iter=60, tol=5e-3).fit(X_dev[tr_i][err_tr], y_dev[tr_i][err_tr])
            oof_spec_pred[va_i] = spec_cv.predict(X_dev[va_i])

            w_tr = np.where(err_tr, 3.0, 1.0)
            w_cv = LogisticRegression(C=1.0, max_iter=60, tol=5e-3).fit(X_dev[tr_i], y_dev[tr_i], sample_weight=w_tr)
            oof_w_pred[va_i] = w_cv.predict(X_dev[va_i])

        tau_spec = tune_tau(y_dev, pred1_dev, oof_err_prob, oof_spec_pred, np.linspace(0.30, 0.90, 25))
        tau_w = tune_tau(y_dev, pred1_dev, oof_err_prob, oof_w_pred, np.r_[0.0, np.linspace(0.25, 0.85, 25)])

        # Fit final Stage-2 models on full ext-dev and evaluate on ext-test
        det_full = LogisticRegression(C=0.5, solver="liblinear", max_iter=60, tol=5e-3, class_weight="balanced").fit(X_dev, y_err_dev)
        err_prob_test = det_full.predict_proba(X_test)[:, 1]
        det_auc = float(roc_auc_score((pred1_test != y_test).astype(int), err_prob_test))

        err_full = y_err_dev == 1
        spec_full = LogisticRegression(C=1.0, max_iter=60, tol=5e-3).fit(X_dev[err_full], y_dev[err_full])
        mask_spec = err_prob_test >= tau_spec
        pred_spec = np.where(mask_spec, spec_full.predict(X_test), pred1_test)
        rows.append(eval_row(track, model, seed, "err_specialist", pred_spec, y_test, pred1_test, seen_test, tau_spec, det_auc, mask_spec))
        preds_store[(track, model, seed, "err_specialist")] = pred_spec

        w_full = np.where(err_full, 3.0, 1.0)
        w_clf_full = LogisticRegression(C=1.0, max_iter=60, tol=5e-3).fit(X_dev, y_dev, sample_weight=w_full)
        mask_w = err_prob_test >= tau_w
        pred_w = np.where(mask_w, w_clf_full.predict(X_test), pred1_test)
        rows.append(eval_row(track, model, seed, "err_weighted", pred_w, y_test, pred1_test, seen_test, tau_w, det_auc, mask_w))
        preds_store[(track, model, seed, "err_weighted")] = pred_w

        print(f"{track}:{model} s{seed} | raw={rows[-5]['ext_acc']:.4f} calib={rows[-4]['ext_acc']:.4f} "
              f"spec={rows[-2]['ext_acc']:.4f} (net+{rows[-2]['net_gain']}) | "
              f"weighted={rows[-1]['ext_acc']:.4f} (net+{rows[-1]['net_gain']})", flush=True)

R = pd.DataFrame(rows)
R.to_csv(OUT / "per_run.csv", index=False)

S = (
    R.groupby(["track", "model", "pipeline"], sort=False)
    .agg(
        n=("seed", "size"),
        ext_acc=("ext_acc", "mean"),
        ext_acc_sd=("ext_acc", "std"),
        ext_macro_f1=("ext_macro_f1", "mean"),
        ext_acc_unseen=("ext_acc_unseen", "mean"),
        det_auc=("det_auc", "mean"),
        routed_frac=("routed_frac", "mean"),
        net_gain=("net_gain", "mean"),
    )
    .reset_index()
    .sort_values(["track", "model", "ext_acc"], ascending=[True, True, False])
)
S.to_csv(OUT / "summary.csv", index=False)

# Paired tests: err_specialist and err_weighted vs (raw, calib, target_only)
paired_rows = []
for track, _, model in MODELS:
    for cand in ("err_specialist", "err_weighted"):
        for ref in ("raw", "calib", "target_only"):
            a_vals = R[(R.track == track) & (R.model == model) & (R.pipeline == cand)].sort_values("seed")["ext_acc"].to_numpy()
            b_vals = R[(R.track == track) & (R.model == model) & (R.pipeline == ref)].sort_values("seed")["ext_acc"].to_numpy()
            if len(a_vals) < 2:
                continue
            d = a_vals - b_vals
            tp = float(stats.ttest_rel(a_vals, b_vals).pvalue) if d.std(ddof=1) > 0 else np.nan
            mc_sig = 0
            for s in SEEDS:
                pa = preds_store.get((track, model, s, cand))
                pb = preds_store.get((track, model, s, ref))
                if pa is None or pb is None:
                    continue
                ca, cb = (pa == y_test), (pb == y_test)
                n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
                if n01 + n10 > 0:
                    pv = float(mcnemar([[0, n01], [n10, 0]], exact=(n01 + n10) < 25, correction=True).pvalue)
                    if pv < 0.05:
                        mc_sig += 1
            paired_rows.append({
                "track": track,
                "model": model,
                "candidate": cand,
                "reference": ref,
                "mean_diff": float(d.mean()),
                "sd_diff": float(d.std(ddof=1)),
                "t_p": tp,
                "mcnemar_n_sig": mc_sig,
            })

P = pd.DataFrame(paired_rows)
ok = P["t_p"].notna()
if ok.any():
    P.loc[ok, "t_p_holm"] = multipletests(P.loc[ok, "t_p"], method="holm")[1]
P.to_csv(OUT / "paired.csv", index=False)

print("\n=== SUMMARY ===")
with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_rows", 100):
    print(S.round(4).to_string(index=False))

