"""Builds the Kaggle notebook `domain_encoder.ipynb`: the emotion-aware hybrid with a hate-speech-pretrained
RoBERTa (facebook/roberta-hate-speech-dynabench-r4-target) as the context encoder, briefly fine-tuned per seed.

Sections 1-7 (data, splits, fine-tuning routine, VAE, residual DNN, variants, IG) are taken unchanged from
kaggle/ablation/build_notebook.py, so the recipe is identical to the finished ablation run. That run's
per-seed results and predictions (same seeds, same splits, same test rows) are attached as input and used
for paired comparisons.

    python kaggle/domain/build_notebook.py      # writes kaggle/domain/ and kaggle/domain_debug/
"""
import importlib.util, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("ablation_builder", HERE.parent / "ablation" / "build_notebook.py")
abl = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(abl)

CELLS = []
def md(s): CELLS.append(("markdown", s.strip("\n")))
def code(s): CELLS.append(("code", s.strip("\n")))

# ---- intro -------------------------------------------------------------------------------------------
md(r"""
# Hate-speech-pretrained encoder for the emotion-aware cyberbullying detector

**Change to the proposed solution.** The finished ablation (`emotion-aware-ablation`) showed that with a fine-tuned
`roberta-base`, every hybrid variant ties the base model: the encoder is the bottleneck, not the features.
Here the context encoder is replaced by **`facebook/roberta-hate-speech-dynabench-r4-target`**: RoBERTa-base already
trained (by its authors) on targeted hate speech (Dynabench rounds 1-4, targets include race, religion and gender),
i.e. on a related task but on **different data**, so no post of our primary or external sets is in its training data.

- It is fine-tuned briefly (at most 3 epochs, best epoch on validation) on each seed's training rows, with the same recipe as the base run (lr 2e-5, batch 32, warm-up 6 %, fp16, T4 x2). The base run used up to 5 epochs, so the new encoder gets *less* training.
- Seeds 1-5 and splits are identical to the ablation run (same function, sanity-checked), so test rows are identical and comparisons are paired.
- Candidates: the fine-tuned classifier alone, V1-V7 and the logistic-regression references on its context vectors. The **proposed model is the candidate with the best mean validation macro-F1**; test and external labels are never used for the choice.
- It is compared with the base model V1 (`roberta-base`), the fine-tuned `roberta-base` classifier, and every baseline of the ablation run: paired t (Holm), TOST (+/- 0.5 points), McNemar per seed, paired bootstrap.
- Every number is computed by this notebook or read from the attached ablation run.

**Why not a model already trained on cyberbullying?** The English cyberbullying checkpoints on Hugging Face are undocumented and were probably trained on the public Kaggle cyberbullying-tweets set, which looks like our external set (an assumption we have not verified). A model that has seen evaluation posts would give inflated, invalid results.

**Run:** GPU T4 x2, Internet on; inputs `reproduce-musembi2026` and `emotion-aware-ablation` (notebook outputs). About 3 h.
""")

# ---- sections 1-7 from the ablation notebook, unchanged ----------------------------------------------
src = abl.CELLS
cut = next(i for i, (k, s) in enumerate(src) if k == "markdown" and s.lstrip().startswith("## 8."))
cfg_i = next(i for i, (k, s) in enumerate(src) if k == "code" and "CFG = dict(" in s)
for i, cell in enumerate(src[1:cut], start=1):
    CELLS.append(cell)
    if i == cfg_i:
        code(r"""
# ---- settings of this notebook (everything else is the ablation run's config) ----
CFG.update(DOMAIN_MODEL="facebook/roberta-hate-speech-dynabench-r4-target", DOMAIN_TAG="HateRoBERTa",
           PREV_RUN="emotion-aware-ablation")
if not DEBUG: CFG["FT_MAX_EPOCHS"] = 3     # brief fine-tuning (base run: 5)
DT = "dom"                                 # track name of this notebook's runs
DOM_HEAD = f"{CFG['DOMAIN_TAG']} (fine-tuned)"
print("domain encoder:", CFG["DOMAIN_MODEL"], "| epochs:", CFG["FT_MAX_EPOCHS"])
""")

# ---- 8. previous run -------------------------------------------------------------------------------
md(r"""
## 8. Results of the finished ablation run (reference models)
The per-seed rows (`runs.jsonl`) and saved test/external probabilities (`preds/`) of `emotion-aware-ablation` are copied in,
so the base model V1, the fine-tuned `roberta-base` and all baselines enter the same statistics with the same test rows.
In DEBUG mode (tiny subsample) those rows do not match, so a 1-epoch `roberta-base` stand-in is run instead, only to exercise the code.
""")
code(r"""
import shutil
if not DEBUG:
    if IS_KAGGLE:
        hits = [p for p in glob.glob("/kaggle/input/**/results/runs.jsonl", recursive=True) if CFG["PREV_RUN"] in p and "debug" not in p]
    else:
        hits = [str(Path(os.environ.get("CB_ROOT", ".")) / "data" / "ablation_run" / "results" / "runs.jsonl")]
    assert hits and Path(hits[0]).exists(), "Attach the output of muhammadfaizanrizwan/emotion-aware-ablation (Add Input -> Notebooks)"
    PREV = Path(hits[0]).parent.parent; print("previous run:", PREV)
    prev_rows = [r for r in read_jsonl(PREV / "results" / "runs.jsonl") if r["track"] in ("ft", "baseline")]
    for r in prev_rows: append_jsonl(r, RUNS_PATH)
    n = 0
    for f in glob.glob(str(PREV / "preds" / "*.npz")):
        if Path(f).name.split("__")[0] in ("ft", "baseline"): shutil.copy(f, WORK / "preds"); n += 1
    print(f"copied {len(prev_rows)} result rows and {n} prediction files")
    # same splits => same test rows (checked again per comparison)
    for s in CFG["SEEDS"]:
        assert np.array_equal(np.load(WORK / "preds" / f"ft__V1__s{s}.npz")["test_idx"], SPLITS[s][2]), f"seed {s}: test rows differ from the ablation run"
    print("test rows identical to the ablation run for all seeds")
else:
    if IS_KAGGLE:   # read-only check that the full run's input is attached and readable (rows are not used in DEBUG)
        hits = [p for p in glob.glob("/kaggle/input/**/results/runs.jsonl", recursive=True) if CFG["PREV_RUN"] in p and "debug" not in p]
        print("previous-run input found:", hits[:1])
        if hits:
            P0 = Path(hits[0]).parent.parent; rows0 = read_jsonl(hits[0]); npz0 = sorted(glob.glob(str(P0 / "preds" / "ft__V1__s*.npz")))
            print(f"  {len(rows0)} rows, tracks {sorted({r['track'] for r in rows0})}, ft V1 preds {len(npz0)}, "
                  f"test rows per seed {len(np.load(npz0[0])['test_idx']) if npz0 else 'n/a'}")
    tok0, ids0_p, ids0_e, pad0 = get_ids(CFG["CTX_MODEL"])
    for seed in CFG["SEEDS"]:
        tr, va, te = SPLITS[seed]
        m0, fh0 = finetune(CFG["CTX_MODEL"], "seqcls", ids0_p, pad0, tr, va, seed, f"debug roberta s{seed}")
        lp, le = predict_logits(m0, ids0_p, pad0), predict_logits(m0, ids0_e, pad0)
        record("baseline", "RoBERTa (fine-tuned)", seed, softmax_np(lp[va]), softmax_np(lp[te]), softmax_np(le), params=count_params(m0))
        run_variants("ft", seed, context_vectors(m0.base_model, ids0_p, pad0), context_vectors(m0.base_model, ids0_e, pad0))
        del m0; free_gpu()
""")

# ---- 9. domain encoder -----------------------------------------------------------------------------
md(r"""
## 9. Hate-speech-pretrained encoder, fine-tuned per seed
For every seed: fine-tune on that seed's training rows (4-class head replaces the 2-class hate head), score the classifier alone,
extract the 768-d context vector (same definition as the base model), run V1-V7 and the logistic-regression references.
""")
code(r"""
tokD, idsD_p, idsD_e, padD = get_ids(CFG["DOMAIN_MODEL"])
for seed in CFG["SEEDS"]:
    tr, va, te = SPLITS[seed]; print(f"\n=== {CFG['DOMAIN_TAG']}, seed {seed}", flush=True)
    with Timer(f"dom_s{seed}_finetune"):
        model, fh = finetune(CFG["DOMAIN_MODEL"], "seqcls", idsD_p, padD, tr, va, seed, f"{CFG['DOMAIN_TAG']} s{seed}")
    append_jsonl({"model": DOM_HEAD, "seed": seed, **fh}, FT_HIST_PATH)
    with Timer(f"dom_s{seed}_extract"):
        lp, le = predict_logits(model, idsD_p, padD), predict_logits(model, idsD_e, padD)
        t1 = time.time(); _ = predict_logits(model, [idsD_p[j] for j in te], padD); sync(); inf = 1e6 * (time.time() - t1) / len(te)
        record(DT, DOM_HEAD, seed, softmax_np(lp[va]), softmax_np(lp[te]), softmax_np(le),
               params=count_params(model), train_seconds=fh["seconds"], infer_ms_per_1000=inf, best_epoch=fh["best_epoch"])
        ctx, ext_ctx = context_vectors(model.base_model, idsD_p, padD), context_vectors(model.base_model, idsD_e, padD)
    with Timer(f"dom_s{seed}_variants"):
        run_variants(DT, seed, ctx, ext_ctx)
    del model, ctx, ext_ctx; free_gpu()

# proposed model: best MEAN VALIDATION macro-F1 over seeds among this notebook's candidates (test never used)
cand = pd.DataFrame([{"model": r["model"], "seed": r["seed"], "f1": r["val"]["macro_f1"]} for r in read_jsonl(RUNS_PATH) if r["track"] == DT])
val_means = cand.groupby("model")["f1"].mean().sort_values(ascending=False)
PROP = val_means.index[0]
save_json({"proposed": PROP, "track": DT, "mean_val_macro_f1": val_means.round(5).to_dict()}, WORK / "results" / "proposed_selection.json")
print("\nMean validation macro-F1:\n" + val_means.round(5).to_string() + f"\n-> proposed (chosen on validation): {DT} {PROP}")
""")

# ---- 10. statistics: reuse the ablation notebook's statistics code up to the V1 comparisons ---------------
stats_cell = next(s for k, s in src if k == "code" and "def paired(" in s)
md(r"""
## 10. Statistics
Same definitions as the ablation notebook (Section 11 there): mean +/- SD and t-CI over seeds; paired t-test on per-seed values,
TOST with margin +/- 0.005 macro-F1, McNemar per seed on identical test rows, paired bootstrap CI on seed 1.
The proposed model is compared with every reference model; Holm correction across those comparisons, per metric.
""")
code(stats_cell.split("sel = json.load")[0].rstrip() + r"""

refs = [("ft", "V1", "Base model V1 (roberta-base + VAE + emotion + sentiment)"),
        ("baseline", "RoBERTa (fine-tuned)", "RoBERTa-base fine-tuned (classifier alone)")]
refs += [("baseline", m, m) for m in RUNS[RUNS.track == "baseline"].model.unique() if m != "RoBERTa (fine-tuned)"]
refs += [(DT, "V1", f"{CFG['DOMAIN_TAG']} + V1 head (same encoder, hybrid features)")] if PROP != "V1" else []
refs += [(DT, DOM_HEAD, f"{CFG['DOMAIN_TAG']} classifier alone")] if PROP != DOM_HEAD else []
VS = []
for metric in ["test_macro_f1", "test_accuracy", "ext4_macro_f1", "ext4_acc_unseen"]:
    block = [{"proposed": f"{DT} {PROP}", "reference": lab, "metric": metric, **paired(DT, PROP, t, m, metric)}
             for t, m, lab in refs if ((RUNS.track == t) & (RUNS.model == m)).any()]
    ok = [i for i, r in enumerate(block) if not np.isnan(r["t_p"])]
    if ok:
        for i, a_ in zip(ok, multipletests([block[i]["t_p"] for i in ok], method="holm")[1]): block[i]["t_p_holm"] = float(a_)
    VS += block
VS = pd.DataFrame(VS); VS.to_csv(WORK / "results" / "proposed_vs_references.csv", index=False)
cols = ["reference", "metric", "n_seeds", "mean_diff", "sd_diff", "t_p", "t_p_holm", "tost_p", "mcnemar_n_sig", "boot_ci_diff_first_seed"]
with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60):
    print(f"Proposed ({DT} {PROP}) minus reference (positive = proposed better):")
    print(VS[[c for c in cols if c in VS]].round(5).to_string(index=False))
""")

# ---- 11. summary ----------------------------------------------------------------------------------
md(r"""
## 11. Summary table
`results/summary_main.csv`. `Params` and `ms/1000` of the hybrid variants exclude the 125 M-parameter encoder (they are measured from the cached
768-d vector), while the transformer classifiers include it; compare those two columns only within one group.
""")
code(r"""
def pick(track, model):
    g = SUMMARY[(SUMMARY.track == track) & (SUMMARY.model == model)]
    return None if g.empty else g.iloc[0]
f4 = lambda m, s=None: "-" if m is None or (isinstance(m, float) and np.isnan(m)) else (f"{m:.4f}" if s is None or np.isnan(s) else f"{m:.4f} +/- {s:.4f}")
rows = [{"Model": "Reported in base paper (Musembi et al. 2026)", "Seeds": "1 split", "Test acc": f4(REPORTED_IN_PAPER["test_accuracy"]),
         "Test macro-F1": f4(REPORTED_IN_PAPER["test_macro_f1"]), "Ext acc": f4(REPORTED_IN_PAPER["ext4_accuracy"]),
         "Ext macro-F1": f4(REPORTED_IN_PAPER["ext4_macro_f1"]), "Ext acc (unseen)": "-"}]
entries = [(DT, PROP, f"Proposed: {CFG['DOMAIN_TAG']} {PROP} (chosen on validation)")]
entries += [(t, m, lab) for t, m, lab in refs]
entries += [(DT, m, f"{CFG['DOMAIN_TAG']} {m}") for m in RUNS[RUNS.track == DT].model.unique() if m != PROP]
seen_tm = set()
for track, model, label in entries:
    if (track, model) in seen_tm: continue      # keep the first (most descriptive) label of each model
    seen_tm.add((track, model)); r = pick(track, model)
    if r is None: continue
    rows.append({"Model": label, "Seeds": int(r["n_seeds"]), "Test acc": f4(r["test_accuracy_mean"], r["test_accuracy_sd"]),
                 "Test macro-F1": f4(r["test_macro_f1_mean"], r["test_macro_f1_sd"]), "Ext acc": f4(r["ext4_accuracy_mean"], r["ext4_accuracy_sd"]),
                 "Ext macro-F1": f4(r["ext4_macro_f1_mean"], r["ext4_macro_f1_sd"]), "Ext acc (unseen)": f4(r["ext4_acc_unseen_mean"])})
MAIN = pd.DataFrame(rows); MAIN.to_csv(WORK / "results" / "summary_main.csv", index=False)
with pd.option_context("display.width", 250, "display.max_colwidth", 70): print(MAIN.to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
show_m = [(DT, PROP, "Proposed"), ("ft", "V1", "Base V1"), ("baseline", "RoBERTa (fine-tuned)", "RoBERTa FT")] + \
         [("baseline", m, m.replace(" (fine-tuned)", "")) for m in RUNS[RUNS.track == "baseline"].model.unique() if m != "RoBERTa (fine-tuned)"]
for a, metric, title in [(ax[0], "test_macro_f1", "Internal test macro-F1"), (ax[1], "ext4_macro_f1", "External (4 classes) macro-F1")]:
    vals = [(lab, pick(t, m)) for t, m, lab in show_m if pick(t, m) is not None]
    a.bar(range(len(vals)), [r[f"{metric}_mean"] for _, r in vals], yerr=[np.nan_to_num(r[f"{metric}_sd"]) for _, r in vals], capsize=3,
          color=["#2e86ab"] + ["#9aa5b1"] * (len(vals) - 1))
    a.set_xticks(range(len(vals))); a.set_xticklabels([l for l, _ in vals], rotation=30, ha="right", fontsize=8); a.set_title(title)
    lo = min(r[f"{metric}_mean"] for _, r in vals); a.set_ylim(max(0, lo - 0.03), min(1, max(r[f"{metric}_mean"] for _, r in vals) + 0.02)); a.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(WORK / "figures" / "proposed_vs_references.png", dpi=150); plt.show(); plt.close(fig)
print("\nRuntime per stage (s):"); [print(f"  {k:<32} {v}") for k, v in TIMINGS.items()]
print("Done.")
""")


# =====================================================================================================
def build():
    flag = 'DEBUG = (not IS_KAGGLE) or os.environ.get("CB_DEBUG") == "1"'
    assert sum(flag in s for _, s in CELLS) == 1
    sources = ["muhammadfaizanrizwan/reproduce-musembi2026", "muhammadfaizanrizwan/emotion-aware-ablation"]
    abl.write_kernel(HERE, CELLS, "muhammadfaizanrizwan/hate-encoder-cyberbullying", "hate-encoder-cyberbullying")
    dbg = [(k, s.replace(flag, "DEBUG = True  # smoke-test kernel") if k == "code" else s) for k, s in CELLS]
    abl.write_kernel(HERE.parent / "domain_debug", dbg, "muhammadfaizanrizwan/hate-encoder-cyberbullying-debug", "hate-encoder-cyberbullying-debug")
    for d in (HERE, HERE.parent / "domain_debug"):
        p = d / "kernel-metadata.json"; meta = json.loads(p.read_text(encoding="utf-8")); meta["kernel_sources"] = sources
        meta["code_file"] = "domain_encoder.ipynb"; (d / "emotion_aware_ablation.ipynb").replace(d / "domain_encoder.ipynb")
        p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (HERE / "debug_run.py").write_text("# AUTO-GENERATED from build_notebook.py - code cells, for a local syntax check / DEBUG run\n"
                                       "import matplotlib; matplotlib.use('Agg')\n\n" +
                                       "\n\n".join(s for k, s in CELLS if k == "code") + "\n", encoding="utf-8")
    print(f"wrote {len(CELLS)} cells")


if __name__ == "__main__":
    build()
