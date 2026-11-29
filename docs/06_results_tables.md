# 06 Results: tables, statistics, metrics, figures (for Sec. 1.8)

All numbers come from saved run outputs; nothing was typed by hand. The CSV behind each table is in
[`tables/`](tables/).

## 1. Metrics and why they were chosen

| Metric | Why it is appropriate |
|---|---|
| **Macro-F1** (primary internal metric) | Four classes with unequal size (50 % not_cyberbullying in primary). Macro-F1 weights every class equally, so a model cannot score well by favouring the majority class. It is also the base paper's headline metric. |
| **Accuracy** | Reported by the base paper, so comparable with it. The external 4-class set is nearly balanced (24.7–25.2 % per class), so accuracy is meaningful there. Accuracy was the user-chosen target for the external evaluation. |
| **External 4-class accuracy / macro-F1** | Measures cross-dataset generalisation: different collection, annotators and class priors. This is the real-world risk the paper addresses. |
| **External accuracy on unseen posts** | 18 % of external posts also occur in the primary training data, and they inflate the external accuracy (0.99 on seen posts). The unseen subset is the true out-of-distribution measure. |
| **Per-class precision / recall / F1** | Shows *where* a model fails, e.g. gender recall. |
| **Macro one-vs-rest ROC-AUC** | Threshold-free check of ranking quality (in the run tables). |
| **Parameters, training time, inference ms per 1,000 posts** | Efficiency and resource analysis, as the assignment requires. |

## 2. Statistical testing

| Test | Use | Why |
|---|---|---|
| Mean ± SD and t-based 95 % CI over 5 seeds | every 5-seed model | captures variance from the data split and the initialisation |
| Paired t-test on per-seed values | proposed vs. each reference | same seeds and splits, so the observations are paired |
| Holm–Bonferroni correction | across comparisons per metric | many comparisons |
| TOST equivalence test (±0.005 macro-F1) | ablation | shows that components are *equivalent*, not just "not significantly different" |
| McNemar's test per seed | ablation, hate-encoder run | paired per-post disagreement on identical test rows |
| Paired bootstrap CI (1,000 resamples, seed 1) | ablation, hate-encoder run | CI of the macro-F1 difference |
| Count of seeds won (out of 5) | proposal | simple robustness indicator |

## 3. Suggested tables for the paper

| Paper table | Content | Source in these notes |
|---|---|---|
| Table I | Literature comparison (15–20 studies from 2025–2026) | **writer's own work, from the previous assignment** |
| Table II | Dataset statistics and splits | [02 §1–3](02_data_and_setup.md) |
| Table III | Hyperparameters of all models | [02 §6](02_data_and_setup.md) |
| Table IV | Base-paper reproduction vs. reported values, including the gap analysis (E1a, E2a, E3) | [03 §1–2](03_base_paper_and_baselines.md) |
| Table V | Baselines and base model, internal and external results (5 seeds) | [03 §3](03_base_paper_and_baselines.md) |
| Table VI | Ablation V1–V7, frozen vs. fine-tuned, with paired / TOST tests | [04 §2](04_emotion_ablation.md) |
| Table VII | **Main result:** proposed vs. all baselines, raw and calibrated, on ext-test, internal | [05 §4](05_proposed_solution.md) |
| Table VIII | Paired tests of the proposal (Δ, seeds won, p, Holm p) | [05 §4](05_proposed_solution.md) |
| Table IX | Per-class results on ext-test | [05 §5](05_proposed_solution.md), `tables/per_class_ext_test.csv` |
| Table X | Control ensembles and negative results (sentiment gate) | [05 §5](05_proposed_solution.md), [07](07_limitations_future_work.md) |
| Table XI | Efficiency (parameters, ms per 1,000 posts, training time) | [05 §6](05_proposed_solution.md), [03 §3](03_base_paper_and_baselines.md) |

## 4. Figures (in [`figures/`](figures/), 300 dpi), with what each shows

| File | Suggested caption content | Key reading |
|---|---|---|
| `fig_external_accuracy.png` | External test accuracy (mean ± SD, 5 seeds) of the baselines, the base model and the proposed pipeline, without and with ext-dev calibration | The proposed ensemble is highest (0.8711). Calibration helps every model, but only the hate encoder and the ensemble move clearly ahead. |
| `fig_per_seed_external.png` | External test accuracy per seed: proposed vs. RoBERTa FT (raw and calibrated) | The proposal wins on every seed; robustness to the split |
| `fig_internal_vs_external.png` | Internal vs. external test accuracy; arrows link each model's raw and calibrated result | Calibration moves models up (external) and slightly left (internal). The proposal is top-right. XGBoost loses internal accuracy when calibrated. |
| `fig_confusion_external.png` | Row-normalised confusion matrices on ext-test (5 seeds pooled): RoBERTa FT raw vs. the proposed pipeline | Gender → not_cyberbullying errors fall from 28 % to 17 % |
| `fig_ablation_variants.png` | Ablation V1–V7: internal and external macro-F1, frozen vs. fine-tuned encoder | All fine-tuned variants are equal. With a frozen encoder, V3 (no VAE) is far better, so the VAE bottleneck hurts. |
| `base_confusion_main.png`, `base_confusion_external.png` | Base-model confusion matrices (seed 42), internal and external | base-paper reproduction |
| `base_finetune_curve.png`, `base_vae_loss.png`, `base_dnn_training.png` | Training curves of the base reproduction | implementation evidence |

**Still to draw:** the framework diagram, Fig. 1 of the methodology. Draw it in TikZ or draw.io from the sketch in
[05 §2](05_proposed_solution.md).

## 5. Robustness and sensitivity (available evidence)

- **Seeds:**
  - 5 different splits;
  - the proposal wins on 5/5 against every 5-seed baseline;
  - its SD is 0.0075, against 0.0164 for HateRoBERTa alone.
- **Unseen-only evaluation:** the gains hold on external posts never seen in training. The proposal scores 0.8460,
  against 0.8293 for RoBERTa FT + calibration and 0.8115 for RoBERTa FT raw.
- **Calibration as a variable:** every model is reported with and without it, so the contribution of each part is
  separable.
- **Encoder choice:**
  - every HateRoBERTa head (V1–V4, V6, V7, LR) beats every roberta-base model after calibration (0.8596–0.8706 vs.
    ≤ 0.8579). V5 is excluded because it does not use the encoder;
  - the effect is not tied to one head.
- **Not done (state as a limitation):**
  - no sensitivity analysis on the ext-dev size used for calibration;
  - no evaluation on a third dataset.

## 6. Interpretation points (for the discussion)

1. **Why the base model fails externally.** It learns the primary dataset's prior (50 % not_cyberbullying) and its
   style. On a balanced external set it over-predicts not_cyberbullying (31 % predicted against 24.7 % true),
   especially for gender bullying, whose wording differs most between the datasets.
2. **Why calibration helps.** Most of the shift is a label (prior) shift. Three bias parameters learned on
   held-out target data correct it, with almost no risk of over-fitting (15,882 dev posts, 3 parameters).
3. **Why the hate-speech encoder helps.** Its pre-training on adversarial, group-targeted hate gives
   representations of abuse that depend less on the surface vocabulary of one dataset. That shows in gender recall.
4. **Why ensembling with roberta-base helps.** The two encoders fail on different seeds and posts, so averaging
   cancels part of the variance. Two similar encoders (roberta-base + V1) gain nothing, which confirms that diversity
   is needed.
5. **Why emotion and sentiment did not help.** A fine-tuned encoder already captures the affective signal. The
   sentiment of a missed bullying post is no different from that of an angry harmless post.
