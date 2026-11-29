# 07 Negative results, limitations, future work

## 1. Ideas tried that did not improve results (report them; they strengthen the paper)

| Idea | What was done | Result | Why it failed |
|---|---|---|---|
| Emotion / sentiment / VAE features (the base paper's core) | 5-seed ablation V1–V7 | Equivalent to the plain fine-tuned encoder (TOST p ≤ 0.0002) | A fine-tuned encoder already encodes the affective signal; the VAE bottleneck even hurts a frozen encoder (−4.8 pts) |
| Validation-best hybrid head V6 as the proposal | selected on validation | test 0.9752 = RoBERTa FT 0.9752; external 0.8406 = 0.8406 | Same reason: no new information |
| Unsupervised prior correction (EM, no labels) | base reproduction | external acc 0.8451 → 0.8448 | EM estimated not_cyberbullying = 0.31 vs. the true 0.247, so the shift was only partly recovered without labels |
| Hate encoder alone (no ensemble), raw | 5 seeds | +1.03 pts external, but 3/5 seeds, n.s.; internal −0.24 pts (Holm p = 0.034) | High variance across seeds (SD 0.016) |
| Sentiment gate on predicted not_cyberbullying | τ fitted on ext-dev | never applied (every τ lowers ext-dev accuracy) | Of the flagged posts with negative sentiment ≥ 0.5, only 33 % are bullying (27 % overall), so relabelling breaks 2 posts for every 1 it fixes |
| Ensemble of two general models (RoBERTa FT + V1, or + XGBoost) | control | 0.8516 / 0.8563 vs. 0.8579 for RoBERTa FT alone, calibrated | No diversity in the errors |
| Two-stage reassessment classifier on not_cyberbullying flags | started | stopped (CPU runtime too long); **no result** | Do not report it as a result; at most mention it as future work |

## 2. Limitations (real ones; state them plainly)

**Data**
- Two public Twitter-style datasets only. The external set overlaps the primary training data (18 % of posts);
  unseen-only numbers are reported to control for this.
- The labels of both datasets are noisy, and the four-class scheme drops the `age` and `other_cyberbullying` external
  classes.
- English only.

**Method**
- Calibration needs **labelled target-domain data**: 15,882 ext-dev posts here. Without it, the ensemble is level with
  the baselines (0.8446 vs. 0.8438). The required ext-dev size was not studied.
- Small in-domain cost: internal accuracy 0.9748 vs. 0.9774 for raw RoBERTa FT (−0.26 pts, n.s.).
- The hate encoder was fine-tuned for ≤ 3 epochs against ≤ 5 for roberta-base. This is unequal, though it favours the
  baselines.
- The ensemble weights are fixed at ½; no weighting or stacking was explored.

**Evaluation**
- BERT, DeBERTa-v3 and RoBERTa+BiLSTM have one seed each (compute budget), so they have no significance tests.
- The base paper's reported results (0.9941 internal, 0.9591 external) could not be reproduced. Every comparison is
  against our own faithful re-implementation, and the paper does not claim to beat 0.9941.
- The external error audit lacks human labels, so there is no κ.

**Resources**
- Inference runs two 125 M-parameter encoders (about 250 M parameters, about 1 s per 1,000 posts on 2 × T4), roughly
  twice a single model.
- Free Kaggle GPU quota limited the number of seeds for the expensive baselines.

## 3. Future work (realistic)

1. **Few-shot calibration:** measure how many labelled external posts calibration needs (e.g. 100 / 500 / 2,000), or
   replace it with unsupervised label-shift estimators (BBSE, MLLS) that need no target labels.
2. **Domain-adaptive fine-tuning:** the base reproduction already showed 0.9147 external accuracy with 10,819
   external labels on a locked split. Combine it with the hate encoder and compare all baselines under the same
   protocol.
3. **More diverse ensembles:** add other domain encoders (e.g. HateBERT, twitter-roberta-offensive), and learn the
   weights on ext-dev.
4. **More data:** more datasets (multi-platform, multilingual, e.g. Urdu/Roman-Urdu) and a leave-one-dataset-out
   evaluation.
5. **Efficiency:** distil the ensemble into one model for deployment.
6. **Error audit:** finish the human annotation (κ) to separate label noise from model errors.
