# 01 Research story: problem, gap, objectives, contributions, chronology

## 1. Base paper

N. K. Musembi, C. Gakii, and D. M. Mugo, "Hybrid model for detection of cyberbullying on social media through
emotional and sentiment analysis," *Discover Artificial Intelligence*, vol. 6, Art. no. 842, 2026.

**Their method:**
1. A RoBERTa context vector (768-d) is compressed by a VAE to 64-d.
2. It is joined with 28 GoEmotions emotion probabilities and 1 sentiment polarity value, giving a 93-d vector.
3. A residual DNN (Mixup, label smoothing) classifies 4 classes: not_cyberbullying, ethnicity, gender, religion.

**Their claims:**

| Claim | Reported value |
|---|---|
| Test accuracy / macro-F1 | 0.9949 / 0.9941 |
| 5-fold CV accuracy | 0.9946 ± 0.0003 |
| External 4-class accuracy / macro-F1 | 0.9591 / 0.9412 |
| Effect of removing emotions | macro-F1 falls to about 0.965 |

## 2. Problem statement (facts to build it from)

- Cyberbullying classifiers report near-perfect in-domain scores, but they are deployed on posts from other
  platforms, periods and annotators.
- In our honest reproduction, the base model scores about 0.977 internal accuracy but only about 0.844 on a second,
  independently collected dataset (5-seed mean 0.8412 for V1). On external posts never seen in training, it scores
  0.81.
- Most external errors are bullying posts predicted as `not_cyberbullying`, above all **gender** bullying (recall
  0.63).
- The problem therefore is the **cross-dataset generalisation** of emotion-aware hybrid cyberbullying detectors.

## 3. Research gap (supported by our own experiments)

1. **The base paper's headline numbers are not reproducible honestly.** With the paper's pipeline, our best
   leakage-free result is 0.9788 accuracy. Fine-tuning RoBERTa on all rows, including the test rows, gives 0.9940,
   which matches the paper's 0.9949. That match is consistent with leakage, though it does not prove it
   (see [03](03_base_paper_and_baselines.md)).
2. **The paper's emotion contribution does not hold.** Removing the emotions changes macro-F1 by −0.0004 in a single
   run (0.9767 → 0.9762). Over 5 seeds the change (V7 vs. V1) is −0.00006 with the fine-tuned encoder and −0.0021
   with the frozen encoder, and neither is significant. The paper reports a drop of about 0.03. The VAE and sentiment features
   are likewise neutral once the encoder is fine-tuned (see [04](04_emotion_ablation.md)).
3. **External generalisation is the real weakness, and the paper does not address it.** The paper's 0.9591
   external accuracy could not be reproduced by any configuration, leaky or not; the best is about 0.845.
4. **Gap in the literature to verify in the review:** the published hybrid models we compared against tune and
   report on one dataset. Domain-pretrained encoders, such as hate-speech-trained transformers, and simple
   target-domain prior correction are rarely evaluated together for cyberbullying transfer.

## 4. Research objectives (suggested wording basis)

1. Reproduce the base paper independently and quantify the gap to its reported results.
2. Measure the true contribution of each component of the base model (VAE, emotion, sentiment) with a multi-seed
   ablation and statistical tests.
3. Re-implement the base paper's baselines under identical splits and training budgets.
4. Design a method that improves external (cross-dataset) accuracy without hurting in-domain accuracy materially, and
   validate it fairly against all baselines.

## 5. Contributions (pick 3–5)

1. An independent, fully reproducible re-implementation of the base model and five baselines. It uses 5 seeds,
   identical splits, and publicly runnable Kaggle notebooks.
2. A leakage diagnostic and gap analysis that explains most of the difference to the reported results: fine-tuning
   explains about 76 % of it, and the rest is consistent with test leakage.
3. A 5-seed component ablation (V1–V7, frozen vs. fine-tuned encoder) showing that the emotion, sentiment and VAE
   components add no measurable value on top of a fine-tuned encoder. TOST tests confirm equivalence within
   ±0.005 macro-F1.
4. A proposed pipeline for cross-dataset generalisation: a hate-speech-pretrained encoder, an ensemble with a
   general encoder, and external class-prior calibration. It raises external accuracy to 0.8711, +1.32 points over
   the best equally treated baseline on all 5 seeds (p = 0.002). Control experiments attribute the gain to the
   hate-speech encoder.
5. Negative results that are useful to others:
   - a sentiment-based correction gate gives no gain;
   - ensembling two general encoders gives no gain;
   - hybrid heads on a fine-tuned encoder add nothing.

## 6. Chronology of what was tried (use for the methodology and discussion)

| # | Experiment | Outcome | Kept? |
|---|---|---|---|
| 1 | Base paper with a **frozen** RoBERTa (as the initial spec read the paper) | Test acc 0.9287, macro-F1 0.9164: far below the paper | Reported as the faithful-but-frozen variant |
| 2 | **Gap investigation:** fine-tune RoBERTa on training rows; VAE input variants; leakage diagnostic | Fine-tuned: 0.9788 / 0.9771. Leaky diagnostic: 0.9940 / 0.9930, matching the paper | Fine-tuned pipeline became the base implementation |
| 3 | **Final base reproduction** (seed 42): 5-fold CV, no-emotion ablation, external evaluation, IG, prior-correction and domain-adaptation extensions | Test 0.9786 / 0.9767; CV 0.9764 ± 0.0018; external 0.8451; no-emotion 0.9762 | Yes, as the base-paper result |
| 4 | **Emotion ablation**, 5 seeds × (frozen, fine-tuned) × V1–V7 + LR heads, plus all baselines | All fine-tuned variants tie (0.975). The frozen track shows that a VAE bottleneck hurts (V3 raw 768-d beats V1 by 4.8 pts). V6 was selected on validation. | Yes, as the ablation chapter |
| 5 | First proposal: **V6** (best validation variant) | Ties with V1 and RoBERTa FT, so it does not beat the baselines and **fails the requirement** | Reported as a finding; motivated the change of approach |
| 6 | **External class-bias calibration** on all ablation models (ext-dev / ext-test split) | Raises every model by about 1 pt; V6 still below RoBERTa FT | Became part of the final pipeline, applied equally to all models |
| 7 | **Two-stage reassessment** of `not_cyberbullying` predictions (logistic regression on embeddings / TF-IDF, trained on ext-dev) | Stopped before finishing (too slow on CPU); **no results** | Not reported as a result; mention only as not completed |
| 8 | **Hate-speech-pretrained encoder** (`facebook/roberta-hate-speech-dynabench-r4-target`), 5 seeds, all V-heads | V3 chosen on validation. External acc 0.8509 vs. 0.8406 (RoBERTa FT): +1.03 pts, but only 3/5 seeds and not significant. Internal −0.24 pts | Yes, as a component |
| 9 | Calibration over both runs | Every HateRoBERTa variant ranks above every baseline after calibration | Yes |
| 10 | **Sentiment gate:** relabel predicted `not_cyberbullying` posts with high negative sentiment; τ fitted on ext-dev | No threshold helps on ext-dev, so the gate is never applied. Negative posts among the missed ones are only 31–33 % bullying | Reported as a negative result |
| 11 | **Ensemble** HateRoBERTa V3 + RoBERTa FT (equal weights) + calibration, with three control ensembles | 0.8711 external acc, 5/5 seeds over every baseline | **Final proposed solution** |

`scripts/error_corrector.py` is also in the repository: a two-stage error-correction design. It was **not run**, and
no result in these notes comes from it.

## 7. Rules that were applied throughout (state them in the paper)

- **Validation-only selection.** Every choice was made on validation data: epochs, variant, proposed head,
  calibration bias and gate threshold. The validation data is primary validation, or ext-dev for the external
  post-processing. The internal test set and ext-test were never used for a choice.
- **Selection rule fixed in advance.** The proposed head was chosen by a rule written before the run (best mean
  validation macro-F1). Better-scoring variants found later, such as HateRoBERTa V7 and V2 externally, or the
  HateRoBERTa-alone ensemble, were **not** swapped in.
- **Equal treatment.** Every baseline gets the same post-processing (calibration) as the proposed model, and the
  results are also reported without calibration.
- **Everything is reported,** including negative and non-significant outcomes.
