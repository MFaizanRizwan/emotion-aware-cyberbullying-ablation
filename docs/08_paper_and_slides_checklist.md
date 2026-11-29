# 08 Checklist against the assignment, what is still missing, and a slide plan

## 1. Requirements → status

| Requirement | Status | Where |
|---|---|---|
| A. Base paper reproduced independently (own results, not copied) | ✅ done | [03](03_base_paper_and_baselines.md) |
| B. Baselines of the base paper implemented | ✅ 5 baselines + RoBERTa FT, same splits | [03 §3](03_base_paper_and_baselines.md) |
| C. Proposed solution better than base and baselines, fair conditions | ✅ on external accuracy: 5/5 seeds, all Holm p ≤ 0.01. ⚠ Internally it is equal (−0.26 pts vs. raw RoBERTa, n.s.). State clearly that the improvement is in **cross-dataset accuracy**. | [05](05_proposed_solution.md) |
| "If improvement not achieved, investigate and refine" | ✅ documented chronology (V6 → calibration → hate encoder → gate → ensemble) | [01 §6](01_research_story.md) |
| No manipulation or selective reporting | ✅ pre-declared selection rules, controls, negative results, raw and calibrated both reported | [05 §7](05_proposed_solution.md), [07](07_limitations_future_work.md) |
| Ablation / component analysis | ✅ | [04](04_emotion_ablation.md) |
| Statistical significance | ✅ | [06 §2](06_results_tables.md) |
| Efficiency / resources | ✅ | [05 §6](05_proposed_solution.md) |
| Robustness / sensitivity | ✅ partial (seeds, unseen subset, calibration on/off, encoder heads) | [06 §5](06_results_tables.md) |
| Figures and tables | ✅ 10 figures + CSVs; ❗ the framework diagram must still be drawn | [06 §3–4](06_results_tables.md) |
| Source code organised: base / baseline / proposed | ✅ see the map below | |
| Execution instructions, dependencies, dataset sources | ✅ | [02 §1, §8](02_data_and_setup.md) |

## 2. Still to be done by the writer (cannot come from the code)

1. **Literature review:**
   - 15–20 journal articles from 2025–2026, from the previous assignment;
   - for each: problem, method, data, setup, findings, limitations;
   - a comparison table (Table I).
   - Link it to our gap: most works evaluate in-domain only; few test cross-dataset transfer or domain-pretrained
     encoders.
2. **Verify every reference** against the publisher or DOI, in IEEE style. The references for the method are below.
3. **Framework diagram** (TikZ / draw.io), from [05 §2](05_proposed_solution.md).
4. **Write all prose yourself** in the IEEE conference template on Overleaf:
   - the similarity report must be < 15 %;
   - an AI-detection report is required;
   - do not paste text from these notes; use them as data.
5. **Error-audit κ (optional):** two members label `tables/error_audit_sheet.csv`, or the audit is dropped from the
   paper.
6. **Abstract numbers to use:**
   - external test accuracy 0.8711 (proposal) vs. 0.8438 (RoBERTa FT) and 0.8441 (base model);
   - +1.32 pts over the strongest equally calibrated baseline (5/5 seeds, p = 0.002);
   - gender recall 0.627 → 0.768;
   - internal accuracy 0.9748;
   - the base-paper reproduction reached 0.9786 internal accuracy, against 0.9949 reported.

## 3. References used by the method (IEEE style; verify the details before submission)

[1] N. K. Musembi, C. Gakii, and D. M. Mugo, "Hybrid model for detection of cyberbullying on social media through emotional and sentiment analysis," *Discover Artificial Intelligence*, vol. 6, Art. no. 842, 2026.

[2] B. Vidgen, T. Thrush, Z. Waseem, and D. Kiela, "Learning from the worst: Dynamically generated datasets to improve online hate detection," in *Proc. 59th Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2021, pp. 1667–1682.

[3] Y. Liu *et al.*, "RoBERTa: A robustly optimized BERT pretraining approach," *arXiv:1907.11692*, 2019.

[4] D. Demszky *et al.*, "GoEmotions: A dataset of fine-grained emotions," in *Proc. 58th Annu. Meeting Assoc. Comput. Linguistics (ACL)*, 2020, pp. 4040–4054.

[5] F. Barbieri, J. Camacho-Collados, L. Espinosa-Anke, and L. Neves, "TweetEval: Unified benchmark and comparative evaluation for tweet classification," in *Findings of EMNLP*, 2020, pp. 1644–1650.

[6] M. Saerens, P. Latinne, and C. Decaestecker, "Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure," *Neural Computation*, vol. 14, no. 1, pp. 21–41, 2002.

[7] J. Wang, K. Fu, and C.-T. Lu, "SOSNet: A graph convolutional network approach to fine-grained cyberbullying detection," in *Proc. IEEE Int. Conf. Big Data*, 2020, pp. 1699–1708. (Source of the external dataset `andrewmvd/cyberbullying-classification`; check the dataset page.)

[8] M. Sundararajan, A. Taly, and Q. Yan, "Axiomatic attribution for deep networks," in *Proc. 34th Int. Conf. Mach. Learn. (ICML)*, 2017, pp. 3319–3328. (Integrated Gradients)

[9] D. P. Kingma and M. Welling, "Auto-encoding variational Bayes," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2014.

[10] H. Zhang, M. Cisse, Y. N. Dauphin, and D. Lopez-Paz, "mixup: Beyond empirical risk minimization," in *Proc. ICLR*, 2018.

[11] D. J. Schuirmann, "A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability," *J. Pharmacokinetics and Biopharmaceutics*, vol. 15, no. 6, pp. 657–680, 1987. (TOST)

[12] S. Holm, "A simple sequentially rejective multiple test procedure," *Scandinavian J. Statistics*, vol. 6, no. 2, pp. 65–70, 1979.

[13] Q. McNemar, "Note on the sampling error of the difference between correlated proportions or percentages," *Psychometrika*, vol. 12, no. 2, pp. 153–157, 1947.

[14] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep bidirectional transformers for language understanding," in *Proc. NAACL-HLT*, 2019, pp. 4171–4186.

[15] P. He, J. Gao, and W. Chen, "DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing," in *Proc. ICLR*, 2023.

[16] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD*, 2016, pp. 785–794.

The primary dataset (`momo12341234/cyberbully-detection-dataset`) has no paper of its own. Cite its Kaggle page as an
online source, and use the base paper's description of it.

## 4. Source-code map (for the code submission)

| Category | Code |
|---|---|
| **A. Base paper** | repository `cyberbullying-research`: `notebooks/reproduce_base/` (Kaggle `reproduce-musembi2026`); gap investigation results in `results/investigate_gap/` (Kaggle run `cb-gap-investigation`) |
| **B. Baselines** | this repository: `kaggle/ablation/build_notebook.py`, Section "Baselines" (TF-IDF+SVM, TF-IDF+BERT+XGBoost, BERT, DeBERTa-v3, RoBERTa+BiLSTM, RoBERTa FT) |
| **C. Proposed solution** | `kaggle/domain/build_notebook.py` (hate encoder + heads), `scripts/external_calibration.py`, `scripts/ensemble.py` (final pipeline + controls) |
| Ablation and analysis | `kaggle/ablation/build_notebook.py` (V1–V7, IG, occlusion, audit export), `scripts/sentiment_gate.py`, `scripts/make_paper_figures.py`, `scripts/audit_kappa.py` |
| Not run / no results | `scripts/reassess_not_cb.py` (stopped), `scripts/error_corrector.py` (never run) |

## 5. Slide plan (15 minutes, about 14 slides)

| # | Slide | Time | Content and visual |
|---|---|---|---|
| 1 | Title | 0:30 | title, group, course |
| 2 | Problem and motivation | 1:00 | cyberbullying at scale; models fail on new data (0.98 → 0.84) |
| 3 | Literature highlights | 1:30 | 3–4 trends from the review; most evaluate in-domain only |
| 4 | Base paper | 1:00 | the Musembi et al. pipeline (RoBERTa → VAE + emotion + sentiment → residual DNN); its claims |
| 5 | Reproduction and gap | 1:30 | Table IV: 0.9786 vs. 0.9949; the leakage diagnostic 0.9940; external 0.845 vs. 0.959 |
| 6 | Ablation finding | 1:30 | `fig_ablation_variants.png`: the components add nothing; the encoder is the bottleneck |
| 7 | Research gap and objectives | 0:45 | the external generalisation gap; the objectives |
| 8 | Proposed framework | 1:30 | the framework diagram; three components |
| 9 | Experimental setup | 1:00 | datasets, splits, 5 seeds, T4 × 2, fairness rules |
| 10 | Main results | 1:30 | `fig_external_accuracy.png` + Table VII highlights |
| 11 | Significance and robustness | 1:00 | `fig_per_seed_external.png`; 5/5 seeds, Holm p ≤ 0.01 |
| 12 | Why it works | 1:00 | `fig_confusion_external.png`: gender recall 0.63 → 0.77; controls |
| 13 | What did not work and limitations | 1:00 | sentiment gate, two-encoder control; needs target labels; 2× inference cost |
| 14 | Conclusion and future work | 0:45 | contributions; few-shot calibration, domain adaptation, more datasets |
