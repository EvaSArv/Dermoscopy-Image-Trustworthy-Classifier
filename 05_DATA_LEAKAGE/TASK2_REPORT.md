# TASK2_REPORT — Data leakage: how much does an image-level split overestimate performance?

*Living document · Owner: Theodoros Vlamis (R·A), with Andreas Zelios (R) · Last updated: 2026-12-14 (revised after an independent review: interval including training seeds, melanoma PPV, wording)*
*Labels: **[FACT]** checked in code/data · **[FINDING]** our experimental result · **[ASSUMPTION]** not yet verified · **[REC]** recommendation*

---

## 1. What we do, in plain words

HAM10000 often has **several photos of the same skin lesion** (1,956 of the 7,470 published lesions have 2–6 images). If we split the dataset **by image**, photos of the same lesion can end up in training and in the test set. The model is then tested partly on lesions it has already seen, and the score looks better than it would be on a new patient. That is **data leakage**.

We measure how big this effect is. We train **the same model with the same settings twice**:

| Arm | Split | What it tells us |
|---|---|---|
| **V1** | image-level (`v1_image_level`): one lesion's images may be in train and test | the score a naive pipeline would report |
| **V2b** | lesion-level (`v2b_lesion_grouped`): every lesion in exactly one set | the honest score |

The training settings are identical; what changes is the split procedure. The difference between the two test scores is therefore the **overestimation that an image-level split produces** (see §6 for what else differs between the two split files).

## 2. Why it matters

- **Methodologically:** Lecture 6 (pp. 52–53) states that performance must be measured on data other than the training data. An image-level split violates this at the level that matters clinically: the lesion (and the patient).
- **Clinically:** a model is used on new lesions. An inflated score would overstate how many melanomas it finds and could lead to unjustified trust.

## 3. Design

1. **Model-free audit of the splits** (no training): share of V1 val/test images whose lesion is also in V1 train, overall and per class; robustness over 100 other random image-level splits; per-class explanation (images per lesion); check that V2b has no shared lesion and that the 18 known duplicate pairs (Abhishek et al., 2025) are not split across sets.
2. **Two training arms** with identical settings (model, preprocessing, augmentation, hyperparameters, seed, early stopping). Each arm uses its own validation set for early stopping — as a team unaware of leakage would; in V1 the validation set leaks too.
3. **Analysis** (test sets): **balanced accuracy is the primary metric.** Secondary: macro-F1, accuracy, melanoma sensitivity/specificity/PPV, mel-vs-nv AUROC, NLL, ECE. 95% CIs by **stratified lesion-level bootstrap**; CI of the V1−V2b difference by bootstrapping both test sets independently; for the main table also a CI that resamples the training seeds.
4. **Supporting analyses (exploratory, not pre-specified):** leaked vs non-leaked images inside the V1 test set; per-class gain vs per-class leak rate; paired comparison (McNemar) on images that happen to be in both test sets; validation-vs-test gap in each arm. No correction for multiple comparisons.

## 4. Status log

| Date | Step | Status |
|---|---|---|
| 2026-11-29 | Notebooks `T2_01_leakage_audit`, `T2_02_leakage_runs`, `T2_03_leakage_analysis` written and tested end-to-end on CPU (debug runs and synthetic predictions) | done; `T2_02` later superseded by notebook 03 |
| 2026-11-29 | Audit run on the **previous** split export (7,470 lesions) | done (results §5.1, superseded) |
| 2026-12-01 | Team merged the 18 duplicate pairs (notebook 02 v3, now on `main`) | done (Eva) |
| 2026-12-05 | `03_Training_EfficientNet` (Eva) supports both arms with identical settings; V1 arm executed (runs a, c, d reported; b report cell not executed) | V1 done · V2b arm: run by Theodoros on 2026-12-06 (see below) |
| 2026-12-06 | Decision: final model = Eva's notebook 03; Theodoros focuses on Task 2 (Task 3 on hold) | done |
| 2026-12-06 | **Step 1:** `T2_01` updated (accepts zip or `splits/` folder; stops if the export is not the final one; expects the 18 pairs merged) and run on the final export (sha256 `49902f35ab31…`) | done (§5.2) |
| 2026-12-06 | V2b arm of notebook 03 run by Theodoros (Colab T4, final zip; runs a–d + majority baseline); export received and **verified**: image sets, lesion ids and labels match the split file; softmax(logits) = saved probabilities; argmax = `pred`; balanced accuracy and NLL recomputed from the predictions equal the notebook's reports (val and test, all runs); `best_val_*` in `run_config.json` equal the validation predictions | done |
| 2026-12-06 | **Model selection on V2b validation** (rule fixed beforehand): d_finetune_aug 0.738 > c_finetune_noaug 0.717 > a_frozen_noaug 0.641 > b_frozen_aug 0.615 → **primary run: `d_finetune_aug`** (margin to c = 0.022, smaller than validation noise ≈ ±0.05; the rule is applied as agreed) | done |
| 2026-12-06 | V1 arm, first attempt: ran on **CPU** after Colab's GPU quota ran out (≈5 h for part of run a; AMP disabled) → resume on GPU failed (empty AMP scaler state). **Discarded** and restarted from scratch, so that both arms are trained the same way | discarded |
| 2026-12-07 | V1 arm of notebook 03 run by Theodoros (Colab T4, same final zip, runs a–d + baseline); export **verified** with the same checks as V2b — all passed | done |
| 2026-12-07 | **Step 2:** `T2_03_leakage_analysis` rewritten for notebook 03's exports (zip or folder), with built-in checks. Verified: (a) synthetic exports with a known inflation of +0.13 in balanced accuracy → recovered (+0.085, 95% CI +0.015 to +0.153; over 200 simulated replicates the estimator averages +0.130); (b) synthetic exports without inflation → CI contains 0 (−0.043 [−0.116, +0.033]); (c) one changed setting (`lr_head` in one V1 run) → the notebook stops; (d) on the real exports, the validation scores in `run_config.json` and the balanced accuracy of notebook 03's reports are reproduced exactly | done |
| 2026-12-07 | **Step 3:** analysis on the real exports (2,000 stratified lesion-level resamples) | done (§5.4) |
| 2026-12-07 | Seed-42 result: balanced-accuracy difference +0.061 with a 95% CI that **included 0** (−0.005 to +0.126). **Decision taken after seeing this:** train two more seeds to measure training randomness (§5.5) | done |
| 2026-12-07 | **Step 4:** two extra training seeds (43, 44) of the primary run `d_finetune_aug` in both arms, Colab T4, results in separate Drive folders. One V1 attempt ran on CPU after a reconnect → stopped, deleted and re-run on T4. All four exports verified: seed as labelled, settings identical to the seed-42 run except `seed`, V1 vs V2b identical except `version`, training histories continuous, files consistent with the split | done |
| 2026-12-07 | **Step 5:** `T2_03` extended to several seeds (seed-averaged main, per-class and leaked/non-leaked analyses; per-seed table; guard against mislabelled seeds, changed settings and ambiguous folders). Verified on synthetic exports with 3 seeds (known +0.130 → +0.125 [+0.076, +0.177]; no effect → −0.002 [−0.052, +0.049]) and on the real exports (per-seed balanced accuracies equal notebook 03's reports exactly) | done (§5.4) |
| 2026-12-07 | **Arms compared setting by setting:** for every run a–d the V1 and V2b `run_config.json` are identical except `version` and the training outcomes (best epoch, epochs run, minutes); all 8 runs on a Tesla T4 | done |
| 2026-12-07 | Task 2 merged into `main` (PR #5) | done |
| after merge | **Independent review** of code, numbers and text by a separate reviewer (an AI agent that had not produced the work): no blocking issue; all numbers reproduced; 7 major and 6 minor points on interpretation and wording | done |
| 2026-12-14 | `T2_03` revised after the review: CI that also resamples the training seeds; melanoma PPV; per-seed ranges of every main metric; CIs in the per-class figure; per-class and leaked/non-leaked analyses labelled exploratory; 5,000 resamples (was 2,000). Executed by Theodoros in Colab; every point estimate identical to the previous run; CI bounds moved by at most 0.006 (Monte Carlo noise) | done |
| 2026-12-14 | Report revised for the review points (§5.4–§7) | done |

## 5. Results so far

### 5.1 Audit on the previous split (7,470 lesions) — superseded, kept for the record
**[FINDING]** (`T2_01`, run 2026-11-29 on the earlier zip)
- V1: **38.1%** of test images and 40.4% of validation images belong to a lesion that is also in V1 train.
- Per class (test): nv 25.8%, mel 75.0%, bkl 60.9%, bcc 53.8%, akiec 40.6%, vasc 50.0%, df 81.8%.
- 100 other random image-level splits with the same sizes: 35.1–41.5% (mean 38.7%) → the leak rate is a property of the dataset, not of one unlucky split.
- Leak rate per class follows the share of the class's images that belong to multi-image lesions (r = 0.87 over 7 classes; indicative only).
- V2b: 0 shared lesions; but 5 of the 18 duplicate pairs were split across sets → fixed by the team on 2026-12-01.

### 5.2 Final split — leakage audit (Step 1, 2026-12-06)

**Input [FACT].** Final preprocessing export (`ham10000_preprocessed_224_crop.zip`, sha256 `49902f35ab31…`): 7,452 lesions after merging the 18 duplicate pairs (24 images relabelled, 0 diagnosis conflicts, 1 sex conflict → `unknown`; notebook 02 on `main`).

**Verification [FACT].** The audit reproduces every number printed by notebook 02: V1 8,012 / 1,002 / 1,001 images, V2b 8,014 / 1,004 / 997 images; V1 test 38.46% and validation 40.52% leaked; 374 of 981 V1 test lesions also in train. The notebook stops if given the previous export (tested: 7,470 lesions, V2b test 999 → rejected). Running it from the zip or from the `splits/` folder gives identical per-image flags.

**Comparability of the two arms [FINDING].** Set sizes differ by at most 4 images (test 1,001 vs 997). The class mix of every set deviates from the whole dataset by at most 0.19 percentage points in both versions. The main difference between the arms is *which* images share a lesion across sets. They are not otherwise identical: each split is one random draw (different test images), and V2b is stratified on lesion size (`size_bin`) in addition to dx, age, sex and site.

**How much leaks [FINDING].**

| | V1 test | V1 validation |
|---|---|---|
| images whose lesion is also in train | **385 / 1,001 = 38.5%** | 406 / 1,002 = 40.5% |
| lesions that are also in train | 38.1% | 40.0% |

Among the 385 leaked test images, 264 have one other image of the same lesion in training, 110 have two, and 11 have three to five.

**Per class (V1 test) [FINDING]**

| class | test images | leaked | % leaked | % of the class's images in multi-image lesions | 100 random image-level splits: mean [2.5–97.5%] |
|---|---|---|---|---|---|
| nv | 670 | 175 | 26.1 | 34.5 | 29.5 [26.8–32.3] |
| mel | 112 | 84 | **75.0** | 79.3 | 69.1 [61.3–77.5] |
| bkl | 110 | 69 | 62.7 | 60.7 | 52.2 [41.8–60.0] |
| bcc | 52 | 28 | 53.8 | 66.0 | 55.9 [38.2–70.6] |
| akiec | 32 | 13 | 40.6 | 53.8 | 46.7 [30.2–65.2] |
| vasc | 14 | 7 | 50.0 | 54.9 | 48.9 [17.7–75.2] |
| df | 11 | 9 | **81.8** | 66.1 | 57.8 [33.3–87.7] |
| **all** | **1,001** | **385** | **38.5** | — | 38.9 [36.4–41.4] (min 35.4, max 41.8) |

- **The leak rate is a property of the dataset, not of one split.** 100 other random image-level splits of the same sizes (stratified by class only) give 35.4–41.8% leaked test images; ours (38.5%) is in the middle.
- **It follows the number of images per lesion.** Across the 7 classes the per-class leak rate correlates with the share of the class's images that belong to multi-image lesions (r = 0.87; 7 points, indicative only). Melanoma has the most multi-image lesions (79% of its images) and three of four melanoma test images are leaked.
- Per class, our split is inside the random-split range for nv, mel, bcc, akiec, vasc and df. For bkl it is slightly above (62.7% vs 97.5th percentile 60.0%, maximum 60.9%). Our split also stratifies by age, sex and site with systematic sampling, which may place images of one lesion next to each other in the dealing order; this is a possible, unverified explanation. The overall rate is unaffected.

**Lesion-level split [FACT].** V2b: 0 lesions shared between any two sets; all 18 duplicate pairs carry one `lesion_id` and none is split across V2b sets (6 pairs are split across sets in V1, which is ordinary image-level leakage, already counted above).

**What this means.** In a naive image-level evaluation, more than a third of the test images — and three quarters of the melanoma test images — show a lesion the model has already seen in training. The classes that matter most clinically (melanoma) and the rarest ones (df) are the most exposed, so per-class results, not only the overall score, are expected to be inflated. Whether and how much the *model's* score is inflated is measured in Step 3.

**Files.** `T2_audit_summary.json`, `T2_leak_flags_v1.csv` (one row per V1 val/test image: `image_id, lesion_id, dx, split, n_train_images_same_lesion, leaked`), `T2_fig_leak_per_class.png`, `T2_fig_leak_random_splits.png`, `T2_fig_leak_vs_images_per_lesion.png`.

### 5.3 First indications from the team's hyperparameter studies — descriptive only
**[FINDING, Eva, `Archive/ESA` PDF reports]** In study 03.1 (five imbalance corrections), every run scored **+0.04 to +0.06 higher validation balanced accuracy on V1 than on V2b** (V1 0.783–0.807 vs V2b 0.726–0.766). These are validation sets of different composition and one seed each, so this is an indication, not the Task 2 result.

### 5.4 Main result — the selected model, V1 vs V2b, mean of 3 training seeds (Steps 3–5, 2026-12-07)

**Setup [FACT].** Notebook 03 (team's final pipeline), run `d_finetune_aug` (EfficientNet-B0 fine-tuned, augmentation, balanced sampler), chosen on **V2b validation** with seed 42 by the rule fixed beforehand (0.738 vs 0.717 for the next run, `c_finetune_noaug`; this margin is within validation noise, so d and c are practically tied and the rule decided). Each arm trained with seeds 42, 43, 44 with identical training settings (only the split file and, across seeds, the seed differ); all 14 runs on a Colab Tesla T4. Test sets: V1 1,001 images (38.5% leaked), V2b 997 images (0% leaked). 95% CIs: stratified lesion-level bootstrap, 5,000 resamples, all seeds scored on the same resamples and averaged within each resample; the CI of the difference from independent resamples of the two test sets. These CIs describe **test-set sampling**. A second CI for the difference (last column) also resamples the three training seeds in each resample; with 3 seeds it is only a rough estimate of training randomness.

**Canonical runs [FACT].** The numbers here come from the exports in `exports/` (the runs executed by Theodoros). For V1, seed 42, run d this gives balanced accuracy 0.838; the copy of notebook 03 on `main` shows 0.826 for the same run and settings, from a separate execution (same best epoch, 24 of 39; GPU training is not bit-for-bit reproducible). Tasks 3 and 4 use the same exports, so the project should quote the export values.

**[FINDING] Test set, run d, mean of 3 seeds**

| metric | V1 image-level | V2b lesion-level | V1 − V2b [95% CI, test sampling] | 95% CI incl. training seeds |
|---|---|---|---|---|
| **balanced accuracy (primary)** | 0.824 [0.785, 0.861] | 0.743 [0.698, 0.790] | **+0.081 [+0.019, +0.139]** | **[+0.010, +0.152]** |
| *secondary:* macro-F1 | 0.813 [0.777, 0.844] | 0.705 [0.659, 0.747] | +0.108 [+0.053, +0.164] | [+0.044, +0.172] |
| accuracy | 0.869 [0.851, 0.887] | 0.788 [0.763, 0.814] | +0.081 [+0.050, +0.113] | [+0.042, +0.120] |
| melanoma sensitivity | 0.804 [0.741, 0.862] | 0.791 [0.713, 0.862] | +0.013 [−0.085, +0.111] | [−0.099, +0.130] |
| melanoma specificity | 0.940 [0.926, 0.953] | 0.864 [0.840, 0.887] | +0.076 [+0.050, +0.105] | [+0.031, +0.121] |
| melanoma PPV (precision) | 0.631 [0.578, 0.689] | 0.425 [0.369, 0.487] | +0.206 [+0.126, +0.288] | [+0.095, +0.312] |
| AUROC mel vs nv | 0.964 [0.950, 0.976] | 0.935 [0.908, 0.958] | +0.029 [+0.002, +0.059] | [+0.001, +0.060] |
| ECE (lower = better) | 0.076 [0.064, 0.093] | 0.103 [0.086, 0.127] | −0.027 [−0.054, −0.003] | [−0.059, +0.002] |
| NLL (lower = better) | 0.538 [0.449, 0.637] | 0.649 [0.557, 0.745] | −0.110 [−0.244, +0.025] | [−0.270, +0.066] |
| mean confidence | 0.941 [0.935, 0.947] | 0.889 [0.880, 0.898] | +0.053 [+0.042, +0.063] | [+0.038, +0.069] |

**[FINDING] Per training seed (run d)**

| seed | balanced accuracy V1 | V2b | V1 − V2b [95% CI, test sampling] | AUROC mel vs nv, V1 − V2b | melanoma sensitivity, V1 − V2b | melanoma PPV, V1 / V2b |
|---|---|---|---|---|---|---|
| 42 | 0.838 | 0.776 | +0.061 [−0.004, +0.124] | +0.041 | +0.049 | 0.672 / 0.491 |
| 43 | 0.818 | 0.718 | +0.100 [+0.018, +0.180] | +0.028 | −0.014 | 0.636 / 0.384 |
| 44 | 0.818 | 0.735 | +0.083 [+0.007, +0.153] | +0.019 | +0.003 | 0.585 / 0.401 |
| **mean (SD)** | **0.824** | **0.743** | **+0.081 (SD 0.019)** | +0.029 | +0.013 | 0.631 / 0.425 |

Ranges over the three seeds for every main metric: `results/analysis/T2_table_seed_ranges.csv`.

**Reading it.**
- **The image-level split overestimates balanced accuracy by about 8 percentage points** (0.824 vs 0.743; +0.081, 95% CI +0.019 to +0.139 for test sampling, +0.010 to +0.152 when training-seed variation is included). The overestimation is positive for every seed (+0.061 to +0.100). With seed 42 alone its CI just included zero (§5.5). Most of the seed-to-seed spread comes from the honest arm (V2b 0.718–0.776; V1 0.818–0.838): the lesion-level estimate is the less stable one, so a single training run understates the uncertainty of the honest number.
- **Secondary metrics:** overall accuracy, macro-F1, melanoma specificity, melanoma PPV and mel-vs-nv AUROC are also higher in V1, with CIs that exclude zero (also when the seeds are included). They are computed on the same test sets and support the primary result rather than add independent evidence.
- **Melanoma sensitivity is *not* inflated on average** (+0.013, CI −0.085 to +0.111; per seed +0.049, −0.014, +0.003). The inflation of the melanoma decision shows up as fewer false melanoma alarms: specificity 0.940 vs 0.864, and PPV 0.63 vs 0.43 (of the images called melanoma, about 6 in 10 are melanomas in V1, about 4 in 10 in V2b).
- **Confidence and calibration: no claim.** The V1 models are more confident (+0.053) and their ECE is lower in each seed (0.072–0.083 vs 0.090–0.116). But the CI including training seeds crosses zero (−0.059 to +0.002), the NLL difference is not significant, and inside the V1 test set the leaked images are *less* confident than the non-leaked ones (0.914 vs 0.958) with a similar ECE (0.082 vs 0.078). So we do not attribute a calibration difference to leakage. Calibration of the final model is analysed in Task 3 (`04_MODEL_CALIBRATION`).

**[FINDING] All four runs, seed 42 (balanced accuracy, test; descriptive)**

| run | V1 | V2b | V1 − V2b [95% CI] |
|---|---|---|---|
| a frozen, no aug | 0.724 | 0.667 | +0.057 [−0.021, +0.137] |
| b frozen, aug | 0.735 | 0.663 | +0.073 [−0.003, +0.153] |
| c fine-tune, no aug | 0.796 | 0.692 | +0.104 [+0.029, +0.180] |
| d fine-tune, aug (selected) | 0.838 | 0.776 | +0.061 [−0.004, +0.124] |

Same sign in all four runs. The runs share the two test sets and one seed, and their intervals overlap, so we do not claim that fine-tuning gains more from leakage than a frozen backbone.

**[FINDING, exploratory] Per class (run d, sensitivity, mean of 3 seeds) — inflation does not follow the class's leak rate**

| class | V1 test (leaked %) | sens V1 | sens V2b | Δ [95% CI] |
|---|---|---|---|---|
| nv | 670 (26%) | 0.901 | 0.817 | +0.084 [+0.048, +0.122] |
| mel | 112 (75%) | 0.804 | 0.791 | +0.013 [−0.085, +0.111] |
| bkl | 110 (63%) | 0.815 | 0.719 | +0.096 [−0.003, +0.192] |
| bcc | 52 (54%) | 0.853 | 0.792 | +0.060 [−0.073, +0.202] |
| akiec | 32 (41%) | 0.646 | 0.374 | +0.272 [+0.042, +0.469] |
| vasc | 14 (50%) | 0.905 | 0.952 | −0.048 [−0.190, +0.106] |
| df | 11 (82%) | 0.848 | 0.758 | +0.091 [−0.152, +0.310] |

We expected the classes that leak most (df, mel, bkl) to gain most. Across the 7 classes the gain is not related to the leak rate (r = −0.28; 7 points). Only nv and akiec have CIs that exclude zero (seven comparisons, no correction for multiplicity, so one such result could be chance); the rare classes have 11–33 test images and intervals of ±0.15–0.25. Conclusion: **per-class inflation cannot be resolved with this sample size**; the overestimation is clear only in the pooled metrics. Note that nv, the least-leaking class, is inflated: the V1 model is a different model (selected on a leaky validation set and trained longer: run d stopped after 35–40 vs 23–25 epochs), so its gains are not confined to the leaked images.

**[FINDING, exploratory] Inside the V1 test set: leaked (385) vs non-leaked (616) images, V1 models, mean of 3 seeds**
- Balanced accuracy **0.868 [0.821, 0.909] on leaked vs 0.746 [0.664, 0.825] on non-leaked images; difference +0.122 [+0.031, +0.216]**. The non-leaked images score about the same as the honest V2b test set (0.743).
- Sensitivity, leaked vs non-leaked: mel 0.845 (84) vs 0.679 (28); bkl 0.850 vs 0.756; bcc 0.917 vs 0.778; akiec 0.846 (13) vs 0.509 (19); nv the opposite, 0.823 vs 0.929.
- Caution: leaked and non-leaked images are different kinds of lesions (multi-image vs single-image lesions; overall accuracy is *higher* on non-leaked images because they are mostly easy nevi), so the comparison is confounded. It is consistent with the main result: on the lesions it has seen, the V1 model does much better on the clinically important classes.

**[FINDING] Paired check on the 91 images that are in both test sets**

| seed | 42 leaked in V1: only V1 / only V2b correct (p) | 49 not leaked (control): only V1 / only V2b correct (p) |
|---|---|---|
| 42 | 7 / 1 (p = 0.070) | 4 / 1 (p = 0.375) |
| 43 | 10 / 2 (p = 0.039) | 3 / 3 (p = 1.000) |
| 44 | 9 / 0 (p = 0.004) | 3 / 1 (p = 0.625) |

On the same images, the V1-trained model wins more discordant pairs on images whose lesion it has seen, in every seed (7/1, 10/2, 9/0), and not on the control images (4/1, 3/3, 3/1). This is the most direct evidence that the advantage comes from having seen the lesion. Caveats: the groups are small; the three seeds are scored on the **same 42 leaked images**, so the per-seed results are not independent and are not summed or combined; and the control group has a different class mix (non-leaked images are mostly nevi), so it is not a perfect control.

**[FINDING] Training length.** In all 6 paired comparisons (4 runs at seed 42, run d at seeds 43 and 44) the V1 model was selected later than the V2b model (run d: epochs 24/20/25 vs 8/10/8). The leaky V1 validation set keeps improving while the model memorises lesions it shares with training, so early stopping lets it train longer; the training-loss curves of the two arms coincide. Hence the measured overestimation is the **total effect of a naive pipeline** — a leaky test set *and* a model selected on a leaky validation set — and this design does not separate the two.

### 5.5 Seed 42 alone (first analysis) and the order of the analysis
The first analysis used seed 42 only and gave a balanced-accuracy difference of +0.061 [−0.004, +0.124] (5,000 resamples; originally [−0.005, +0.126] with 2,000): positive, but the CI included zero. **After seeing this result** we trained seeds 43 and 44 of the same run in both arms. Adding data after an inconclusive result can bias a study toward a positive finding (optional stopping), so both results are reported: the seed-42 analysis (`T2_table_main_seed42_only.csv`) and the 3-seed analysis (§5.4), with the interval that includes training-seed variation. The reason for the extra seeds was that one training run cannot show training randomness; in hindsight seed 42 gave the highest V2b score of the three (0.776 vs 0.718 and 0.735), and the three per-seed differences (+0.061, +0.100, +0.083) are all positive.

## 6. Limitations (so far)

- **Three training seeds per arm** for the primary run (one seed for runs a–c). The main CI covers test-set sampling; the second CI also resamples the seeds, but three seeds cannot estimate training randomness precisely (difference per seed +0.061 to +0.100, SD 0.019).
- **One split per arm.** Each split file is a single random draw, and V2b is also stratified on lesion size. The comparison therefore measures the image-level vs lesion-level *procedure* as applied once; part of the difference could come from the particular draws. Repeating the comparison over several splits (e.g. grouped cross-validation) would address this; it was not done (each repetition needs new training runs in both arms, ≈15–20 min per run on a T4, plus new split files).
- **Order of the analysis:** the extra seeds were added after the seed-42 CI included zero (§5.5). Both analyses are reported.
- Many secondary metrics, per-class results and subgroup comparisons are reported without correction for multiple comparisons; only balanced accuracy is primary.
- The two arms have different test sets (1,001 vs 997 images); the difference is therefore estimated with independent bootstraps, which is conservative.
- The leaked vs non-leaked comparison inside V1 is confounded: leaked images come from multi-image lesions (more mel/bkl, more follow-up), so it supports but does not replace the V1−V2b comparison.
- Per-class effects cannot be resolved (11–33 test images in five of seven classes).
- The design measures the total effect of a naive pipeline (leaky test + leaky model selection) and cannot apportion it between the two.
- The test set of each arm had already been seen by the team in notebook 03 (V1 by Eva; V2b in the hyperparameter studies 03.1/03.2, before the final settings were fixed). No decision in this analysis was taken on test results; the primary run was chosen on V2b validation. If the earlier look at the V2b test set influenced the choice of settings, it would favour V2b, i.e. make the measured overestimation smaller, not larger.
- One V2b run (seed 42, all four runs) was trained in a Colab session whose results were kept locally; its weights (`best.pt`) are lost, its export (predictions with logits, configs, histories) is complete and verified.
- Duplicates beyond the 18 published pairs may exist and are not detected.

## 7. Clinical implication

A team that split HAM10000 by image instead of by lesion would report, for this model, a balanced accuracy of about 0.82 and a melanoma-vs-nevus AUROC of 0.96. On lesions the model has never seen, the honest figures are about 0.74 (0.72–0.78 across training seeds) and 0.94. The naive evaluation would also report fewer false melanoma alarms than there are: melanoma specificity 0.94 vs 0.86 (per seed 0.93–0.95 vs 0.84–0.91), i.e. about 6 instead of 14 false alarms per 100 non-melanoma images. Put differently, of the images the model calls melanoma, about 6 in 10 are melanomas in the naive evaluation (PPV 0.59–0.67 across seeds) but only about 4 in 10 on new lesions (PPV 0.38–0.49). Melanoma sensitivity is not inflated: on new lesions the model misses about one melanoma in five (sensitivity 0.79, 95% CI 0.71–0.86; per seed 0.74–0.83).

These figures are **per image, averaged over three training runs, on HAM10000 test sets**. They show the size of the bias, not the performance to expect in a clinic: PPV in particular depends on how common melanoma is (11% of these test images), and the dataset comes from two sites (Vienna and Queensland). Because more than a third of an image-level test set — and three quarters of its melanomas — are lesions already seen in training, image-level results on HAM10000 should not be compared with, or presented as, performance on new patients.

## 8. Open decisions

1. ~~Which pipeline is final?~~ **[DECISION 2026-12-06]** Eva's notebook 03 (final split; both arms with identical settings). Consequence: `T2_02_leakage_runs` is superseded; the runs are notebook 03 with `VERSION` = V1 and V2b.
2. ~~Which run(s) of notebook 03 are compared?~~ **[DECISION 2026-12-06, applied 2026-12-07]** Primary: the run selected on V2b validation (`d_finetune_aug`). All four runs reported as descriptive.
3. ~~Extra seeds~~ **[DONE 2026-12-07]** seeds 43 and 44 of run d in both arms (≈15–20 min per run on a T4).
4. **Repeated splits (grouped cross-validation)** to cover split-to-split variation — **[REC] not done; reported as a limitation (§6). To confirm with the team.**
