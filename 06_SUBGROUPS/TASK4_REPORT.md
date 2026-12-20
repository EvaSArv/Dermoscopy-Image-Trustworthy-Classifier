# TASK4_REPORT — Subgroup analysis: does the model perform equally well across patient groups and image sources?

*Owner: Theodosios Kakos · AIDL_B_CS02, Topic 5 · Last updated: 2026-12-17 (training seeds 43 and 44 added, §5.2)*
*Labels: **[FACT]** checked in code/data · **[FINDING]** our experimental result · **[ASSUMPTION]** interpretation, not verified · **[REC]** recommendation*

---

## 1. What we do, in plain words

A classifier can have a good overall score and still miss more melanomas in one group of patients. We check this for the selected model of the project (`d_finetune_aug`, EfficientNet-B0). The detailed analysis uses training seed 42; the same code was rerun on seeds 43 and 44 to check which findings are stable (§5.2). We split its test-set predictions by **age**, **sex**, **anatomical site** and **image source**, and ask two questions:

1. Is performance different between groups, beyond what chance would produce?
2. If yes, is the difference caused by the group itself, or by the fact that the groups contain different diagnoses?

The final analysis uses the **lesion-level split (V2b)**, the honest split used everywhere else in the project. The same code was also run on the **image-level split (V1)**, only for comparison.

## 2. Why it matters

- **Clinically:** a missed melanoma is the most harmful error. An average sensitivity can hide a group where far fewer melanomas are found.
- **For deployment:** a model trained mostly on images from one clinic may behave differently on images from another clinic or device (domain shift).
- **For the course:** the assignment asks for performance by age, sex and site, with confidence intervals and with attention to confounding by class mix, and for a discussion of skin type.

## 3. Design

### 3.1 Data and model [FACT]

| Item | Value |
|---|---|
| Model | `d_finetune_aug` (EfficientNet-B0, fine-tuned, augmentation, class-balanced sampler), seed 42 — the run selected on V2b validation |
| Predictions | `predictions_test.csv` from `05_DATA_LEAKAGE/exports`, V2b and V1. Both runs have identical settings apart from the split (`run_config.json`). |
| Image source | `dataset` field of the HAM10000 metadata (Harvard Dataverse): `vidir_modern`, `vidir_molemax`, `vienna_dias` (Medical University of Vienna) and `rosendahl` (skin cancer practice in Queensland, Australia) |
| V2b test set | 997 images, 745 lesions, 61 melanoma lesions |
| V1 test set | 1,001 images, 981 lesions, 109 melanoma lesions |

### 3.2 Unit of analysis: the lesion [FACT]

Images of the same lesion are not independent. Counting them separately would give lesions with several photos more weight and make confidence intervals too narrow. For every lesion we average the predicted probabilities of its images (soft voting) and take the class with the highest mean:

$$\bar P_k = \frac{1}{n}\sum_{i=1}^{n} P_{i,k}, \qquad \hat y = \arg\max_k \bar P_k$$

All metrics below are computed on one row per lesion. Patient attributes are constant within a lesion. In V2b this was true for every lesion; in V1 one melanoma (HAM_0001726) had images from two devices and was assigned to the device of its first image.

### 3.3 Subgroups and pre-specified rules [FACT]

The rules were written down after counting the group sizes (Step 4) and **before** any per-group metric was computed, and they were applied unchanged to V1 and V2b:

| Variable | Groups analysed | Rule |
|---|---|---|
| Age | <45, 45–59, 60–74, 75+ | <30 and 30–44 merged into <45; unknown age excluded |
| Sex | female, male | unknown excluded |
| Anatomical site | head/neck, trunk, upper extremity, lower extremity, other | acral, genital and unknown merged into "other" |
| Image source | rosendahl, vidir_modern, vidir_molemax, vienna_dias | not merged: the source is what we test |
| All | — | melanoma sensitivity and AUROC are reported and tested only in groups with **≥ 10 melanomas** |

The threshold follows from the standard error of a proportion, SE = √(s(1−s)/n): with s ≈ 0.75 and n = 10 the 95% interval is about ±0.27, already too wide to compare groups.

### 3.4 Metrics and statistics [FACT]

| Question | Method |
|---|---|
| Melanoma sensitivity per group | TP / (TP + FN), 95% Wilson interval |
| Balanced accuracy, melanoma-vs-nevus AUROC per group | 95% CI from 1,000 bootstrap resamples of lesions |
| Is a difference between groups real? | Permutation test: shuffle the group labels 2,000 times; statistic = best minus worst group; p = share of shuffles with a difference at least as large |
| Multiple testing | Holm correction over the 8 tests (4 variables × sensitivity and AUROC) |
| Confounding by class mix | (a) accuracy within each class; (b) logistic regression `correct ~ source` and `correct ~ source + class`, on rosendahl vs vidir_modern and the classes with ≥ 10 lesions in both (bcc, bkl, mel, nv) |
| Sources without melanomas | Melanoma specificity TN / (TN + FP) and share of nevi classified correctly, 95% Wilson interval |

Balanced accuracy is reported but not tested, because it averages over different sets of classes in each group and is the metric most affected by class mix. Random number generators use seed 42, so reruns give identical numbers.

## 4. Results (V2b, seed 42)

This section reports the main run (seed 42). Which of these findings hold for seeds 43 and 44 is shown in §5.2; read the two together.

### 4.1 Overall [FINDING]

| Metric (per lesion) | V2b | V1 (comparison) |
|---|---|---|
| Melanoma sensitivity | **0.721** (44/61) [0.60, 0.82] | 0.798 (87/109) [0.71, 0.86] |
| Balanced accuracy | **0.809** [0.76, 0.86] | 0.839 [0.79, 0.88] |
| AUROC melanoma vs nevus | **0.950** [0.93, 0.97] | 0.957 [0.94, 0.98] |
| Accuracy / majority-class baseline | 0.862 / 0.723 | 0.880 / 0.673 |

Per-lesion values are slightly higher than the per-image values of the training notebook for V2b (balanced accuracy 0.776, AUROC 0.930): averaging the images of a lesion corrects some single poor captures.

The difference between V1 and V2b in sensitivity (0.08 for seed 42) has overlapping intervals. Task 2 (three seeds) finds that the image-level split significantly overestimates balanced accuracy but not melanoma sensitivity. The conclusions below do not depend on this comparison.

**Consistency across photos of the same lesion [FINDING].** In V2b, 196 of 745 lesions have more than one image. In 64 of them (33%) the images of the same lesion received different predicted classes. Of the 57 such lesions where at least one image was classified correctly, the lesion-level average was correct in 35. The prediction therefore depends noticeably on the individual capture.

### 4.2 Sample size [FACT]

With the rules of §3.3, the groups with ≥ 10 melanomas are: ages 45–59 (17), 60–74 (22), 75+ (16); female (27), male (34); trunk (26), upper extremity (12), head/neck (11); rosendahl (23), vidir_modern (33). Insufficient: <45 (6), lower extremity (9), other (3), vienna_dias (5). `vidir_molemax` has **no** melanoma in the V2b test set.

### 4.3 Melanoma sensitivity and AUROC per group [FINDING]

| Variable | Group | Melanomas | Sensitivity [95% Wilson] | AUROC mel vs nv [95% bootstrap] |
|---|---|---|---|---|
| Age | 45–59 | 17 | 0.76 [0.53, 0.90] | 0.97 [0.94, 0.99] |
| | 60–74 | 22 | 0.64 [0.43, 0.80] | 0.92 [0.87, 0.97] |
| | 75+ | 16 | 0.88 [0.64, 0.97] | 0.97 [0.92, 1.00] |
| Sex | female | 27 | 0.70 [0.52, 0.84] | 0.95 [0.91, 0.98] |
| | male | 34 | 0.74 [0.57, 0.85] | 0.95 [0.92, 0.97] |
| Site | head/neck | 11 | 0.73 [0.43, 0.90] | 0.94 [0.84, 1.00] |
| | trunk | 26 | 0.85 [0.67, 0.94] | 0.98 [0.96, 0.99] |
| | upper extremity | 12 | 0.67 [0.39, 0.86] | 0.92 [0.83, 0.98] |
| Image source | **rosendahl** | 23 | **0.48 [0.29, 0.67]** | 0.80 [0.68, 0.90] |
| | **vidir_modern** | 33 | **0.85 [0.69, 0.93]** | 0.90 [0.82, 0.96] |

![Forest plot, V2b](results/v2b/fig_s4_subgroups.png)

*Figure: melanoma sensitivity (left) and AUROC (right) per group with 95% intervals; dashed line = overall value; orange = rosendahl. Axis labels are in Greek, as written by the notebook.*

- Age, sex and site: values overlap widely. Intervals are 27–47 points wide because each group has 11–34 melanomas.
- Image source: the rosendahl interval lies entirely below the overall sensitivity (0.72) and does not overlap with vidir_modern. **12 of the 17 missed melanomas come from rosendahl**, which holds 38% of the melanomas. This large gap is specific to seed 42: on seeds 43 and 44 rosendahl sensitivity is 0.78 (§5.2).
- The AUROC of rosendahl is the same as in V1 (0.79 → 0.80) while its sensitivity is lower (0.60 → 0.48). The model still ranks melanomas above nevi about as well, but gives them probabilities too low to win the argmax. [ASSUMPTION: a calibration problem specific to this source; see §5.3.]
- Balanced accuracy differs between ages 45–59 (0.94) and 60–74 (0.75), but these groups contain 83% and 52% nevi and their AUROC does not differ; this reflects class mix, not age.

### 4.4 Tests [FINDING]

| Variable | Metric | Groups | Difference (best − worst) | p | p_Holm |
|---|---|---|---|---|---|
| Image source | sensitivity | 2 | 0.370 | 0.005 | **0.040** |
| Image source | AUROC | 2 | 0.098 | 0.134 | 0.941 |
| Age | sensitivity | 3 | 0.239 | 0.264 | 1.000 |
| Age | AUROC | 3 | 0.050 | 0.269 | 1.000 |
| Site | sensitivity | 3 | 0.179 | 0.541 | 1.000 |
| Site | AUROC | 3 | 0.055 | 0.285 | 1.000 |
| Sex | sensitivity | 2 | 0.032 | 1.000 | 1.000 |
| Sex | AUROC | 2 | 0.002 | 0.935 | 1.000 |

Only the difference in melanoma sensitivity between image sources survives the Holm correction, and only just (p_Holm = 0.04). For age, sex and site no difference was found; with 11–34 melanomas per group, this does not rule out small differences.

### 4.5 Is the source effect explained by the class mix? [FINDING]

rosendahl contains far fewer nevi (36%) than vidir_modern (54%) and many more actinic keratoses. Within each class, rosendahl is never better:

| Class | rosendahl (n) | vidir_modern (n) |
|---|---|---|
| bcc | 0.75 (16) | 0.94 (17) |
| bkl | 0.81 (36) | 0.83 (23) |
| mel | **0.48 (23)** | **0.85 (33)** |
| nv | 0.60 (53) | 0.72 (96) |

| Logistic regression (297 lesions) | Odds ratio rosendahl [95% CI] | p |
|---|---|---|
| `correct ~ source` | 0.54 [0.32, 0.90] | 0.017 |
| `correct ~ source + class` | **0.45 [0.26, 0.77]** | **0.004** |

Adding the class moves the odds ratio away from 1, not towards it. For lesions of the same class, the odds of a correct prediction on rosendahl images are less than half those on vidir_modern images. The class mix does not explain the difference.

### 4.6 Specificity per source [FINDING]

| Source | Non-melanoma lesions | False melanoma alarms | Specificity [95% Wilson] | Nevi classified as melanoma |
|---|---|---|---|---|
| vidir_molemax | 395 | **0** | **1.000 [0.99, 1.00]** | 0/372 (0%) |
| vienna_dias | 19 | 2 | 0.895 [0.69, 0.97] | 2/18 (11%) |
| rosendahl | 125 | 16 | 0.87 [0.80, 0.92] | 9/53 (17%) |
| vidir_modern | 145 | 26 | 0.82 [0.75, 0.88] | 22/96 (23%) |

- **vidir_molemax:** no false alarm, as in V1 (0/408). The near-perfect score is therefore **not** caused by leakage, which we had suspected after V1. On seeds 43 and 44 there are 7 and 2 false alarms out of 395 (specificity 0.98 and 0.995). [ASSUMPTION] Because this source contains almost only nevi and its images have a distinct colour signature (§6), the model may have learned the source as a cue for "benign" (shortcut learning). This cannot be tested: there is no melanoma from this source in the test set.
- **rosendahl vs vidir_modern:** on seed 42 the model works at different operating points: "reluctant" on rosendahl (sensitivity 0.48, specificity 0.87) and "eager" on vidir_modern (0.85 and 0.82). One decision threshold does not fit both sources.

## 5. Robustness: does the finding depend on the split or on the training seed?

### 5.1 V1 vs V2b (seed 42)

| | V1 (image-level) | V2b (lesion-level) |
|---|---|---|
| Sensitivity rosendahl / vidir_modern | 0.60 / 0.89 | 0.48 / 0.85 |
| AUROC rosendahl / vidir_modern | 0.79 / 0.95 | 0.80 / 0.90 |
| Significant after Holm | source: sensitivity (0.02) and AUROC (0.008) | source: sensitivity (0.04) |
| Odds ratio rosendahl, adjusted for class | 0.29 [0.18, 0.48] | 0.45 [0.26, 0.77] |
| Specificity vidir_molemax | 1.000 (0/408) | 1.000 (0/395) |
| Age, sex, site | no difference | no difference |

### 5.2 Training seeds 42, 43 and 44 [FINDING]

Task 2 showed that seed 42 is the most favourable V2b seed for balanced accuracy (0.776 vs 0.718 and 0.735, per image) but the least favourable for melanoma sensitivity (0.736 vs 0.809 and 0.827). We therefore reran the unchanged notebook on the predictions of seeds 43 and 44, for both splits (`T4_03`–`T4_06`). Everything else (rules, tests, random-number seed of the bootstrap and permutation) is identical. Full table: [`results/seeds_summary.csv`](results/seeds_summary.csv).

| Per lesion | V2b s42 | V2b s43 | V2b s44 | V1 s42 | V1 s43 | V1 s44 |
|---|---|---|---|---|---|---|
| Melanoma sensitivity, all | 0.72 | 0.82 | 0.85 | 0.80 | 0.79 | 0.83 |
| Sensitivity rosendahl | **0.48** (11/23) | 0.78 (18/23) | 0.78 (18/23) | 0.60 (18/30) | 0.67 (20/30) | 0.77 (23/30) |
| Sensitivity vidir_modern | 0.85 (28/33) | 0.85 (28/33) | 0.91 (30/33) | 0.89 (63/71) | 0.83 (59/71) | 0.86 (61/71) |
| p_Holm, sensitivity by source | **0.04** | 1.00 | 1.00 | **0.02** | 0.57 | 1.00 |
| AUROC rosendahl / vidir_modern | 0.80 / 0.90 | 0.78 / 0.90 | 0.76 / 0.91 | 0.79 / 0.95 | 0.84 / 0.93 | 0.80 / 0.92 |
| p_Holm, AUROC by source | 0.94 | 0.30 | 0.16 | **0.008** | 0.21 | 0.12 |
| Odds ratio rosendahl, adjusted for class [95% CI] | **0.45** [0.26, 0.77] | 0.73 [0.44, 1.23] | 0.63 [0.37, 1.07] | **0.29** [0.18, 0.48] | **0.41** [0.26, 0.65] | **0.45** [0.28, 0.72] |
| Smallest p_Holm for age, sex, site | 1.00 | 0.33 | 0.86 | 1.00 | 0.57 | 0.62 |
| False melanoma alarms, vidir_molemax | 0/395 | 7/395 | 2/395 | 0/408 | 0/408 | 0/408 |

**What holds on every run:**
- **Age, sex and anatomical site:** no significant difference in any of the six runs.
- **Image source, direction:** rosendahl has a lower melanoma-vs-nevus AUROC (0.76–0.84 vs 0.90–0.95) and an odds ratio of a correct prediction below 1 after adjusting for class (0.29–0.73) in all six runs.

**What does not hold:**
- **The melanoma sensitivity gap.** The collapse to 0.48 on rosendahl is specific to V2b seed 42. On seeds 43 and 44 rosendahl finds 18 of 23 melanomas (0.78) and the difference from vidir_modern is not significant.
- **Statistical significance on V2b.** On the honest split, the source effect is significant only for seed 42; for seeds 43 and 44 the adjusted odds ratio has a confidence interval that includes 1 (p = 0.24 and 0.09). On V1 it is significant for all three seeds.

**Conclusion of §5:** the image source is the only variable with a consistent effect, but on the lesion-level split it is a **consistent tendency of moderate size, statistically significant in one of three seeds**, not a robust large drop in sensitivity. With 23 rosendahl melanomas in the V2b test set, the analysis has little power to settle it.

### 5.3 Link with calibration (Task 3) [FINDING + ASSUMPTION]

Task 3 ([`04_MODEL_CALIBRATION/calibration_analysis.ipynb`](../04_MODEL_CALIBRATION/calibration_analysis.ipynb), V2b, seed 42) shows that the model over-predicts melanoma overall: the mean P(mel) is 1.5 times the true melanoma share, which it attributes to the class-balanced sampler. Temperature scaling (T = 1.86) improves overall calibration (ECE 0.090 → 0.031) but not the per-class shift (melanoma ECE 0.070 → 0.069).

Per source, the picture differs. In all six runs, true melanomas from rosendahl receive a lower probability of melanoma than those from vidir_modern (median P(mel) 0.48–0.94 vs 0.87–1.00). [ASSUMPTION] Calibration therefore differs by source as well as by class. A single temperature cannot correct either; per-source checks of calibration and thresholds would be needed before deployment at a new clinic.

## 6. Link with the skin-tone (ITA) analysis

The course instructor asked whether skin tone can be estimated from the images. This was done separately in [`01_EDA/011_ITA_SkinTone__Analysis.ipynb`](../01_EDA/011_ITA_SkinTone__Analysis.ipynb) (Theodosios Kakos): the Individual Typology Angle, ITA = arctan((L* − 50) / b*), on the skin around each lesion (CIELAB, Otsu mask), for all 10,015 images.

**Before the model analysis — what ITA showed [FINDING]:**
- 36.7% of the images have b* ≤ 0 (bluish skin under dermoscopy light), where ITA is not interpretable.
- ITA depends mainly on the device. On the same Vienna population the median ITA per lesion is 64° on vidir_molemax and 101° on vidir_modern (rosendahl 87°, vienna_dias 76°); b* differs strongly by source (Kruskal–Wallis H = 3615.7, p < 0.001).
- Of the 200 lesions with ITA ≤ 28° ("tan/dark"), 182 (91%) are from vidir_molemax; on visual inspection they are light skin with a yellow-orange cast.
- Dark skin is absent from HAM10000.

This led to a hypothesis: **the image source leaves a signature in the image that the model can pick up.**

**After the model analysis — what the predictions showed [FINDING]:** the image source is the only variable with a consistent effect on performance (§4.4–§5), and the source that looks "darkest" by ITA (vidir_molemax) is the one where the model almost never raises a false alarm (0–7 of 395 across seeds, §4.6).

**Conclusion.** Both analyses point the same way: in HAM10000, where an image comes from matters more for the model than who the patient is. Fairness across skin tones **cannot be evaluated** with this dataset: ITA here measures the device rather than the skin, and dark skin is not represented. [REC] A skin-type evaluation needs a dataset with documented skin type, such as Fitzpatrick17k (Groh et al., 2021) or DDI (Daneshjou et al., 2022).

## 7. Limitations

1. **One model, three seeds.** The detailed analysis is on seed 42; seeds 43 and 44 were rerun with the same code (§5.2). The large sensitivity gap on rosendahl does not replicate across seeds; only the direction of the source effect does.
2. **Small groups.** The V2b test set has 61 melanomas; intervals are wide and the tests have low power. "No difference found" for age, sex and site does not mean "no difference".
3. **Source = device + clinic + country + population.** In HAM10000 these coincide (rosendahl is a single Australian practice). We cannot say whether the device, the patients or the case mix within a class causes the effect.
4. **vidir_molemax has no melanoma** in the V2b test set, so the model's sensitivity on this source is unknown.
5. **The source effect is not robust in significance on V2b.** It is significant for seed 42 only (sensitivity p_Holm = 0.04; adjusted OR p = 0.004); for seeds 43 and 44 the adjusted OR interval includes 1. Its direction is the same in all six runs.
6. **Skin type** could not be analysed (§6).

## 8. Clinical implication

- On images like those from the rosendahl practice, the model performs consistently worse (lower AUROC in every run); depending on the training seed it misses between 22% and 52% of rosendahl melanomas on the lesion-level split. A model trained mostly on Vienna images **should not be used at another clinic or with another device without local validation**. [REC]
- The lower melanoma probabilities on rosendahl (§5.3) suggest **per-source calibration or threshold selection** before use (link with Task 3, calibration). [REC]
- The model can give different answers for different photos of the same lesion (one lesion in three in V2b). [REC] Aggregating several photos per lesion is safer than relying on a single image.
- More training images from under-represented sources, and an external test set from a new clinic, are the direct next steps. A larger test set per source is also needed to decide whether the source effect on sensitivity is real. [REC]

## 9. Files

See [`README.md`](README.md) for the folder contents, inputs and how to reproduce.

## References

- Tschandl P, Rosendahl C, Kittler H. The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data* 5, 180161 (2018). Dataset: Harvard Dataverse, doi:10.7910/DVN/DBW86T.
- Kinyanjui NM et al. Fairness of classifiers across skin tones in dermatology. *MICCAI* 2020.
- Kalb T et al. Revisiting skin tone fairness in dermatological lesion classification. *MICCAI FAIMI Workshop* 2023.
- Groh M et al. Evaluating deep neural networks trained on clinical images in dermatology with the Fitzpatrick 17k dataset. *CVPR Workshops* 2021.
- Daneshjou R et al. Disparities in dermatology AI performance on a diverse, curated clinical image set. *Science Advances* 8, eabq6147 (2022).
