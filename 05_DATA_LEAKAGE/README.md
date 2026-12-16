# 05_DATA_LEAKAGE — Task 2: how much does an image-level split overestimate performance?

Owner: Theodoros Vlamis (R·A) · with Andreas Zelios (R) · AIDL_B_CS02, Topic 5

HAM10000 often has several images of the same lesion. If the data are split **by image**, images of one lesion can land in training and in test, and the model is partly tested on lesions it has already seen. We measure the effect by training the **same pipeline with identical training settings** (notebook `03_MODEL_TRAINING/03_Training_EfficientNet.ipynb`) on two split files and comparing the test results. The split files differ in the unit of the split; each is also one random draw, and V2b is additionally stratified on lesion size.

| Arm | Split file | Unit of the split |
|---|---|---|
| V1 | `splits/v1_image_level.csv` | image (leaky) |
| V2b | `splits/v2b_lesion_grouped.csv` | lesion (honest, used everywhere else in the project) |

Full method, results, limitations and clinical interpretation: **[`TASK2_REPORT.md`](TASK2_REPORT.md)**.

## Contents

| Path | What it is | Needs |
|---|---|---|
| `T2_01_leakage_audit.ipynb` | Model-free audit of the split files: leaked share overall and per class, 100 random image-level splits, images per lesion, duplicate pairs. Stops if given the old (pre-merge) export. | final preprocessing zip (or its `splits/` folder); CPU, ~1 min |
| `T2_03_leakage_analysis.ipynb` | V1 vs V2b with 95% CIs (stratified lesion-level bootstrap, 5,000 resamples) and the CI of the difference, averaged over training seeds, plus a CI that also resamples the seeds; per-seed table and ranges (incl. melanoma PPV); all four runs (seed 42); per class and leaked vs non-leaked images inside V1 (exploratory); paired check on images in both test sets; training length. Stops if the arms differ in any training setting, if a seed is mislabelled, or if a folder holds more than one copy of a run. | split files + the exports of notebook 03 (four runs, seed 42) + the seed exports of the selected run; CPU, ~2 min |
| `exports/` | Export zips of notebook 03 (predictions with logits, `run_config.json`, `history.csv`, reports; no weights): four runs with seed 42 per split, and run d with seeds 43 and 44 per split. **These are the canonical runs of the project** (also read by `04_MODEL_CALIBRATION` and `06_SUBGROUPS`): do not rename or replace them | — |
| `results/` | Tables (`.csv`), figures (`.png`) and summaries (`.json`) written by T2.01 and T2.03 | — |

## Reproduce

1. Run `02_PREPROCESS/02_Preprocessing_and_Splits.ipynb` (or use its export). The final export has **7,452 lesions** and a V2b test set of **997** images; the old export (7,470 lesions) has the same file name.
2. Run notebook 03 with `VERSION = "v2b_lesion_grouped"` and with `VERSION = "v1_image_level"`, nothing else changed (all four runs, seed 42). For the extra seeds, run only `d_finetune_aug` with `SEED = 43` and `44` and `RESULTS_ROOT = DRIVE_PROJECT / f"results_final_efficientnet_seed{SEED}"`, so that no finished run is skipped or overwritten. All 14 runs here: Colab, Tesla T4.
3. Run `T2_01`, then `T2_03`, with the paths in their *Settings* cell.

## Main result (details and caveats in the report)

Selected run `d_finetune_aug` (chosen on V2b validation), test set, mean of 3 training seeds:

| | V1 image-level | V2b lesion-level | V1 − V2b [95% CI, test sampling] | 95% CI incl. training seeds |
|---|---|---|---|---|
| balanced accuracy (primary) | 0.824 | 0.743 | **+0.081 [+0.019, +0.139]** | [+0.010, +0.152] |
| AUROC melanoma vs nevus | 0.964 | 0.935 | +0.029 [+0.002, +0.059] | [+0.001, +0.060] |
| melanoma specificity | 0.940 | 0.864 | +0.076 [+0.050, +0.105] | [+0.031, +0.121] |
| melanoma PPV | 0.631 | 0.425 | +0.206 [+0.126, +0.288] | [+0.095, +0.312] |
| melanoma sensitivity | 0.804 | 0.791 | +0.013 [−0.085, +0.111] | [−0.099, +0.130] |

38.5% of V1 test images (75% of melanomas) belong to a lesion that is also in V1 training. The balanced-accuracy overestimation is positive for every seed (+0.061, +0.100, +0.083) and every run. Only balanced accuracy is primary; the other rows are secondary. Per image, on HAM10000 test sets; one split per arm. The extra seeds were added after the seed-42 CI included zero; both analyses are in the report.
