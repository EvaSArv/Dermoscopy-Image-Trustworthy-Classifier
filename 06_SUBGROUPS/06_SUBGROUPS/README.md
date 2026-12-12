# 06_SUBGROUPS — Task 4 (Q4): does the model perform equally well across patient subgroups and image sources?

Owner: Theodosios Kakos · AIDL_B_CS02, Topic 5

A model can look good overall and still fail for one group of patients. We take the test-set predictions of the selected model (`d_finetune_aug`, EfficientNet-B0, seed 42) and ask whether its performance differs by **age**, **sex**, **anatomical site** and **image source** (the HAM10000 `dataset` field: acquisition device and clinic). Every lesion is counted once; all rules (group merges, minimum group size, tests) were fixed before any per-group metric was computed.

Full method, results, limitations and clinical interpretation: **[`TASK4_REPORT.md`](TASK4_REPORT.md)**.

## Contents

| Path | What it is |
|---|---|
| `T4_01_Subgroups_V2b.ipynb` | **Final analysis** on the lesion-level split (V2b), executed, with outputs. Text cells in Greek. |
| `T4_02_Subgroups_V1.ipynb` | The same code on the image-level split (V1), for comparison only (V1 leaks). |
| `results/v2b/`, `results/v1/` | Tables written by step 9a of each notebook (`s4_*.csv`) and the forest plot (`fig_s4_subgroups.png`). |
| Skin-tone analysis (ITA), requested by the course instructor — Theodosios Kakos | [`01_EDA/011_ITA_SkinTone__Analysis.ipynb`](../01_EDA/011_ITA_SkinTone__Analysis.ipynb). Its findings are used in §6 of the report. |

Tables in `results/<version>/`:

| File | Content |
|---|---|
| `s4_lesions.csv` | One row per test lesion: mean of the 7 class probabilities over its images, true class, prediction, subgroup labels |
| `s4_sensitivity.csv` | Melanoma sensitivity per subgroup, TP/FN, 95% Wilson CI, sufficient-sample flag (≥10 melanomas) |
| `s4_ba_auroc.csv` | Balanced accuracy and melanoma-vs-nevus AUROC per subgroup, 95% lesion-level bootstrap CI |
| `s4_permutation.csv` | Permutation tests (2,000 shuffles) for 4 variables × 2 metrics, raw and Holm-adjusted p |
| `s4_per_class_device.csv` | Share correct per class, rosendahl vs vidir_modern |
| `s4_logit_device.csv` | Logistic regression `correct ~ device` and `correct ~ device + class`: odds ratio, 95% CI, p |
| `s4_specificity.csv` | Melanoma specificity and nevus accuracy per image source, 95% Wilson CI |

## Inputs (not stored here)

| Input | Where to get it |
|---|---|
| Test predictions of `d_finetune_aug`, seed 42 | `05_DATA_LEAKAGE/exports/results_final_efficientnet_b0_v2b_lesion_grouped.zip` and `…_v1_image_level.zip` → `d_finetune_aug/predictions_test.csv`, saved as `predictions_test_v2b.csv` / `predictions_test_v1.csv` |
| `HAM10000_metadata` with the `dataset` column | Harvard Dataverse, HAM10000 (doi:10.7910/DVN/DBW86T). The Kaggle copy has no `dataset` column. |

## Reproduce

1. Put the two prediction files and `HAM10000_metadata` in a Drive folder `S4/data/` (the notebooks write to `S4/results/` and `S4/figures/`; change `S4` in cell 2 if needed).
2. Run `T4_01_Subgroups_V2b.ipynb` top to bottom (Colab, CPU, about 3 minutes). For V1, run the same code with `PRED_FILE = DATA / "predictions_test_v1.csv"`; nothing else changes.
3. Bootstrap and permutation use `np.random.default_rng(42)`, so a rerun gives identical numbers.

## Main result (V2b, details and caveats in the report)

Test set: 745 lesions, 61 melanomas. Overall melanoma sensitivity 0.721 (44/61), balanced accuracy 0.809, melanoma-vs-nevus AUROC 0.950.

| Image source | rosendahl | vidir_modern | Test |
|---|---|---|---|
| Melanoma sensitivity [95% CI] | **0.48** (11/23) [0.29, 0.67] | **0.85** (28/33) [0.69, 0.93] | difference 0.37, permutation p = 0.005, **p_Holm = 0.04** |
| AUROC melanoma vs nevus [95% CI] | 0.80 [0.68, 0.90] | 0.90 [0.82, 0.96] | p_Holm = 0.94 |
| Odds ratio of a correct prediction, adjusted for class | 0.45 [0.26, 0.77] | reference | p = 0.004 |
| Melanoma specificity | 0.87 | 0.82 | — |

- Age, sex and anatomical site: no difference after Holm correction (all p_Holm = 1.00).
- The image source is the only variable with a significant effect, and it is not explained by the class mix. 12 of the 17 missed melanomas come from rosendahl.
- The same pattern appears on V1 (sensitivity 0.60 vs 0.89, p_Holm = 0.02; AUROC 0.79 vs 0.95, p_Holm = 0.008).

## Notes

- **One training seed.** The analysis uses seed 42 only, as agreed with the team; Task 2 reports the spread over seeds 42–44.
- **Official V1 file.** V1 uses the export in `05_DATA_LEAKAGE/exports` (identical settings to V2b apart from the split). An earlier V1 file from a different run was replaced on 2026-12-12; the V1 numbers above are from the official run.
- File names (`s4_*.csv`, `fig_s4_subgroups.png`) are kept exactly as the notebooks write them, so a rerun reproduces this folder.
