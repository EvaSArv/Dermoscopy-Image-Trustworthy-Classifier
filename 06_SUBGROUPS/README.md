# 06_SUBGROUPS — Task 4 (Q4): does the model perform equally well across patient subgroups and image sources?

Owner: Theodosios Kakos · AIDL_B_CS02, Topic 5

A model can look good overall and still fail for one group of patients. We take the test-set predictions of the selected model (`d_finetune_aug`, EfficientNet-B0; main run seed 42, rerun on seeds 43 and 44) and ask whether its performance differs by **age**, **sex**, **anatomical site** and **image source** (the HAM10000 `dataset` field: acquisition device and clinic). Every lesion is counted once; all rules (group merges, minimum group size, tests) were fixed before any per-group metric was computed.

Full method, results, limitations and clinical interpretation: **[`TASK4_REPORT.md`](TASK4_REPORT.md)**.

## Contents

| Path | What it is |
|---|---|
| `T4_01_Subgroups_V2b.ipynb` | **Final analysis** on the lesion-level split (V2b), executed, with outputs. Text cells in Greek. |
| `T4_02_Subgroups_V1.ipynb` | The same code on the image-level split (V1), for comparison only (V1 leaks). |
| `T4_03`–`T4_06_Subgroups_*_seed43/44.ipynb` | The same code on training seeds 43 and 44 (V2b and V1), executed, with a short conclusion per run. |
| `results/v2b/`, `results/v1/` | Seed 42: tables written by step 9a (`s4_*.csv`) and the forest plot (`fig_s4_subgroups.png`). |
| `results/v2b-s43/`, `v2b-s44/`, `v1-s43/`, `v1-s44/` | The same outputs for seeds 43 and 44. |
| `results/seeds_summary.csv` | Key numbers of all six runs side by side (source effect, age/sex/site tests, molemax false alarms). |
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
| Test predictions of `d_finetune_aug` | `05_DATA_LEAKAGE/exports/results_final_efficientnet_b0_v2b_lesion_grouped.zip` and `…_v1_image_level.zip` (seed 42), `…_seed43.zip`, `…_seed44.zip` → `d_finetune_aug/predictions_test.csv`, saved as `predictions_test_v2b.csv`, `predictions_test_v1.csv`, `predictions_test_v2b-s43.csv`, `predictions_test_v1-s44.csv`, … The part after the last `_` names the results folder. |
| `HAM10000_metadata` with the `dataset` column | Harvard Dataverse, HAM10000 (doi:10.7910/DVN/DBW86T). The Kaggle copy has no `dataset` column. |

## Reproduce

1. Put the two prediction files and `HAM10000_metadata` in a Drive folder `S4/data/` (the notebooks write to `S4/results/` and `S4/figures/`; change `S4` in cell 2 if needed).
2. Run `T4_01_Subgroups_V2b.ipynb` top to bottom (Colab, CPU, about 3 minutes). For V1, run the same code with `PRED_FILE = DATA / "predictions_test_v1.csv"`; nothing else changes.
3. Bootstrap and permutation use `np.random.default_rng(42)`, so a rerun gives identical numbers.

## Main result (details and caveats in the report)

**Patient characteristics.** Age, sex and anatomical site: no significant difference after Holm correction, in any of the six runs (2 splits × 3 training seeds).

**Image source.** rosendahl (Queensland practice) does consistently worse than vidir_modern (Vienna), but on the honest split the effect is significant for seed 42 only:

| V2b, per lesion | seed 42 | seed 43 | seed 44 |
|---|---|---|---|
| Melanoma sensitivity rosendahl / vidir_modern | **0.48** / 0.85 (p_Holm 0.04) | 0.78 / 0.85 (1.00) | 0.78 / 0.91 (1.00) |
| AUROC melanoma vs nevus, rosendahl / vidir_modern | 0.80 / 0.90 | 0.78 / 0.90 | 0.76 / 0.91 |
| Odds ratio of a correct prediction, adjusted for class [95% CI] | **0.45** [0.26, 0.77] | 0.73 [0.44, 1.23] | 0.63 [0.37, 1.07] |

- On V1 the adjusted odds ratio is significant for all three seeds (0.29–0.45).
- The large melanoma-sensitivity drop on rosendahl (0.48) is specific to seed 42; the lower AUROC and an odds ratio below 1 are seen in every run.
- vidir_molemax: 0, 7 and 2 false melanoma alarms out of 395 non-melanoma lesions (V2b seeds 42, 43, 44).

## Notes

- **Training seeds.** Seed 42 is analysed in full (`T4_01`, `T4_02`); seeds 43 and 44 rerun the same code (`T4_03`–`T4_06`, added 2026-12-17). Those four notebooks were executed outside Colab with the same files, so their Drive-mount cell has no output.
- **Official V1 file.** V1 uses the export in `05_DATA_LEAKAGE/exports` (identical settings to V2b apart from the split). An earlier V1 file from a different run was replaced on 2026-12-12; the V1 numbers above are from the official run.
- File names (`s4_*.csv`, `fig_s4_subgroups.png`) are kept exactly as the notebooks write them, so a rerun reproduces this folder.
