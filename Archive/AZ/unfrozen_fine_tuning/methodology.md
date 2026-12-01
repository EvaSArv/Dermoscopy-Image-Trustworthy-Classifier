# Methodology — Full fine-tuning (all layers unfrozen) of EfficientNet-B0 on HAM10000 (lesion-level split)

**Scope.** All 43 training runs of §5–§8 (v1: 11, v2: 23, v3: 9) are **fully unfrozen**: `freeze = "full"`, every
parameter is trained (4,016,515 of 4,016,515), as recorded in each run's `hparams` and `trainable_params` in the results
JSONs. A second approach with the **backbone frozen and only the new head trained** is described in §10
(notebooks `03v4_frozen_backbone_head_only.ipynb` and `04v3_calibration_frozen.ipynb`). It is clearly worse
(≈ −0.11 balanced accuracy), so the reported test benchmarks remain those of the fully unfrozen `rs_08` model.

Source notebooks: `02_Preprocessing_and_Splits_v1.ipynb` (data, splits, class weights) and
`03_finetune_efficientnet_b0_lesion_level.ipynb` (training, hyperparameter comparison, test evaluation).
Result files: `runs/results_full_ft_v2b_lesion_grouped.json`, `runs/val_comparison_full_ft_v2b_lesion_grouped.csv`,
`runs/summary_effb0_full_ft_v2b_lesion_grouped_imb_balanced.json`, `runs/predictions_effb0_full_ft_v2b_lesion_grouped_imb_balanced.csv`.
Version 2 (§7): `03v2_finetune_efficientnet_b0_lesion_level.ipynb` → `runs_v2/`.
Augmentation check (§8): `03v3_augmentation_check.ipynb` → `runs_v3/results_full_ft_v2b_lesion_grouped.json`,
`runs_v3/aug_check_v2b_lesion_grouped.csv`, `runs_v3/aug_check_bootstrap_v2b_lesion_grouped.csv`.
Calibration of the final model `rs_08` (§9): `04v2_calibration_selective_prediction.ipynb` →
`runs_v2/calibration_effb0_full_ft_v2_v2b_lesion_grouped_rs_08.json`,
`runs_v2/predictions_effb0_full_ft_v2_v2b_lesion_grouped_rs_08_ts.csv` (adds temperature-scaled `p_ts_*`, `conf`, `conf_ts`).
(`04_calibration_selective_prediction.ipynb` holds the same analysis for the v1 model `imb_balanced`; record only.)

**Structure.** §1–§4 are shared by all versions · §5–§6 v1 (notebook 03) · §7 v2 (03v2, final model `rs_08`) ·
§8 v3 augmentation check (03v3) · §9 calibration of `rs_08` (04v2) · §10 frozen-backbone variant (03v4, 04v3).
Figures: `make_figures.py` → `figures/*.png`, drawn from the saved predictions (no training, no new selection). The script
asserts that its ECE, NLL, AURC and balanced accuracy equal the saved JSON values.

**Naming.** In the code and in this document, `frozen` means backbone frozen and **only the head trained** (8,967 parameters,
§10). `partial` means head + the last *n* backbone blocks; no `partial` run exists in this repository.

---

## 1. Data

### 1.1 Dataset and classes
HAM10000: 10,015 dermoscopic images of 7,470 lesions, 7 diagnostic classes, used in the fixed order
`nv, mel, bkl, bcc, akiec, vasc, df` (labels 0–6). Several lesions were photographed more than once.

### 1.2 Split (V2b, lesion-grouped)
The split is made at the **lesion level**: all images of a lesion go to the same split, so no lesion appears in
two of train / validation / test. Proportions are 80 / 10 / 10 of the lesions, stratified on class → age group →
sex → body region (notebook 02). The notebook re-checks the rule before training (shared lesions train∩val =
train∩test = val∩test = 0).

| split | images | lesions | nv | mel | bkl | bcc | akiec | vasc | df |
|---|---|---|---|---|---|---|---|---|---|
| train | 8,015 | 5,976 | 5,363 | 893 | 883 | 409 | 260 | 116 | 91 |
| validation | 1,001 | 747 | 674 | 109 | 110 | 52 | 33 | 12 | 11 |
| test | 999 | 747 | 668 | 111 | 106 | 53 | 34 | 14 | 13 |

Roles of the splits:
- **train** — fits the network weights;
- **validation** — picks the epoch (early stopping), the hyperparameters and, later, the calibration temperature;
- **test** — used **once**, only for the setting selected on validation.

The class distribution is strongly imbalanced (≈67 % nv, ≈1 % df), which motivates the imbalance handling in §3.4
and the use of balanced accuracy as the main metric.

### 1.3 Preprocessing
Done once in notebook 02 and shared by every team member through `ham10000_preprocessed_224_crop.zip`:
- each image is resized to **224 × 224** by a centre crop with **bicubic** interpolation and cached;
- at load time, images are normalised with the **ImageNet** mean and standard deviation (the backbone is ImageNet-pretrained).

### 1.4 Data augmentation (training only)
Applied on the fly, a new random version every epoch:

| transform | setting | reason |
|---|---|---|
| RandomResizedCrop | 224 px, scale 0.8–1.0, ratio 0.9–1.1, bicubic | small zoom / shift |
| RandomHorizontalFlip, RandomVerticalFlip | p = 0.5 each | a skin lesion has no orientation |
| RandomRotation | up to 180°, bicubic | same |
| ColorJitter | brightness/contrast/saturation 0.1, hue 0.02 | small colour differences between cameras |

Validation and test images are only normalised. Augmentation is **identical in all experiments** (it is not tuned).

*Note:* in this version (v1, notebook 03) the rotation leaves **black corners** in the training images (up to ≈17 % of
the image at 45°), which never occur in validation/test images. Version 2 (§7, notebook 03v2) removes them with
mirror padding before the rotation.

---

## 2. Model

- **Backbone:** EfficientNet-B0 with ImageNet weights (`torchvision`, `IMAGENET1K_V1`).
- **Head:** the 1000-class classifier is replaced by `Dropout(p) → Linear(1280 → 7)`.
- **Full fine-tuning, fully unfrozen:** `freeze = "full"`, every layer is trained (4,016,515 of 4,016,515 parameters
  trainable) in **all 43 runs** of v1, v2 and v3. This was checked in the saved results JSONs (`"freeze": "full"`,
  `"trainable_params": 4016515` for every run).
  The code also supports frozen / partially frozen backbones (`build_model(freeze, unfreeze_last_n)`). The
  **frozen-backbone, head-only** variant is in §10 (notebook 03v4). It uses the same code, data and augmentation, so the
  results are directly comparable.

---

## 3. Training procedure

### 3.1 Optimiser
AdamW with two parameter groups:
- the **new head** with learning rate `lr_head`;
- the **pretrained backbone** with a lower learning rate `lr_backbone`, so the ImageNet features are adjusted gently.

Weight decay `weight_decay` is applied to both groups.

### 3.2 Learning-rate schedule
Updated after every training step: **linear warm-up** for the first epoch (so the randomly initialised head does
not send large gradients into the backbone), then **cosine decay** to 0 over the remaining epochs
(maximum 30 epochs).

### 3.3 Loss
Cross-entropy, optionally with class weights and label smoothing:

$$\mathcal{L} = \frac{\sum_i w_{y_i}\,\big(-\log p_{i,y_i}\big)}{\sum_i w_{y_i}}$$

(PyTorch `CrossEntropyLoss(weight=w, label_smoothing=ε)`; with weights, the batch mean is divided by the sum of the
weights of the batch.) With label smoothing ε, the target is $(1-\varepsilon)$ on the true class plus $\varepsilon/K$
spread over all $K=7$ classes.

### 3.4 Class-imbalance handling
All weights are computed on the **training split only** (no information from validation or test).
Notation: $n_c$ = training images of class $c$, $N = 8{,}015$, $K = 7$.

| method | formula | weight nv → df | df / nv |
|---|---|---|---|
| **Balanced** (inverse frequency) — `w_balanced` | $w_c = \dfrac{N}{K\,n_c}$ | 0.21 → 12.58 | ≈ 59× |
| **Inverse square root** — `w_inv_sqrt` (baseline) | $w_c \propto 1/\sqrt{n_c}$, rescaled to mean 1 per image | 0.58 → 4.43 | ≈ 7.7× |
| Effective number (Cui et al., 2019) — `w_effective` (computed, not run) | $w_c \propto \dfrac{1-\beta}{1-\beta^{n_c}}$, β = 0.999 | 0.63 → 7.16 | ≈ 11× |
| **Balanced sampler** — `sampler` | `WeightedRandomSampler`, per-image weight $1/(L_c\,k_\ell)$ | — | — |
| **None** — `none` | plain cross-entropy | — | — |

Full weights per class (V2b train):

| class | n_train | w_balanced | w_inv_sqrt | w_effective |
|---|---|---|---|---|
| nv | 5,363 | 0.214 | 0.578 | 0.626 |
| mel | 893 | 1.282 | 1.415 | 1.055 |
| bkl | 883 | 1.297 | 1.423 | 1.062 |
| bcc | 409 | 2.800 | 2.092 | 1.856 |
| akiec | 260 | 4.404 | 2.623 | 2.721 |
| vasc | 116 | 9.871 | 3.927 | 5.687 |
| df | 91 | 12.582 | 4.434 | 7.161 |

The **sampler** draws training images with replacement (8,015 draws per epoch). The weight
$1/(L_c\,k_\ell)$ — $L_c$ = training lesions of class $c$, $k_\ell$ = images of lesion $\ell$ — makes each class
appear ≈ 1/7 of the time **and**, inside a class, each *lesion* (not each image) equally likely.
Loss weights and the sampler are **never combined** (that would correct the imbalance twice).

### 3.5 Early stopping and checkpointing
After every epoch the model predicts the validation set. If validation **balanced accuracy** improves, the
checkpoint and the validation logits are saved; training stops after **5 epochs without improvement** (patience 5).
The reported model of each run is its best-validation epoch.

### 3.6 Other fixed settings
Seed 42 for every run of v1 and of v2 stages 1–2 (same head initialisation and data order, so differences come from the
hyperparameter). The seed checks (v2 stage 3, v3, v4) also use seeds 1 and 2. Mixed precision (fp16 autocast + gradient
scaler); v1 and v2 ran on an NVIDIA GTX 1650 SUPER, v3 and v4 on a Kaggle Tesla T4. Evaluation batch 128.

---

## 4. Evaluation metrics

All metrics are computed from the softmax probabilities; the predicted class is the argmax.

| metric | definition | why |
|---|---|---|
| **Balanced accuracy** | mean of the per-class sensitivities | **main metric** — robust to class imbalance; used for early stopping and model selection |
| Sensitivity (per class) | TP / (TP + FN) from the confusion matrix | how many cases of each class are found |
| Specificity (per class) | TN / (TN + FP), one-vs-rest | false-alarm rate per class |
| **Melanoma sensitivity** | sensitivity of `mel` | the clinically most important class not to miss |
| Macro-F1 | unweighted mean of per-class F1 | balances precision and recall over classes |
| Accuracy | correct / all | reported, but dominated by nv |
| Macro AUC | one-vs-rest ROC AUC, averaged over classes | threshold-free ranking quality |
| NLL | mean cross-entropy of the logits (unweighted) | quality of the probabilities |
| **ECE** | see §9.2, 15 equal-width bins | calibration |

How the metrics are derived from the model output:

```mermaid
flowchart LR
    Z["logits (7 per image)"] --> P["softmax probabilities"]
    P --> A["argmax = predicted class"]
    A --> CM["confusion matrix"]
    CM --> SE["sensitivity per class<br/>TP / (TP + FN)"]
    CM --> SP["specificity per class<br/>TN / (TN + FP)"]
    CM --> F1["macro-F1"]
    CM --> AC["accuracy"]
    SE --> BA["balanced accuracy<br/>mean of the 7 sensitivities<br/>(main metric)"]
    SE --> ME["melanoma sensitivity"]
    P --> AU["macro AUC<br/>(ranking, no threshold)"]
    P --> NL["NLL<br/>(probability of the true class)"]
    P --> CO["confidence = largest probability"]
    CO --> EC["ECE, reliability diagram"]
    CO --> RC["risk–coverage, AURC"]
```

---

## 5. Hyperparameter study — v1 (notebook `03_finetune_efficientnet_b0_lesion_level.ipynb`)

*§5–§6 describe the **first version (v1)** only. v1 was later replaced: the final model `rs_08` comes from v2 (§7), was confirmed by v3 (§8) and is calibrated in §9.*

### 5.1 Design: one change at a time
A **baseline** configuration (`base`) is defined, and each further experiment changes **exactly one** hyperparameter.
Each difference from the baseline can therefore be attributed to that single change.

**Baseline (`base`):**

| hyperparameter | value |
|---|---|
| fine-tuning | full (all layers) |
| max epochs / patience | 30 / 5 |
| batch size | 64 |
| learning rate head / backbone | 1e-3 / 1e-4 |
| weight decay (AdamW) | 1e-4 |
| dropout before the final layer | 0.2 |
| label smoothing | 0.0 |
| warm-up | 1 epoch, then cosine |
| imbalance handling | `w_inv_sqrt` loss weights |

### 5.2 Experiments
Each run name encodes the hyperparameter and its new value (e.g. `lr_bb_3e-5` = backbone learning rate 3·10⁻⁵).
Everything not listed is as in `base`.

| run | changed vs base | base value → new value | question asked |
|---|---|---|---|
| `base` | — | — | reference |
| `lr_bb_3e-5` | backbone learning rate | 1e-4 → **3e-5** | is a more gentle update of the pretrained features better? |
| `lr_bb_3e-4` | backbone learning rate | 1e-4 → **3e-4** | is a stronger update of the backbone better? |
| `lr_same_3e-4` | head **and** backbone LR | 1e-3 / 1e-4 → **3e-4 / 3e-4** | do we need separate learning rates at all? |
| `wd_1e-2` | weight decay | 1e-4 → **1e-2** | does stronger L2-type regularisation help? |
| `dropout_0.4` | dropout | 0.2 → **0.4** | does more head regularisation help? |
| `ls_0.1` | label smoothing | 0.0 → **0.1** | does softening the targets help? |
| `bs_32` | batch size | 64 → **32** | effect of smaller batches (more, noisier updates) |
| `imb_balanced` | imbalance handling | `w_inv_sqrt` → **`w_balanced`** loss weights | stronger loss re-weighting |
| `imb_sampler` | imbalance handling | `w_inv_sqrt` → **balanced sampler** | re-balancing the data instead of the loss |
| `imb_none` | imbalance handling | `w_inv_sqrt` → **none** | is imbalance handling needed at all? |

### 5.3 Model selection rule
Runs are ranked by **validation balanced accuracy** (descending); validation NLL (ascending) breaks ties.
The top run is the selected model. Only this model is evaluated on the test set.

---

## 6. Results — v1 (notebook 03)

### 6.1 Validation comparison (all 11 v1 runs)

| run | Δ bal. acc vs base | best epoch / run | val bal. acc | macro-F1 | mel sens. | macro AUC | accuracy | NLL | ECE |
|---|---|---|---|---|---|---|---|---|---|
| **imb_balanced** | **+0.023** | 13 / 18 | **0.779** | 0.718 | 0.771 | 0.961 | 0.758 | 0.682 | 0.103 |
| imb_sampler | +0.021 | 8 / 13 | 0.777 | 0.686 | **0.780** | 0.955 | 0.758 | 0.724 | 0.102 |
| ls_0.1 | +0.016 | 13 / 18 | 0.771 | 0.719 | **0.780** | 0.931 | 0.809 | 0.775 | 0.180 |
| wd_1e-2 | +0.003 | 22 / 27 | 0.759 | 0.737 | 0.670 | 0.965 | 0.826 | 0.608 | 0.097 |
| base | 0 | 13 / 18 | 0.756 | **0.759** | 0.734 | 0.965 | 0.823 | 0.579 | 0.078 |
| dropout_0.4 | 0.000 | 14 / 19 | 0.756 | 0.750 | 0.761 | 0.965 | 0.815 | 0.561 | 0.079 |
| lr_same_3e-4 | −0.002 | 10 / 15 | 0.754 | 0.730 | 0.716 | 0.959 | 0.820 | 0.544 | 0.083 |
| lr_bb_3e-4 | −0.009 | 7 / 12 | 0.747 | 0.718 | 0.587 | 0.956 | 0.812 | 0.542 | 0.064 |
| bs_32 | −0.020 | 7 / 12 | 0.736 | 0.724 | 0.624 | 0.965 | **0.832** | **0.489** | **0.046** |
| imb_none | −0.042 | 22 / 27 | 0.714 | 0.718 | 0.651 | **0.970** | **0.832** | 0.593 | 0.100 |
| lr_bb_3e-5 | −0.047 | 18 / 23 | 0.709 | 0.683 | 0.679 | 0.962 | 0.794 | 0.554 | 0.064 |

### 6.2 Validation sensitivity per class

| run | nv | mel | bkl | bcc | akiec | vasc | df |
|---|---|---|---|---|---|---|---|
| base | 0.87 | 0.73 | 0.75 | 0.81 | 0.48 | 0.83 | 0.82 |
| lr_bb_3e-5 | 0.85 | 0.68 | 0.66 | 0.85 | 0.36 | 0.83 | 0.73 |
| lr_bb_3e-4 | 0.88 | 0.59 | 0.69 | 0.90 | 0.42 | 0.83 | 0.91 |
| lr_same_3e-4 | 0.87 | 0.72 | 0.72 | 0.77 | 0.64 | 0.75 | 0.82 |
| wd_1e-2 | 0.89 | 0.67 | 0.68 | 0.81 | 0.42 | 0.83 | 1.00 |
| dropout_0.4 | 0.86 | 0.76 | 0.72 | 0.79 | 0.52 | 0.83 | 0.82 |
| ls_0.1 | 0.84 | 0.78 | 0.72 | 0.87 | 0.45 | 0.83 | 0.91 |
| bs_32 | 0.90 | 0.62 | 0.80 | 0.79 | 0.39 | 0.83 | 0.82 |
| imb_balanced | 0.76 | 0.77 | 0.73 | 0.85 | 0.52 | 0.83 | 1.00 |
| imb_sampler | 0.76 | 0.78 | 0.71 | 0.81 | 0.55 | 0.83 | 1.00 |
| imb_none | 0.91 | 0.65 | 0.68 | 0.77 | 0.42 | 0.83 | 0.73 |

(Validation has only 11 df, 12 vasc and 33 akiec images, so one image changes these sensitivities by 0.03–0.09.)

### 6.3 Interpretation
- **Noise level.** There are two kinds of noise. *Seed noise* (same validation images, another seed) is about ±0.01–0.02
  in balanced accuracy (§7.3.3, §8.2). *Sampling noise* (which images happen to be in validation) is larger. With 11 df and
  12 vasc images, the standard error of `base` is 0.028, a 95 % range of about **±0.056** for a single model (±0.045 for
  `imb_balanced`; this formula gives no variance to a class with sensitivity 1.0, such as df there, so it is too small).
  Two models scored on the same images share part of this noise, so they are compared with a paired bootstrap (figure below).
- **Clear effects.** Only two of the ten differences from `base` have a 95 % interval that excludes 0 (not corrected for
  ten comparisons). Removing imbalance handling (`imb_none`, −0.042, [−0.078, −0.010]) and a too-low backbone learning rate
  (`lr_bb_3e-5`, −0.047, [−0.083, −0.015]) hurt. Without re-weighting, the model favours nv (sensitivity 0.91) at the cost of
  the rare classes, even though its accuracy and AUC are high.
- **Stronger re-balancing: a direction, not an established gain.** `imb_balanced` (+0.023, [−0.014, +0.067]) and
  `imb_sampler` (+0.021, [−0.020, +0.064]) are the two best runs, with label smoothing (+0.016, [−0.033, +0.065]) third.
  All three intervals contain 0, so none of them can be separated from `base` on this validation set.
- **Separate learning rates, weight decay, dropout:** no effect beyond noise in the tested range.
- **Smaller batch (`bs_32`)** stops early (epoch 7) with lower balanced accuracy, but gives the best NLL and ECE.
- **Trade-off of the selected model.** The gain in balanced accuracy and melanoma sensitivity comes from moving
  predictions away from nv (nv sensitivity 0.87 → 0.76). Accuracy (0.823 → 0.758), macro-F1, NLL and ECE are worse
  than the baseline: the 59× class weights shift the predicted probabilities towards the rare classes.

![v1 runs vs base, paired bootstrap](figures/metrics_v1_vs_base_bootstrap_val.png)

*How to read it:* each line is the 95 % interval of the difference to `base` (paired, class-stratified bootstrap, 2,000
resamples). Grey intervals cross 0: the run cannot be told apart from `base`.

### 6.4 Selected v1 model and test result
**Selected:** `imb_balanced` (baseline with `w_balanced` loss weights), best epoch 13.

| metric | validation | test |
|---|---|---|
| balanced accuracy | 0.779 | **0.719** |
| macro-F1 | 0.718 | 0.665 |
| accuracy | 0.758 | 0.741 |
| melanoma sensitivity | 0.771 | 0.775 |
| macro AUC | 0.961 | 0.958 |
| NLL | 0.682 | 0.744 |
| ECE | 0.103 | 0.125 |

| class | sens. val | sens. test | spec. val | spec. test |
|---|---|---|---|---|
| nv | 0.761 | 0.731 | 0.963 | 0.952 |
| mel | 0.771 | 0.775 | 0.861 | 0.842 |
| bkl | 0.727 | 0.802 | 0.925 | 0.935 |
| bcc | 0.846 | 0.868 | 0.974 | 0.967 |
| akiec | 0.515 | 0.471 | 0.991 | 0.995 |
| vasc | 0.833 | 0.929 | 0.997 | 0.992 |
| df | 1.000 | 0.462 | 0.998 | 0.999 |

The test balanced accuracy is 0.06 lower than on validation. Two reasons: (1) selecting the best of 11 runs on the
same validation set makes the validation score optimistic; (2) the rare classes have very few images — most of the
drop comes from df (11/11 correct on validation, 6/13 on test). Melanoma sensitivity and AUC are stable between
validation and test.

---

## 7. Version 2 (notebook `03v2_finetune_efficientnet_b0_lesion_level.ipynb`)

Notebook 03 and its outputs (`runs/`) are kept unchanged; v2 writes to `runs_v2/`. Model, optimiser, schedule, loss,
metrics, split and preprocessing are identical to §1–§4. Two things change: the rotation step of the augmentation (§7.1)
and the tuning procedure (§7.2). The zoom (`RandomResizedCrop`, scale 0.8–1.0) is **not** changed. A code diff of the two
notebooks confirms that the rotation step is the only change to training.

### 7.1 Augmentation without black corners
The rotation step becomes `Pad(47, padding_mode="reflect")` → `RandomRotation(180, bicubic)` → `CenterCrop(224)`
(all other transforms of §1.4 unchanged). A 224 px square rotated by any angle fits in a 224·√2 ≈ 317 px square, so
after padding to 318 px the central crop never contains empty pixels, and the whole original image is kept; the
corners are filled with mirrored skin. Zooming in instead would remove ≈50 % of the image area at 45°, including the
lesion border. Training and test augmentation are among the most important factors for skin-lesion classifiers [5].
*Note:* [5] is cited for the importance of augmentation in general. It does not propose or test mirror padding, and we
found no study that compares ways of filling the corners for dermoscopy images. Many skin-lesion works avoid the
problem by rotating only by multiples of 90°. Real dark corners (dermatoscope vignetting) are a known artifact of raw
dermoscopy images, but the centre crop of notebook 02 removes almost all of them (§7.3.1). Mirror padding is our own
design choice, and §7.3.1 tests it.
Because the training images change, all runs are trained again.

### 7.2 Three-stage tuning (all decisions on validation)
1. **Stage 1, one change at a time:** the 11 experiments of §5.2. In v1 only a too-low backbone learning
   rate and no imbalance handling differed from `base` beyond validation noise (§6.3). The learning rate is the most important
   fine-tuning hyperparameter [2], and loss balancing was also used by the ISIC 2019 winners [4].
2. **Stage 2, random search around the top-3 stage-1 settings:** 8 trials (fixed generator seed 2026). Each trial
   takes one of the top-3 settings as *parent* (in turn) and draws `lr_backbone` = parent × 2^U(−1,1), dropout
   U(0.20, 0.45), label smoothing ∈ {0, 0.05, 0.1, 0.15} and imbalance ∈ {`w_balanced`, sampler}; head LR, weight
   decay and batch size keep the parent's values. Random search instead of a grid: with only a few important
   hyperparameters, random search is at least as good for the same budget [1], and a 3-value grid over 7
   hyperparameters would need 2,187 runs.
3. **Stage 3, seed check:** the top-2 settings of stages 1+2 are trained again with seeds 1 and 2 (3 runs each),
   because seed variance is of the same size as many hyperparameter effects [3].

**Selection rule:** highest **mean** validation balanced accuracy over the 3 seeds (ties: lower mean NLL); the
seed-42 checkpoint is the final model. A paired, class-stratified bootstrap (2,000 resamples of the validation set)
gives a 95 % interval for the difference to `base` and to the runners-up. The test set is evaluated once for this
model. The v1 test result was already seen, so v1 and v2 are compared **on validation** only.

### 7.3 Results
Sources: `runs_v2/results_full_ft_v2b_lesion_grouped.json`, `runs_v2/val_comparison_all_stages_v2b_lesion_grouped.csv`,
`runs_v2/seed_check_full_ft_v2b_lesion_grouped.csv`, `runs_v2/summary_effb0_full_ft_v2_v2b_lesion_grouped_rs_08.json`.
Bootstrap intervals: paired, class-stratified, 2,000 resamples of the validation set, from the saved `val_logits_*.npz`.

#### 7.3.1 Effect of the corner-free augmentation (v1 vs v2, stage 1)
Same 11 settings, same seed (42). Only the rotation step differs. Validation balanced accuracy:

| run | v1 | v2 | Δ (v2 − v1) |
|---|---|---|---|
| base | 0.756 | 0.714 | −0.042 |
| lr_bb_3e-5 | 0.709 | 0.693 | −0.016 |
| lr_bb_3e-4 | 0.747 | 0.731 | −0.016 |
| lr_same_3e-4 | 0.754 | 0.740 | −0.014 |
| wd_1e-2 | 0.759 | 0.710 | −0.049 |
| dropout_0.4 | 0.756 | 0.712 | −0.043 |
| ls_0.1 | 0.771 | 0.714 | −0.058 |
| bs_32 | 0.736 | 0.742 | +0.006 |
| imb_balanced | 0.779 | 0.742 | −0.037 |
| imb_sampler | 0.777 | 0.759 | −0.019 |
| imb_none | 0.714 | 0.720 | +0.006 |
| **mean of 11** | **0.751** | **0.725** | **−0.026** |

Mean change of the other validation metrics (v2 − v1): macro-F1 −0.055, melanoma sensitivity −0.028, macro AUC −0.006,
accuracy −0.022, NLL +0.030, ECE −0.001. In v2 the best epoch also comes earlier (mostly epoch 4–6; in v1 about 13).

**Interpretation.** Five of the 11 differences are between −0.037 and −0.058, above the ≈0.02 seed noise but of the same size
as the validation sampling noise of a single pair (§6.3). 9 of the 11 settings are worse, and the mean over the 11 is −0.026. Removing the black corners therefore did **not** improve the model. On its own it was
neutral to slightly harmful.

**The motivation was correct.** The preprocessing of notebook 02 (short side to 224, centre crop) cuts away almost all of
the dark dermatoscope vignetting. Measured on the 10,015 cached images: only 0.6 % have a near-black corner (mean of a
24×24 corner patch < 40 of 255), and 2.3 % have corners darker than 0.7× the brightness of the image edge. The black
triangles of the v1 rotation therefore really did not occur in validation/test images, and v2 makes the training images
closer to the evaluation images.

**Why closer-to-real training images did not give better results** (possible reasons, not tested here; reasons 1 and 2
are tested for the selected setting `rs_08` in §8):
1. *Augmentation helps by adding variety, not by being realistic.* The black triangles are easy for the network to
   recognise and ignore: they are pure black, have straight edges and contain no skin. Ignoring them costs the model little,
   and they work like a mild "random erasing" of the image corners, which is itself a known regulariser.
2. *Mirror padding can change the lesion.* After the centre crop, many lesions fill the frame and touch its edge. Mirror
   padding then copies a part of the lesion outward, and after rotation that copy can be inside the crop. This changes the
   lesion's apparent shape, symmetry and border, which are diagnostic features. A black corner never alters the lesion.
3. *Noise.* Each pair is a single run, and the 11 pairs share the same seed, so they are not fully independent. The
   −0.026 is a consistent direction, but it is not a precise size.

**Not a sign of better generalisation.** The validation set contains only lesions the model has never seen, so a lower
validation score means the model generalises *worse* to new lesions, not better. The training curves agree. With v2
augmentation the training loss is only slightly higher at the same epoch (e.g. `base`, epoch 11: 0.25 vs 0.22), so the
training images are a little harder, but validation NLL and balanced accuracy do not improve. Also, v2 runs reach their
best validation score earlier (epoch 4–6) and then stay flat, while v1 runs kept improving until about epoch 13.

#### 7.3.2 Stage 2: random search
Top-3 stage-1 settings (parents): `imb_sampler` (0.759), `imb_balanced` (0.742), `bs_32` (0.742).

| trial | parent | imbalance | lr_backbone | dropout | label sm. | batch | val bal. acc | macro-F1 | mel sens. | acc | NLL | ECE | nv sens. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **rs_08** | imb_balanced | sampler | 9.09e-5 | 0.37 | 0.15 | 64 | **0.778** | 0.729 | 0.817 | 0.775 | 0.677 | 0.047 | 0.79 |
| rs_01 | imb_sampler | sampler | 6.41e-5 | 0.36 | 0.05 | 64 | 0.774 | 0.706 | 0.752 | 0.764 | 0.676 | 0.052 | 0.77 |
| rs_06 | bs_32 | w_balanced | 1.57e-4 | 0.31 | 0.05 | 32 | 0.766 | 0.690 | 0.734 | 0.780 | 0.974 | 0.267 | 0.80 |
| rs_05 | imb_balanced | w_balanced | 1.21e-4 | 0.39 | 0.00 | 64 | 0.753 | 0.639 | 0.716 | 0.754 | 0.696 | 0.077 | 0.78 |
| rs_04 | imb_sampler | w_balanced | 7.56e-5 | 0.44 | 0.10 | 64 | 0.700 | 0.456 | 0.697 | 0.561 | 1.397 | 0.192 | 0.50 |
| rs_03 | bs_32 | w_balanced | 1.75e-4 | 0.24 | 0.15 | 32 | 0.643 | 0.368 | 0.761 | 0.254 | 1.710 | 0.154 | 0.04 |
| rs_02 | imb_balanced | w_balanced | 8.36e-5 | 0.29 | 0.15 | 64 | 0.637 | 0.381 | 0.642 | 0.294 | 1.605 | 0.098 | 0.12 |
| rs_07 | imb_sampler | w_balanced | 7.35e-5 | 0.26 | 0.15 | 64 | 0.636 | 0.360 | 0.596 | 0.290 | 1.685 | 0.075 | 0.13 |

(Head LR 1e-3 and weight decay 1e-4 in all trials.)

**Interaction found: label smoothing × `w_balanced` collapses.** All four trials that combine `w_balanced` with label
smoothing ≥ 0.10 failed: nv sensitivity fell to 0.04–0.50, accuracy to 0.25–0.56, NLL rose to 1.4–1.7, and the training
loss stayed at ≈2.8 (≈1.5 in the others). In PyTorch `CrossEntropyLoss(weight=w, label_smoothing=ε)`, the smoothing
term ε/K·Σ_c(−log p_c) is **also multiplied by the class weights w_c**. With 59× larger weights for df than for nv, every
image therefore pushes probability towards df and vasc, and the model stops predicting nv. With ε = 0 (`rs_05`) the
setting works normally; with ε = 0.05 (`rs_06`) the ranking is good but the probabilities are badly calibrated (ECE 0.267).
A one-at-a-time study cannot find this interaction (stage 1 only combined label smoothing with the milder `w_inv_sqrt`
weights), which justifies stage 2. It also means half of the stage-2 budget was spent in a bad region.

The best trial, `rs_08`, uses the **balanced sampler** together with label smoothing 0.15, a slightly lower backbone
learning rate and more dropout. It improves on the best stage-1 run (`imb_sampler`, 0.759) by +0.019.

#### 7.3.3 Stage 3: seed check
| setting | runs | bal. acc per seed (42 / 1 / 2) | mean ± std bal. acc | mean macro-F1 | mean mel sens. | mean AUC | mean NLL |
|---|---|---|---|---|---|---|---|
| **rs_08** | 3 | 0.778 / 0.792 / 0.786 | **0.785 ± 0.007** | 0.729 ± 0.008 | 0.780 ± 0.042 | 0.952 | 0.651 |
| rs_01 | 3 | 0.774 / 0.769 / 0.755 | 0.766 ± 0.010 | 0.685 ± 0.028 | 0.722 ± 0.028 | 0.950 | 0.674 |

The other two seeds of `rs_08` score **higher** than seed 42, so `rs_08` was not just a lucky draw. **Selected:** `rs_08`
(seed-42 checkpoint, best epoch 14 of 19).

#### 7.3.4 Bootstrap: is the gain larger than validation noise?
| comparison (validation, seed-42 checkpoints) | Δ bal. acc | 95 % CI | P(rs_08 better) |
|---|---|---|---|
| rs_08 − v2 base | +0.064 | [+0.010, +0.122] | 0.99 |
| rs_08 − v2 imb_sampler (best stage 1) | +0.020 | [−0.017, +0.060] | 0.85 |
| rs_08 − rs_06 | +0.013 | [−0.018, +0.049] | 0.74 |
| rs_08 − rs_01 (runner-up) | +0.004 | [−0.015, +0.023] | 0.68 |
| rs_08 − **v1 imb_balanced** (v1 selected model) | **−0.001** | **[−0.029, +0.028]** | 0.49 |
| rs_08 − v1 base | +0.022 | [−0.019, +0.068] | 0.83 |
| *(v1 imb_balanced − v1 base, for reference)* | +0.023 | [−0.012, +0.064] | 0.87 |

Only the gain over the v2 baseline is clearly larger than noise. The v2 model and the v1 model **cannot be told apart**
on validation balanced accuracy.

#### 7.3.5 Final model: v1 vs v2
| metric | v1 `imb_balanced` val | v1 test | v2 `rs_08` val | v2 test |
|---|---|---|---|---|
| balanced accuracy | 0.779 | 0.719 | 0.778 | 0.708 |
| macro-F1 | 0.718 | 0.665 | 0.729 | 0.666 |
| accuracy | 0.758 | 0.741 | 0.775 | 0.744 |
| melanoma sensitivity | 0.771 | 0.775 | 0.817 | 0.766 |
| macro AUC | 0.961 | 0.958 | 0.943 | 0.953 |
| NLL | 0.682 | 0.744 | 0.677 | **0.689** |
| ECE (before temperature scaling) | 0.103 | 0.125 | 0.047 | **0.063** |

| class (test n) | sens. v1 | sens. v2 | spec. v1 | spec. v2 |
|---|---|---|---|---|
| nv (668) | 0.731 | 0.753 | 0.952 | 0.921 |
| mel (111) | 0.775 | 0.766 | 0.842 | 0.839 |
| bkl (106) | 0.802 | 0.717 | 0.935 | 0.944 |
| bcc (53) | 0.868 | 0.774 | 0.967 | 0.979 |
| akiec (34) | 0.471 | 0.559 | 0.995 | 0.993 |
| vasc (14) | 0.929 | 0.929 | 0.992 | 0.994 |
| df (13) | 0.462 | 0.462 | 0.999 | 0.996 |

The v1 test result was already known, so the test numbers are **reported, not used to choose** between v1 and v2.

Test results of the final model next to the head-only model of §10:

![Test metrics](figures/metrics_summary_test.png)

![Per-class sensitivity and specificity](figures/metrics_per_class_test.png)

*How to read it:* balanced accuracy is the mean of the seven sensitivity bars. With 13–14 images, one df or vasc image moves
its bar by about 0.07.

![Confusion matrices](figures/metrics_confusion_test.png)

*How to read it:* each row is a true class and sums to 1; the diagonal is the sensitivity. The largest error of `rs_08` is nv
predicted as mel (121 images).

#### 7.3.6 Conclusions
**In one sentence:** the v2 model matches the v1 model in classification performance (difference within noise). Its
probabilities are clearly better calibrated, and its setting is confirmed over 3 seeds. The corner-free augmentation by
itself did not help.

1. **Augmentation:** removing the black corners did not improve the model (−0.026 mean balanced accuracy over 11 matched
   settings, 9 of 11 worse). For the selected setting `rs_08`, however, the rotation variant makes no difference
   (black corners, mirror padding and 90° steps are tied within noise, §8).
2. **Random search:** found a better setting than any stage-1 run (`rs_08`, +0.019 over the best stage-1 run). It also
   found a harmful interaction (label smoothing × `w_balanced`) that stage 1 could not show.
3. **Overall model:** the v2 model has the **same classification performance** as v1 (validation Δ −0.001, CI [−0.029,
   +0.028]; test balanced accuracy 0.708 vs 0.719, within noise for 13–14 df/vasc images). The random search made up for
   the loss from the augmentation, but it did not go beyond v1.
4. **What v2 does improve:** (a) **calibration**: raw test ECE 0.063 vs 0.125 and NLL 0.689 vs 0.744. This is about as
   good as v1 *after* temperature scaling (ECE 0.058, notebook 04). The validation comparison in §9.6 shows that the
   cause is mainly label smoothing, not the sampler: the stage-1 sampler run without label smoothing is as
   over-confident as the runs with loss weights. (b) **Reliability of the choice**: the setting is
   confirmed over 3 seeds (± 0.007) and with a bootstrap, while v1 rested on one seed.
5. v2 is adopted. Calibration and selective prediction for `rs_08` are in §9 (notebook 04v2).
   A possible next step, chosen on validation: an ensemble of the three `rs_08` seed runs.

### 7.4 List of experiments
43 training runs in total (11 in v1 + 23 in v2 + 9 in v3), **all fully unfrozen** (`freeze = "full"`, 4,016,515 trainable
parameters). Each run: max 30 epochs, early stopping with patience 5 on validation balanced accuracy. The frozen-backbone
approach (§10) adds 5 head-only runs (v4).

| # | version / stage | runs | what changes | purpose |
|---|---|---|---|---|
| 1 | v1, one at a time | 11 (`base`, `lr_bb_3e-5`, `lr_bb_3e-4`, `lr_same_3e-4`, `wd_1e-2`, `dropout_0.4`, `ls_0.1`, `bs_32`, `imb_balanced`, `imb_sampler`, `imb_none`) | one hyperparameter vs `base` (§5.2) | which hyperparameters matter |
| 2 | v2 stage 1 | the same 11 | corner-free augmentation | effect of the augmentation (§7.3.1) and parents for stage 2 |
| 3 | v2 stage 2 | 8 (`rs_01`–`rs_08`) | random lr_backbone, dropout, label smoothing, imbalance around the top-3 | combinations of the important hyperparameters (§7.3.2) |
| 4 | v2 stage 3 | 4 (`rs_08_s1/_s2`, `rs_01_s1/_s2`) | seeds 1 and 2 | luck vs real effect (§7.3.3) |
| 5 | analysis (no training) | — | v1-vs-v2 matched table, paired bootstrap, one test evaluation | §7.3.1, §7.3.4, §7.3.5 |
| 6 | v3 augmentation check | 9 (`rs_08_{black,reflect,rot90}_s{42,1,2}`) | rotation variant × seed, `rs_08` hyperparameters | which rotation is best for the selected setting (§8) |
| 7 | v4 frozen backbone, head only | 5 (`frozen_lr{1e-3,3e-3,1e-2}_s42` + best LR with seeds 1, 2) | backbone frozen, only `lr_head` tuned, `rs_08` otherwise | second approach: frozen vs fully unfrozen (§10) |

**Order in which the runs were made (48 runs: 43 fully unfrozen, then 5 head only).** Balanced accuracy:

| order | date (Nov 2026) | notebook | GPU | trained part | runs | selected | val | test |
|---|---|---|---|---|---|---|---|---|
| 1 | 26 | 03 (v1) | GTX 1650 SUPER | all layers | 11 | `imb_balanced` | 0.779 | 0.719 |
| 2 | 27 | 03v2 (v2) | GTX 1650 SUPER | all layers | 11 + 8 + 4 | `rs_08` (**final**) | 0.778 (3 seeds: 0.785 ± 0.007) | 0.708 |
| 3 | by 28 | 03v3 (v3) | Kaggle T4 | all layers | 9 | tie, `rs_08` kept | 0.776–0.786 (3-seed means) | not used |
| 4 | 28 | 03v4 (v4) | Kaggle T4 | head only | 5 | `frozen_lr1e-3_s42` | 0.671 (3 seeds: 0.677 ± 0.009) | 0.585 |

### 7.5 Metrics in plain words
All metrics are computed from the model's predicted probabilities. The predicted class is the one with the highest
probability.

| metric | in plain words | how it is calculated | how we use it |
|---|---|---|---|
| **Sensitivity** (per class, recall) | Of all images that truly are class *c*, how many did the model find? | TP / (TP + FN) | per-class table; shows which classes are missed |
| **Specificity** (per class) | Of all images that are *not* class *c*, how many did the model correctly not call *c*? | TN / (TN + FP), class *c* vs the rest | false-alarm rate per class |
| **Balanced accuracy** | The average "hit rate" over the 7 classes, so a rare class counts as much as nv | mean of the 7 sensitivities | **main metric**: early stopping, ranking, final choice |
| **Melanoma sensitivity** | How many melanomas are caught | sensitivity of `mel` | the clinically most important number |
| Accuracy | Share of all images classified correctly | correct / all | reported only: 67 % of images are nv, so predicting nv always would already score 0.67 |
| Macro-F1 | Balance between "found them" (recall) and "was right when it said so" (precision), averaged over classes | per class 2·P·R/(P+R), then the plain mean over the 7 classes | secondary; drops when the model over-predicts a class |
| Macro AUC | How well the probabilities *rank* class-*c* images above the others, at any threshold | one-vs-rest ROC area per class, averaged | threshold-free ranking quality |
| NLL (log loss) | How much probability the model gave to the right answer; confident mistakes cost a lot | mean of −log p(true class) | quality of the probabilities; tie-breaker in ranking |
| ECE | Does "90 % sure" mean right 90 % of the time? | 15 confidence bins; Σ (bin share) · \|accuracy − mean confidence\| | calibration (0 = perfectly honest) |
| Seed mean ± std | How much the result changes when only the random seed changes | 3 runs of the same setting | final selection (stage 3) |
| Bootstrap 95 % CI | Could the difference between two models be luck in *which* validation images we have? | resample validation images within each class 2,000×, recompute Δ; middle 95 % | if the interval contains 0, the models are not distinguishable |

### 7.6 Tables and figures (notebook 03v2, by section)
| section | type | content | what to read from it |
|---|---|---|---|
| 3.3 | tables | split sizes (images, lesions, %), shared lesions between splits, class % per split | the split is lesion-disjoint (0 shared) and stratified (same class % in each split) |
| 3.4 | printout | class weights `w_balanced` / `w_inv_sqrt` / `w_effective` | size of the re-weighting (df/nv ≈ 59× for `w_balanced`) |
| 3.4 | **figure** | augmentation preview, 2×5 grid: top = v1 rotation (black corners), bottom = v2 pipeline | what the change looks like |
| 3.5 | table | experiment overview: what each stage-1 run changes | design of stage 1 |
| 3.8 | table | stage-1 comparison: Δ vs base, best epoch, epochs run, minutes, 7 validation metrics (best highlighted) | effect of each single hyperparameter |
| 3.8 | table (heatmap) | validation sensitivity per class for each run | which classes gain or lose |
| 3.8 | **figure** | grouped bar chart: balanced accuracy, macro-F1, melanoma sensitivity per run; dashed line = base | quick visual ranking |
| 3.8 | **figure** | learning curves, 3 panels: train loss, validation NLL, validation balanced accuracy per epoch (top-3 in bold) | over-fitting, when each run peaks, noise between epochs |
| 3.9 | tables | random-search trials (drawn hyperparameters); ranked stage 1+2 table | §7.3.2 |
| 3.10 | table | seed check: mean and std over 3 seeds, value per seed | §7.3.3 |
| 3.11 | table + **figure** | all runs of all stages ranked; bar chart of the top-10 settings | overall ranking |
| 3.11 | tables | per-class sensitivity of BEST vs base (+Δ, number of images); paired bootstrap | §7.3.4 |
| 3.11 | **figure** | validation confusion matrix of BEST (row-normalised, with counts) | which classes are confused with which |
| 3.11 | table | v1 vs v2 for the 11 matched settings, Δ coloured, plus the mean row | §7.3.1 |
| 3.12 | tables | validation vs test summary; per-class test sensitivity/specificity with image counts | §7.3.5 |
| 3.12 | **figure** | test confusion matrix of BEST | final result |

Notebook 03 (v1) has the same sections 3.3–3.8 (augmentation preview with one row only), a validation confusion matrix,
and the test section. It does not have stages 2–3, the bootstrap or the v1-vs-v2 table.

---

## 8. Version 3: augmentation check (notebook `03v3_augmentation_check.ipynb`)

### 8.1 Question and design
§7.3.1 found that mirror padding made the 11 one-at-a-time settings worse on average (−0.026), and gave two possible
reasons: the black corners act as a regulariser, or mirror padding distorts the lesion near the border. This notebook
asks **which rotation augmentation works best for the selected setting `rs_08`** (balanced sampler, `lr_backbone`
9.09e-5, dropout 0.37, label smoothing 0.15). It trains `rs_08` with three rotation variants and seeds 42, 1 and 2
(9 runs). Everything else is identical to §7.

| `aug` | rotation step | black corners | lesion can be mirrored |
|---|---|---|---|
| `black` | `RandomRotation(180)` inside the 224 px frame (v1, notebook 03) | yes | no |
| `reflect` | `Pad(47, reflect)` → `RandomRotation(180)` → `CenterCrop(224)` (v2, notebook 03v2) | no | yes |
| `rot90` | random multiple of 90° (with the flips: all 8 orientations of the square) | no | no |

`rot90` separates the two reasons: it has neither black corners nor mirrored lesion parts.

**Rules (fixed before the runs):** only the validation set is used; the test set is not touched. The variant with the
highest **mean** validation balanced accuracy over the 3 seeds wins. A gap smaller than ≈0.02, or smaller than the seed
std, counts as a tie, and a tie keeps the 03v2 model (`reflect`). Only a new winner would be evaluated once on test.
A paired, class-stratified bootstrap (2,000 resamples of the validation set) compares each pair of variants for each
seed separately (same seed = same head initialisation and data order). Runs on a Kaggle Tesla T4.

### 8.2 Results (validation)
Per run:

| run | seed | best epoch / run | minutes | bal. acc | macro-F1 | mel sens. | macro AUC | accuracy | NLL | ECE |
|---|---|---|---|---|---|---|---|---|---|---|
| black | 42 | 17 / 22 | 19.9 | 0.778 | 0.722 | 0.780 | 0.953 | 0.780 | 0.673 | 0.067 |
| black | 1 | 13 / 18 | 15.0 | 0.792 | 0.740 | 0.743 | 0.946 | 0.784 | 0.672 | 0.074 |
| black | 2 | 11 / 16 | 13.2 | 0.759 | 0.697 | 0.734 | 0.954 | 0.764 | 0.653 | 0.059 |
| reflect | 42 | 18 / 23 | 26.4 | 0.782 | 0.735 | 0.725 | 0.946 | 0.815 | 0.599 | 0.071 |
| reflect | 1 | 15 / 20 | 22.9 | 0.796 | 0.723 | 0.789 | 0.948 | 0.787 | 0.642 | 0.058 |
| reflect | 2 | 11 / 16 | 18.3 | 0.779 | 0.708 | 0.761 | 0.951 | 0.779 | 0.657 | 0.057 |
| rot90 | 42 | 5 / 10 | 5.9 | 0.778 | 0.687 | 0.734 | 0.938 | 0.738 | 0.760 | 0.049 |
| rot90 | 1 | 8 / 13 | 7.7 | 0.772 | 0.699 | 0.798 | 0.941 | 0.759 | 0.700 | 0.065 |
| rot90 | 2 | 21 / 26 | 15.3 | 0.791 | 0.753 | 0.761 | 0.951 | 0.821 | 0.589 | 0.071 |

Mean ± std over the 3 seeds (the decision rule). The `rs_08` runs of notebook 03v2 (§7.3.3) are added as a reference:

| aug | bal. acc per seed (42 / 1 / 2) | **mean ± std bal. acc** | macro-F1 | mel sens. | macro AUC | accuracy | NLL | ECE |
|---|---|---|---|---|---|---|---|---|
| **reflect** | 0.782 / 0.796 / 0.779 | **0.786 ± 0.009** | 0.722 ± 0.013 | 0.758 ± 0.032 | 0.948 | 0.794 | **0.632 ± 0.030** | 0.062 |
| *reflect (03v2 runs)* | 0.778 / 0.792 / 0.786 | 0.785 ± 0.007 | 0.729 ± 0.008 | 0.780 ± 0.042 | 0.952 | 0.786 | 0.651 ± 0.027 | 0.058 |
| rot90 | 0.778 / 0.772 / 0.791 | 0.780 ± 0.010 | 0.713 ± 0.035 | 0.765 ± 0.032 | 0.943 | 0.773 | 0.683 ± 0.087 | 0.062 |
| black | 0.778 / 0.792 / 0.759 | 0.776 ± 0.017 | 0.720 ± 0.022 | 0.752 ± 0.024 | 0.951 | 0.776 | 0.666 ± 0.011 | 0.067 |

Validation sensitivity per class (mean over the 3 seeds):

| aug | nv | mel | bkl | bcc | akiec | vasc | df |
|---|---|---|---|---|---|---|---|
| black | 0.79 | 0.75 | 0.73 | 0.81 | 0.52 | 0.83 | 1.00 |
| reflect | 0.82 | 0.76 | 0.71 | 0.87 | 0.52 | 0.83 | 1.00 |
| rot90 | 0.78 | 0.76 | 0.74 | 0.81 | 0.56 | 0.83 | 0.97 |
| *val images* | 674 | 109 | 110 | 52 | 33 | 12 | 11 |

Paired bootstrap of validation balanced accuracy, per seed:

| comparison | seed | Δ bal. acc | 95 % CI | P(first better) |
|---|---|---|---|---|
| black − reflect | 42 | −0.003 | [−0.035, +0.028] | 0.39 |
| black − reflect | 1 | −0.004 | [−0.036, +0.029] | 0.39 |
| black − reflect | 2 | −0.020 | [−0.053, +0.013] | 0.12 |
| black − rot90 | 42 | +0.001 | [−0.035, +0.038] | 0.49 |
| black − rot90 | 1 | +0.020 | [−0.015, +0.055] | 0.87 |
| black − rot90 | 2 | −0.032 | [−0.065, +0.000] | 0.03 |
| rot90 − reflect | 42 | −0.004 | [−0.042, +0.031] | 0.43 |
| rot90 − reflect | 1 | −0.024 | [−0.056, +0.007] | 0.06 |
| rot90 − reflect | 2 | +0.012 | [−0.017, +0.041] | 0.80 |

### 8.3 Interpretation
- **The three variants are tied.** The means are 0.786 (reflect), 0.780 (rot90) and 0.776 (black). The largest gap
  (0.010) is below the 0.02 noise level and about as large as the seed std (0.009–0.017). All 9 bootstrap intervals
  contain 0 (black − rot90, seed 2, only just touches it). The sign of the difference changes from seed to seed
  (e.g. black − rot90: +0.020, −0.032, +0.001).
- **Decision:** by the rule fixed in advance, a tie keeps the 03v2 model (`rs_08`, `reflect`, seed-42 checkpoint).
  Nothing has to be re-run and the test set is not used again. Calibration (§9) is therefore done on the 03v2
  predictions of `rs_08` (notebook 04v2).
- **The reasons of §7.3.1 are not supported for `rs_08`.** If mirror padding distorted the lesion (reason 2), `rot90`
  should beat `reflect`. If the black corners acted as a regulariser (reason 1), `black` should beat the other two.
  Neither is the case; `reflect` is even nominally first. The −0.026 of v2 stage 1 was therefore specific to the
  one-at-a-time settings (milder `w_inv_sqrt` weights, no label smoothing, lower dropout), or was noise from single runs.
- **Reproducibility of `rs_08`.** The `reflect` runs repeat exactly the configuration of 03v2, in a new session on
  different hardware with `cudnn.benchmark` on. The mean is the same (0.786 vs 0.785; per seed +0.004, +0.004, −0.007).
  This confirms the stage-3 result of §7.3.3 and shows the size of non-seed run-to-run noise (≈0.005).
- **Other metrics.** Macro AUC, ECE and the per-class sensitivities are almost the same for all three variants.
  `reflect` has the best mean NLL (0.632 vs 0.666 / 0.683) and accuracy (0.794), mostly because nv is predicted slightly
  more often (0.82). These differences are also small compared with the seed std.
- **Cost and stability.** `rot90` is the cheapest per epoch (≈0.59 min vs 0.85 for `black` and 1.14 for `reflect`, since
  it needs no arbitrary-angle bicubic rotation and no padding). But it was the least stable: its seed-42 run peaked at
  epoch 5 and stopped at epoch 10, and its NLL std is 0.087. Training time is not a selection criterion here.

---

## 9. Calibration and selective prediction of the final model `rs_08` (notebook `04v2_calibration_selective_prediction.ipynb`)

Notebook `04v2_calibration_selective_prediction.ipynb` analyses the **final model**: v2 `rs_08`, seed-42 checkpoint,
selected in §7.3 and confirmed in §8. It uses the saved logits
(`runs_v2/predictions_effb0_full_ft_v2_v2b_lesion_grouped_rs_08.csv`, one row per validation/test image with
`logit_*` and `p_*`). No retraining is needed. (Notebook 04 did the same analysis for the earlier v1 model
`imb_balanced`. It is kept as a record but not reported, because that model is not the final one.)

```mermaid
flowchart LR
    VL["validation logits"] --> FT["fit one scalar T<br/>(minimise validation NLL)"]
    FT --> T["T, fixed"]
    TL["test logits"] --> B["before: softmax(z)"]
    TL --> D["after: softmax(z / T)"]
    T --> D
    B --> CF["confidence = largest probability<br/>correct = (argmax = true class)"]
    D --> CF
    CF --> BI["15 confidence bins"]
    BI --> RE["reliability diagram"]
    BI --> EC["ECE = sum of bin share × |accuracy − confidence|"]
    CF --> SO["sort by confidence"]
    SO --> RC["risk–coverage curve, AURC"]
    B --> PS["NLL, Brier"]
    D --> PS
```

### 9.1 Reliability diagram
Test predictions are grouped into 15 equal-width bins of top-class confidence $\hat p_i = \max_k p_{ik}$.
For each bin $B_b$ we plot the accuracy $\text{acc}(B_b)$ against the mean confidence $\text{conf}(B_b)$.
A perfectly calibrated model lies on the diagonal; points below it mean over-confidence, above it under-confidence.

### 9.2 Expected Calibration Error (ECE)
$$\text{ECE} = \sum_{b=1}^{15} \frac{|B_b|}{N}\,\big|\text{acc}(B_b) - \text{conf}(B_b)\big|$$
Implemented in `ece_score()` (notebooks 03 / 03v2, §3.6), the same function used in the hyperparameter tables.

### 9.3 Temperature scaling (Guo et al., 2017)
All logits are divided by one scalar $T > 0$: $p = \text{softmax}(z / T)$. $T$ is fitted by minimising the NLL on
the **validation** set and then applied unchanged to the test set. $T > 1$ softens over-confident predictions,
$T < 1$ sharpens under-confident ones. Because dividing by $T$ does not change the argmax, **predictions, accuracy,
balanced accuracy and sensitivities are unchanged**; only the confidence values change.
We report test reliability diagram, ECE and NLL **before and after** scaling.

### 9.4 Risk–coverage curve
Test images are sorted by confidence $\hat p_i$ (most confident first). For coverage $c$ (fraction of images the
model is allowed to answer), the **risk** is the error rate on the $c$ most-confident fraction; the rest would be
referred to a dermatologist. The curve shows how much the error falls when the model abstains on its least
confident cases; the area under it (**AURC**) summarises it (lower is better). Temperature scaling changes the
ranking of images by confidence only marginally, so the curve is expected to be almost the same before and after
scaling: calibration fixes how confident the model *says* it is, not how well it ranks its own correct and wrong
answers.

### 9.5 Validity with respect to the hyperparameter comparison
- The model is fixed before this analysis; the calibration step only describes it.
- The validation set already chose the epoch and the hyperparameters and now also fits $T$. Fitting one scalar on the
  validation set is the standard procedure and does not use the test set. Validation ECE is therefore somewhat
  optimistic, so **test** ECE is the reported number.
- The test set was used once, for this model only (§7.3.5). The model is **not** re-selected based on test calibration.
- The balanced sampler trains on a uniform class mix, so the model is expected to over-predict the rare classes
  (a class-prior shift). One global $T$ cannot remove such a shift.
- Analysis, not selection: the validation logits of all v2 runs are saved (`runs_v2/val_logits_*.npz`), so the
  validation calibration of `rs_08` can be compared with the stage-1 runs that use other kinds of imbalance handling.

### 9.6 Results (notebook 04v2)
Before the analysis, the notebook checks that the saved logits reproduce the numbers in §7.3.5 (test ECE 0.063,
NLL 0.689, bal. acc 0.708) and that the val logits in the CSV match `val_logits_*_rs_08.npz` (max difference 5·10⁻⁸).

**Fitted temperature:** $T = 0.83$ (L-BFGS on $\log T$: 0.832; grid search: 0.825). Because $T < 1$, the model is
slightly **under-confident** overall: on test the mean confidence is 0.734 and the accuracy 0.744 (validation 0.737 vs
0.775). The likely cause is label smoothing 0.15. Its training target puts at most $1 - 0.15 + 0.15/7 \approx 0.87$ on
the true class, so the model learns not to go much higher: only 46 of the 999 test images fall in the top bin (> 0.933).
Dividing by $T$ leaves the argmax unchanged (checked by an assert), so the accuracy, balanced accuracy and
sensitivities in §7.3.5 stay the same.

| metric | val before | val after | **test before** | **test after** |
|---|---|---|---|---|
| ECE (15 bins) | 0.047 | 0.039 | **0.063** | **0.059** |
| MCE | 0.143 | 0.251 | 0.737* | 0.281 |
| NLL | 0.677 | 0.659 | 0.689 | 0.673 |
| Brier | 0.328 | 0.328 | 0.340 | 0.343 |
| mean confidence | 0.737 | 0.800 | 0.734 | 0.796 |
| accuracy (unchanged) | 0.775 | 0.775 | 0.744 | 0.744 |

\* MCE is the largest gap in any bin. This value comes from a bin with a single test image, so it is not meaningful.

Bootstrap 95 % CI (1,000 resamples of the test images, paired):
- test ECE before: 0.063 [0.051, 0.090];
- test ECE after: 0.059 [0.049, 0.088];
- reduction: 0.005 [−0.017, +0.023].

The interval of the reduction contains 0, so **temperature scaling gives no significant improvement**. The raw
probabilities are already about as well calibrated as one global $T$ can make them. NLL improves slightly
(0.689 → 0.673) and Brier does not change.

![Reliability diagrams](figures/calibration_reliability_test.png)

*How to read it:* a bar below the dashed line means over-confident, above it under-confident. The grey counts show how many
images are in each bin; bars with few images are unreliable. The lower half (head-only model) belongs to §10.3.

![ECE and NLL before and after temperature scaling](figures/calibration_ece_nll_test.png)

*How to read it:* for `rs_08` the ECE intervals before and after almost coincide; for the head-only model the ECE drops.

**Reliability diagram (test), `rs_08`.** The model is mis-calibrated in two opposite directions:
- *Over-confident in the middle range.* In the bins with confidence 0.33–0.67 (306 images), the accuracy is 0.05–0.12
  below the confidence (e.g. 0.60–0.67: accuracy 0.52 at confidence 0.64).
- *Under-confident at the top.* In the bins with confidence 0.73–0.93 (562 images, more than half the test set), the
  accuracy is 0.02–0.08 above the confidence (e.g. 0.87–0.93: accuracy 0.97 at confidence 0.90).
- *Over-confident again in the last bin.* The 46 images above 0.933 have accuracy 0.89 at confidence 0.95.

One $T$ moves all confidences in the same direction. $T < 1$ helps the large upper group but makes the middle group
worse (after scaling, the bins between 0.53 and 0.80 are up to 0.28 below the diagonal), so the net gain is small. This is
why the ECE hardly changes.

**Class-prior shift.** On test, the mean predicted probability is 0.47 for nv (true share 0.67) and 0.21 for mel
(true share 0.11). vasc and df are also over-predicted (0.038 and 0.033 vs 0.014 and 0.013). This is the expected
effect of the balanced sampler. After scaling, nv rises only to 0.50: one global $T$ cannot remove the shift.
Per-class corrections (vector scaling, prior correction) would have to be fitted on only 11–12 df/vasc validation
images, so we do not use them.

**Risk–coverage (test).** AURC = 0.109 before and 0.107 after scaling (E-AURC 0.073 / 0.071; oracle 0.036). The
confidence ranking is almost unchanged (Spearman ρ = 0.999), which confirms §9.4.

![Risk–coverage curves](figures/calibration_risk_coverage_test.png)

*How to read it:* moving left, the model answers fewer, more confident images; lower is better. The dotted line is the best
possible ordering for that model's errors.

| coverage | images referred | error rate | bal. accuracy | mel sensitivity (kept) | confidence threshold (T = 1) |
|---|---|---|---|---|---|
| 100 % | 0 | 0.256 | 0.708 | 0.766 (111 mel) | — |
| 90 % | 100 | 0.214 | 0.751 | 0.806 (98 mel) | 0.46 |
| 80 % | 200 | 0.168 | 0.803 | 0.824 (85 mel) | 0.55 |
| 70 % | 300 | 0.126 | 0.866 | 0.859 (71 mel) | 0.66 |
| 50 % | 499 | 0.064 | 0.907 | 0.933 (45 mel) | 0.80 |

When the least confident cases are referred, the error on the cases the model keeps falls steadily, from 0.256 to
0.064 at 50 % coverage and 0.043 at 30 %. Below 30 % it rises again (0.050 at 20 %, 0.080 at 10 %), because some of the
most confident predictions are wrong, so very low coverage brings no further gain. The referred group contains a large share of the melanomas (e.g. 26 of 111 at 80 % coverage),
so in practice these cases still reach a dermatologist.

**Validation comparison (analysis only, not selection).** These are v2 stage-1 runs with different imbalance
handling, next to `rs_08`. Each run gets its own $T$, fitted on validation; all numbers are validation numbers and
therefore optimistic.

| run | imbalance handling | label sm. | T | val bal. acc | ECE before | ECE after | NLL before | NLL after |
|---|---|---|---|---|---|---|---|---|
| base | `w_inv_sqrt` loss weights | 0 | 1.42 | 0.714 | 0.069 | 0.026 | 0.588 | 0.551 |
| imb_balanced | `w_balanced` loss weights | 0 | 1.40 | 0.742 | 0.077 | 0.031 | 0.703 | 0.663 |
| imb_sampler | balanced sampler | 0 | 1.44 | 0.759 | 0.086 | 0.032 | 0.665 | 0.626 |
| **rs_08** | balanced sampler | 0.15 | 0.83 | **0.778** | **0.047** | 0.039 | 0.677 | 0.659 |

All three runs without label smoothing are **over-confident** ($T \approx 1.4$), whatever imbalance handling they use.
`imb_sampler` differs from `rs_08` mainly in label smoothing and dropout, and it has the *worst* raw ECE (0.086).
So the better raw calibration of `rs_08` comes from **label smoothing** (and maybe the higher dropout), not from the
sampler. Label smoothing overshoots a little and makes the model under-confident at the top. After scaling, the runs
without label smoothing reach a lower validation ECE (0.026–0.032) than `rs_08` (0.039), because their
over-confidence is a simple matter of sharpness, which one $T$ can fix. The selection (§7.2) is not changed.

---

## 10. Second approach: frozen backbone, head only (notebooks `03v4_frozen_backbone_head_only.ipynb`, `04v3_calibration_frozen.ipynb`)

### 10.1 Question and design
All models of §5–§8 are fully unfrozen. Here the whole ImageNet backbone is **frozen** and only the new head
`Dropout → Linear(1280 → 7)` is trained (`freeze = "frozen"`). The backbone becomes a fixed feature extractor. The question
is how much classification performance and calibration change when only the head adapts to dermoscopy images.

| | fully unfrozen (`rs_08`, §7) | frozen, head only (this section) |
|---|---|---|
| trainable parameters | 4,016,515 (100 %) | **8,967** (0.22 %) = 1280·7 + 7 |
| backbone BatchNorm | updated (train mode) | ImageNet statistics kept (eval mode, `set_train_mode`) |
| optimiser groups | head (`lr_head`) + backbone (`lr_backbone`) | head only (`lr_head`); `lr_backbone` is not used |

Everything else is identical to `rs_08`: data and split (§1), `reflect` augmentation (§7.1), balanced sampler, dropout 0.37,
label smoothing 0.15, weight decay 1e-4, batch 64, AdamW, 1 warm-up epoch then cosine decay, max 30 epochs, early stopping
(patience 5) on validation balanced accuracy, and the same metrics (§4).

**Runs (5, on a Kaggle Tesla T4):**
1. *Stage A, head learning rate (seed 42):* `lr_head` ∈ {1e-3, 3e-3, 1e-2}. With only a linear layer to train, the best
   learning rate is usually higher than the head LR of full fine-tuning. If the best value is at the edge of the grid, the
   notebook says so.
2. *Stage B, seed check:* the best `lr_head` with seeds 1 and 2 (3 seeds, as for `rs_08`).

**Rules (fixed before the runs):** decisions are made on validation only (highest validation balanced accuracy; ties: lower
NLL). Frozen and fully unfrozen are compared on validation as mean ± std over 3 seeds, with a paired, class-stratified
bootstrap (2,000 resamples) per seed. A gap below ≈0.02, or below the seed std, counts as a tie. The seed-42 checkpoint of
the selected frozen setting is evaluated **once** on test. This reports the second approach and does not choose between
the two. Notebook 04v3 then applies the analysis of §9 unchanged: reliability diagram, ECE, temperature scaling on
validation, risk–coverage with AURC, plus a frozen-vs-unfrozen test table where each model has its own $T$.

**Checks in the code:** the notebook asserts that exactly 8,967 parameters are trainable and that the optimiser has a single
group. It also does one real training step and asserts that every backbone tensor (weights and BatchNorm running
statistics) is unchanged while the head has changed. A local DEBUG run (1 epoch, 512 / 256 images) passed all checks.

### 10.2 Results (validation)

Stage A (seed 42; `runs_v4/frozen_lr_sweep_v2b_lesion_grouped.csv`):

| run | lr_head | best epoch / run | bal. acc | macro-F1 | mel sens. | macro AUC | accuracy | NLL | ECE |
|---|---|---|---|---|---|---|---|---|---|
| **frozen_lr1e-3_s42** | **1e-3** | 8 / 13 | **0.671** | **0.530** | 0.633 | **0.930** | **0.677** | **0.941** | 0.117 |
| frozen_lr3e-3_s42 | 3e-3 | 4 / 9 | 0.654 | 0.487 | 0.624 | 0.919 | 0.634 | 1.025 | 0.081 |
| frozen_lr1e-2_s42 | 1e-2 | 2 / 7 | 0.638 | 0.491 | 0.743 | 0.915 | 0.620 | 1.127 | 0.067 |

`lr_head = 1e-3` is selected. It is the **smallest** value in the grid and the scores fall steadily as the learning rate
grows, so a smaller value (3e-4, 1e-4) might score slightly higher. Given the size of the gap below, this cannot change
the conclusion (see §12).

Frozen vs fully unfrozen (mean ± std over 3 seeds; `runs_v4/frozen_vs_full_v2b_lesion_grouped.csv`):

| approach | trainable params | bal. acc per seed (42 / 1 / 2) | mean ± std bal. acc | macro-F1 | mel sens. | macro AUC | NLL | ECE | min / epoch (T4) |
|---|---|---|---|---|---|---|---|---|---|
| fully unfrozen (`rs_08`) | 4,016,515 | 0.778 / 0.792 / 0.786 | **0.785 ± 0.007** | **0.729 ± 0.008** | **0.780 ± 0.042** | **0.952 ± 0.007** | **0.651 ± 0.027** | **0.058 ± 0.010** | 1.17 |
| frozen, head only (`lr_head` 1e-3) | 8,967 | 0.671 / 0.672 / 0.687 | 0.677 ± 0.009 | 0.537 ± 0.012 | 0.691 ± 0.052 | 0.928 ± 0.001 | 0.966 ± 0.023 | 0.108 ± 0.010 | 1.12 |

Paired, class-stratified bootstrap of validation balanced accuracy, frozen − fully unfrozen (2,000 resamples;
`runs_v4/frozen_vs_full_bootstrap_v2b_lesion_grouped.csv`):

| seed | Δ bal. acc | 95 % CI | P(frozen better) |
|---|---|---|---|
| 42 | −0.107 | [−0.162, −0.055] | 0.00 |
| 1 | −0.119 | [−0.178, −0.064] | 0.00 |
| 2 | −0.099 | [−0.157, −0.045] | 0.00 |

The gap (≈ −0.11) is about 12× the seed std, and every CI lies entirely below 0. Freezing the backbone is clearly worse.

### 10.3 Results (test, reported once) and calibration

Selected frozen model: `frozen_lr1e-3_s42`. Calibration by notebook 04v3; each model uses its own $T$, fitted on
validation.

| metric (test, 999 images) | fully unfrozen `rs_08` | frozen, head only |
|---|---|---|
| balanced accuracy | **0.708** | 0.585 |
| macro-F1 | **0.666** | 0.492 |
| accuracy | **0.744** | 0.652 |
| melanoma sensitivity | **0.766** | 0.595 |
| macro AUC | **0.953** | 0.880 |
| T (fitted on validation) | 0.83 | 0.68 |
| ECE before / after T | 0.063 / 0.059 | 0.094 / **0.048** |
| NLL before / after T | **0.689 / 0.673** | 0.997 / 0.966 |
| Brier (before T) | **0.340** | 0.474 |
| AURC before / after T | **0.109 / 0.107** | 0.152 / 0.148 |
| error at 50 % coverage (before T) | **0.064** | 0.148 |

Per-class test sensitivity of the frozen model: nv 0.70, mel 0.59, bkl 0.52, bcc 0.60, akiec 0.44, vasc 0.86 (14 images),
df 0.38 (13 images).

**Calibration of the frozen model.** Before scaling the frozen model is *under*-confident (mean confidence 0.56 vs
accuracy 0.65 on test). The fitted $T = 0.68 < 1$ sharpens the probabilities and halves the test ECE, 0.094 → 0.048
(bootstrap CI of the reduction [0.007, 0.072]: the improvement is real). After scaling its ECE is even slightly below that
of `rs_08` (0.048 vs 0.059). However, ECE only measures whether confidence matches accuracy. NLL, Brier score and AURC,
which also reward being *right*, stay much worse (0.966 vs 0.673 NLL; 0.148 vs 0.107 AURC). A well-calibrated but less
accurate model is not the better model.

The figures are in §9.6 (reliability, ECE/NLL, risk–coverage) and §7.3.5 (metrics, per class, confusion matrix). In the
risk–coverage plot the head-only model has the lower risk below about 30 % coverage (0.035 vs 0.050 at 20 %), and `rs_08` is
clearly better from there on. At 30 % coverage both models refer 70 % of the images.

Sources: `runs_v4/summary_effb0_frozen_v4_*.json`, `runs_v4/calibration_effb0_frozen_v4_*.json` (notebook 04v3).

### 10.4 Conclusion: the final model stays `rs_08`

- Freezing the ImageNet backbone costs ≈ 0.11 balanced accuracy on validation and 0.12 on test, and every other
  metric except calibrated ECE is worse. The frozen approach does **not** improve on full fine-tuning, so the reported
  test benchmarks remain those of the fully unfrozen `rs_08` model (§6.4 / §7.3.5 / §9.6).
- Macro AUC drops much less (0.928 vs 0.952 on validation) than balanced accuracy. The frozen ImageNet features still
  rank the classes reasonably well, but they do not separate the visually similar classes (mel / nv / bkl, akiec / bcc)
  well enough. The backbone has to adapt to dermoscopy images.
- This agrees with the literature. With a backbone pretrained on dermatology images (PanDerm [8]), a linear probe on
  HAM10000 comes within ≈ 2 accuracy points of full fine-tuning (0.831 vs 0.854). Our ImageNet-pretrained backbone
  loses ≈ 9 accuracy points on test (0.652 vs 0.744). Freezing is only competitive when the pretrained features come
  from the same domain.
- Freezing is **not faster per epoch** on the T4 (1.12 vs 1.17 min): data loading and the forward pass dominate, not
  the backward pass through the backbone. The frozen runs were shorter only because early stopping ended them sooner.

### 10.5 Comparison with published lesion-level results

Results from other papers are only indicative: the splits, image sizes and models differ.

| work | split | model | reported result | ours (`rs_08`, test) |
|---|---|---|---|---|
| Calibrated selective referral, *Sci. Rep.* 2026 [7] | lesion-grouped | CNN, validation-only selection, temperature scaling, selective referral | macro-F1 **0.573–0.648** (range in the preprint version), ECE 0.027–0.056 | macro-F1 **0.666**, bal. acc 0.708, ECE 0.059 after T |
| PLCRD, arXiv 2026 [9] | 5-fold, lesion-disjoint | distillation with lesion masks used during training only | bal. acc 0.764 ± 0.023, macro-F1 0.773 ± 0.018 | bal. acc 0.708, macro-F1 0.666 (single split) |

Our fully unfrozen model reaches a higher macro-F1 than the range reported for the selective-referral study [7], which
uses the same type of split and the same calibration and referral tools as §9. Its ECE after scaling (0.059) is at the
upper end of their range. [9] is higher than ours, but it adds a training-time segmentation signal and averages 5
folds, while we report one split. The split itself follows the leakage correction of Abhishek et al. [6], who showed that
images of the same lesion appear in more than one partition of DermaMNIST / HAM10000 when the split is made by image.

---

## 11. Review remarks

Remarks from the team review and how they stand:

| remark | status | details |
|---|---|---|
| The differences between settings are within noise; with 11 df and 12 vasc validation images, about ±0.055 balanced accuracy | **correct, now stated** | The standard error of v1 `base` gives ±0.056. Only `imb_none` and `lr_bb_3e-5` differ from `base` (§6.3). Seeds and bootstraps are in §7.3.3, §7.3.4, §8.2. |
| `imb_balanced` is first on validation (0.779) but 0.719 on test, with worse ECE and macro-F1 than `base` | **correct, already reported** | §6.3, §6.4. It is no longer the final model. `rs_08` vs v2 `base` on validation: macro-F1 0.729 vs 0.684 and ECE 0.047 vs 0.069 are better; NLL 0.677 vs 0.588 and macro AUC 0.943 vs 0.955 are worse. |
| Keep `base` (`w_inv_sqrt`), no label smoothing, and run 3 seeds instead of a random search | **not followed** | A random search was run, followed by 3 seeds for its top-2 settings. The final model uses the sampler and label smoothing 0.15. `base` has one seed per version, so it was never compared over 3 seeds. `rs_08` − v2 `base` = +0.064 [+0.010, +0.122], but `rs_08` − v1 `base` = +0.022 [−0.019, +0.068] contains 0. In favour of the remark: after temperature scaling, the runs without label smoothing have the lower validation ECE (0.026–0.032 vs 0.039, §9.6), and label smoothing with `w_balanced` collapses (§7.3.2). |
| Use 90° rotations and flips instead of zoom: no black corners, no lost image | **tested, tie** | §8: `rot90` 0.780 vs `reflect` 0.786; the pre-set rule keeps `reflect`. Zooming in was never used to remove the corners. `RandomResizedCrop` (0.8–1.0) is part of every variant, `rot90` included. Our 90° step equals `np.rot90` pixel for pixel. |
| `hue = 0` in `ColorJitter` | **not done** | All 48 runs use hue 0.02. The effect of hue 0 is untested. |
| `SKIP_DONE` skips runs when `freeze` changes but names and folder stay the same | **true in 03, partly solved later** | 03 checks only the run name and the checkpoint, so it skips. 03v2, 03v3 and 03v4 also compare the saved hyperparameters, so the run is repeated (with a printed notice), but it replaces the results entry, checkpoint and validation logits of the same name. Our results are not affected: v4 has its own folder, results file and run names. Use a separate `OUT_DIR` for every `freeze` setting. |

## 12. Limitations
- v1: one seed per configuration; differences below ≈0.02 balanced accuracy are not conclusive. v2 adds 3 seeds for
  the top-2 settings only.
- One-at-a-time tuning does not explore interactions (e.g. `w_balanced` together with label smoothing). v2 explores
  them partly with a small random search (8 trials) around the top-3 settings, not over the whole space.
- Very small rare classes (11–14 images of df / vasc in validation and test) make their per-class metrics unstable.
- A single validation set is used for early stopping, hyperparameter choice and temperature fitting; the more
  settings are compared on it (v2: 11 + 8 + 4 runs), the more optimistic the best validation score becomes.
- The v1-vs-v2 augmentation comparison uses one seed per setting. The conclusion rests on the consistent direction over
  11 settings, not on any single pair. The augmentation check (§8) tests the rotation variants with 3 seeds, but only for
  `rs_08`; the 11 stage-1 settings were not re-run with `rot90`, so why mirror padding hurt *them* remains open.
- The seed std covers training randomness only, not which images are in the validation set (the bootstrap covers that).
- `base` was never run with 3 seeds, and all runs use hue jitter 0.02 (§11).
- The final v2 checkpoint is the seed-42 run, which has the lowest validation score of the three `rs_08` seeds.
- None of the cited works [1]–[5] used a lesion-level HAM10000 split: [1]–[3] are general machine-learning studies
  cited for the tuning method, [4] used ISIC 2019 with 5-fold cross-validation and [5] the official ISIC 2017 split.
  Their reported numbers are therefore not directly comparable with ours. [7] and [9] use lesion-level splits, but
  with different split sizes, models and (for [9]) 5-fold averaging, so §10.5 is indicative only. For [7] the macro-F1
  range is taken from the preprint version; the full journal article was not accessible to us.
- Frozen approach (§10): the head learning-rate grid stops at its best value (1e-3, the smallest tried). A smaller
  value might add a little, but not the ≈ 0.11 needed to close the gap. Only the head was trained; unfreezing the last
  backbone blocks (`freeze = "partial"`) is studied separately by another team member.

## 13. References
1. J. Bergstra, Y. Bengio. *Random Search for Hyper-Parameter Optimization.* JMLR 13:281–305, 2012. https://jmlr.org/papers/v13/bergstra12a.html
2. H. Li, P. Chaudhari, H. Yang, M. Lam, A. Ravichandran, R. Bhotika, S. Soatto. *Rethinking the Hyperparameters for Fine-tuning.* ICLR 2020. https://arxiv.org/abs/2002.11770
3. X. Bouthillier et al. *Accounting for Variance in Machine Learning Benchmarks.* MLSys 2021. https://arxiv.org/abs/2103.03098
4. N. Gessert, M. Nielsen, M. Shaikh, R. Werner, A. Schlaefer. *Skin lesion classification using ensembles of multi-resolution EfficientNets with meta data.* MethodsX 7:100864, 2020. https://pmc.ncbi.nlm.nih.gov/articles/PMC7150512/
5. F. Perez, C. Vasconcelos, S. Avila, E. Valle. *Data Augmentation for Skin Lesion Analysis.* ISIC Skin Image Analysis Workshop (MICCAI), 2018. https://arxiv.org/abs/1809.01442
6. K. Abhishek, A. Jain, G. Hamarneh. *Investigating the Quality of DermaMNIST and Fitzpatrick17k Dermatological Image Datasets.* Scientific Data, 2025. https://arxiv.org/abs/2401.14497
7. *Calibrated selective referral for skin lesion AI on HAM10000.* Scientific Reports, 2026. https://www.nature.com/articles/s41598-026-64721-3 (preprint: *When Should Skin-Lesion AI Stay Silent? Calibrated Selective Referral on HAM10000*, Research Square, rs-9783696)
8. S. Yan et al. *A Multimodal Vision Foundation Model for Clinical Dermatology* (PanDerm). Nature Medicine, 2025. https://arxiv.org/abs/2410.15038
9. *Privileged Lesion-Context Relational Distillation for Mask-Free Skin Lesion Classification.* arXiv 2607.18773, 2026. https://arxiv.org/abs/2607.18773
