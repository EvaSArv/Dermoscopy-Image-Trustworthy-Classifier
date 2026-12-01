"""Figures for methodology.md, drawn from the saved predictions (no training, no model selection).

Run from the project folder:  python make_figures.py   ->  figures/*.png
ece_score / reliability_bins / risk_coverage / aurc are the functions of notebook 04v2 (cells 4 and 16).
Every recomputed number is asserted against the saved JSON files before anything is drawn.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
SPLIT = "v2b_lesion_grouped"
CLASSES = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]
K, MEL, N_BINS = len(CLASSES), 1, 15
INK, MUTED, GRID = "#191919", "#666666", "#e4e3df"

MODELS = {   # colour follows the model in every figure
    "full": dict(label="fully unfrozen (rs_08)", color="#2a78d6", dir="runs_v2",
                 tag=f"effb0_full_ft_v2_{SPLIT}_rs_08"),
    "head": dict(label="backbone frozen, head only", color="#eb6834", dir="runs_v4",
                 tag=f"effb0_frozen_v4_{SPLIT}_frozen_lr1e-3_s42"),
}

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "figure.facecolor": "white", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID,
                     "axes.edgecolor": "#b5b4ae", "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 10, "axes.titlesize": 10})


# ---- helpers (notebook 04v2) ---------------------------------------------------------------
def softmax(z, T=1.0):
    z = z / T
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)

def reliability_bins(probs, labels, n_bins=N_BINS):
    conf, correct = probs.max(1), (probs.argmax(1) == labels).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        rows.append({"lo": lo, "hi": hi, "n": int(m.sum()),
                     "acc": correct[m].mean() if m.any() else np.nan,
                     "conf": conf[m].mean() if m.any() else np.nan})
    return pd.DataFrame(rows)

def ece_score(probs, labels):
    b = reliability_bins(probs, labels)
    b = b[b["n"] > 0]
    return float((b["n"] / b["n"].sum() * (b["acc"] - b["conf"]).abs()).sum())

def nll(probs, labels):
    return float(-np.log(probs[np.arange(len(labels)), labels]).mean())

def risk_coverage(probs, labels):
    conf, err = probs.max(1), (probs.argmax(1) != labels).astype(float)
    order = np.argsort(-conf, kind="stable")
    n = np.arange(1, len(labels) + 1)
    return n / len(labels), np.cumsum(err[order]) / n, np.cumsum(np.sort(err)) / n

def aurc(risk):
    return float(risk.mean())

def save(fig, name):
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("saved figures/" + name)


# ---- load and check against the saved JSONs -------------------------------------------------
def load_models():
    for key, m in MODELS.items():
        d = ROOT / m["dir"]
        preds = pd.read_csv(d / f"predictions_{m['tag']}.csv")
        t = preds[preds["split"] == "test"]
        m["z"], m["y"] = t[[f"logit_{c}" for c in CLASSES]].to_numpy(np.float64), t["label"].to_numpy()
        m["cal"] = json.load(open(d / f"calibration_{m['tag']}.json", encoding="utf-8"))
        m["test"] = json.load(open(d / f"summary_{m['tag']}.json", encoding="utf-8"))["test"]
        m["T"] = m["cal"]["temperature"]
        m["p"] = {"before": softmax(m["z"]), "after": softmax(m["z"], m["T"])}
        for when, p in m["p"].items():
            ref = next(v for k, v in m["cal"]["metrics"].items() if k.startswith(f"test|{when}"))
            got = {"ECE": ece_score(p, m["y"]), "NLL": nll(p, m["y"]),
                   "bal. accuracy": balanced_accuracy_score(m["y"], p.argmax(1)),
                   "AURC": aurc(risk_coverage(p, m["y"])[1])}
            ref = {**ref, "AURC": m["cal"]["risk_coverage_test"][when]["AURC"]}
            for k, v in got.items():
                assert abs(v - ref[k]) < 1e-4, (key, when, k, v, ref[k])
            m[when] = got
            print(f"{key:5s} {when:6s} " + "  ".join(f"{k} {v:.3f}" for k, v in got.items()) + "  = saved JSON")
        assert abs(m["test"]["bal_acc"] - m["before"]["bal. accuracy"]) < 1e-6


# ---- figures ----------------------------------------------------------------------------------
def fig_reliability():
    fig = plt.figure(figsize=(9.4, 11))
    outer = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.22)
    axes = np.empty((4, 2), dtype=object)
    for r in range(2):
        for c in range(2):
            inner = outer[r, c].subgridspec(2, 1, height_ratios=[4, 1.1], hspace=0.1)
            axes[2 * r, c] = fig.add_subplot(inner[0])
            axes[2 * r + 1, c] = fig.add_subplot(inner[1], sharex=axes[2 * r, c])
            axes[2 * r, c].tick_params(labelbottom=False)
    for r, m in enumerate(MODELS.values()):
        for c, when in enumerate(["before", "after"]):
            b = reliability_bins(m["p"][when], m["y"])
            x, w, ok = (b["lo"] + b["hi"]) / 2, 0.9 / N_BINS, b["n"] > 0
            ax, ah = axes[2 * r, c], axes[2 * r + 1, c]
            ax.bar(x[ok], b["acc"][ok], width=w, color=m["color"], label="accuracy in the bin")
            ax.plot(b["conf"][ok], b["conf"][ok], "o", ms=5, mfc="white", mec=INK, mew=1.1, label="mean confidence in the bin")
            ax.plot([0, 1], [0, 1], "--", color=MUTED, lw=1, label="perfect calibration")
            ax.set(xlim=(0, 1), ylim=(0, 1.02), ylabel="accuracy")
            tt = "before scaling (T = 1)" if when == "before" else f"after scaling (T = {m['T']:.2f})"
            ax.set_title(f"{m['label']} — {tt}\nECE {m[when]['ECE']:.3f}   NLL {m[when]['NLL']:.3f}", loc="left")
            if c == 0:
                ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower left", bbox_to_anchor=(-0.02, 1.12))
            ah.bar(x, b["n"], width=w, color="#b5b4ae")
            ah.set_ylim(0, 330)
            for xi, n in zip(x[ok], b["n"][ok]):
                ah.text(xi, n + 8, str(n), ha="center", va="bottom", fontsize=6.5, color=MUTED)
            ah.set_ylabel("images")
            ah.set_xlabel("confidence (largest predicted probability)", fontsize=9)
    fig.suptitle("Reliability diagrams, test set (999 images, 15 bins)", x=0.125, y=0.955, ha="left", fontsize=12)
    save(fig, "calibration_reliability_test.png")

def fig_ece_nll():
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 2.7), sharey=True, gridspec_kw={"wspace": 0.12})
    ypos = {"full": 1, "head": 0}
    for key, m in MODELS.items():
        ci = m["cal"]["test_ece_bootstrap_ci95"]
        for when, dy, mfc in [("before", 0.16, "white"), ("after", -0.16, m["color"])]:
            y, e = ypos[key] + dy, m[when]["ECE"]
            lo, hi = ci[f"test ECE {when}"]["CI 2.5%"], ci[f"test ECE {when}"]["CI 97.5%"]
            axes[0].plot([lo, hi], [y, y], color=m["color"], lw=2, solid_capstyle="round")
            axes[0].plot(e, y, "o", ms=8, mfc=mfc, mec=m["color"], mew=1.8)
            axes[0].text(hi + 0.003, y, f"{e:.3f}  {when}", va="center", fontsize=8.5)
            v = m[when]["NLL"]
            axes[1].plot(v, y, "o", ms=8, mfc=mfc, mec=m["color"], mew=1.8)
            axes[1].text(v + 0.018, y, f"{v:.3f}  {when}", va="center", fontsize=8.5)
    axes[0].set(xlim=(0, 0.175), ylim=(-0.5, 1.5), yticks=[1, 0], yticklabels=[m["label"] for m in MODELS.values()])
    axes[0].tick_params(axis="y", labelcolor=INK, length=0)
    axes[1].tick_params(axis="y", length=0)
    axes[1].set_xlim(0.6, 1.2)
    axes[0].set_title("ECE (bar = bootstrap 95 % CI), lower is better", loc="left")
    axes[1].set_title("NLL, lower is better", loc="left")
    for a in axes:
        a.grid(axis="y", visible=False)
    fig.suptitle("Effect of temperature scaling, test set (open = before, filled = after)", x=0.125, y=1.08, ha="left", fontsize=12)
    save(fig, "calibration_ece_nll_test.png")

def fig_risk_coverage():
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    for m in MODELS.values():
        for when, ls, lw in [("before", "-", 2), ("after", (0, (4, 2)), 1.3)]:
            cov, risk, oracle = risk_coverage(m["p"][when], m["y"])
            ax.plot(cov, risk, color=m["color"], ls=ls, lw=lw, alpha=1 if when == "before" else 0.75,
                    label=f"{m['label']}, {when} T (AURC {m[when]['AURC']:.3f})")
        ax.plot(cov, oracle, color=m["color"], ls=":", lw=1.2, label=f"oracle for this model (AURC {aurc(oracle):.3f})")
    ax.set(xlim=(0, 1), ylim=(0, 0.4), xlabel="coverage (share of test images the model answers)",
           ylabel="risk (error rate on the answered images)")
    ax.axvspan(0, 0.1, color="#b5b4ae", alpha=0.25, lw=0)
    ax.text(0.105, 0.385, "shaded: fewer than 100 images, unstable (rs_08 starts at risk 1, cut off)", fontsize=7.5,
            color=MUTED, va="center")
    ax.set_title("Risk–coverage curves, test set", loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.1, 0.94))
    save(fig, "calibration_risk_coverage_test.png")

def grouped_barh(ax, names, values, xlim=(0, 1.12)):
    h = 0.36
    y = np.arange(len(names))[::-1]
    for (m, vals), dy in zip(values, [h / 2 + 0.02, -h / 2 - 0.02]):
        ax.barh(y + dy, vals, height=h, color=m["color"], label=m["label"])
        for yi, v in zip(y + dy, vals):
            ax.text(v + 0.012, yi, f"{v:.3f}", va="center", fontsize=8)
    ax.set(yticks=y, yticklabels=names, xlim=xlim, xticks=np.arange(0, 1.01, 0.2))
    ax.tick_params(axis="y", labelcolor=INK, length=0)
    ax.grid(axis="y", visible=False)

def fig_metrics():
    keys = {"bal_acc": "balanced accuracy", "macro_f1": "macro-F1", "acc": "accuracy",
            "mel_sens": "melanoma sensitivity", "macro_auc": "macro AUC"}
    fig, ax = plt.subplots(figsize=(7.6, 3.7))
    grouped_barh(ax, list(keys.values()), [(m, [m["test"][k] for k in keys]) for m in MODELS.values()])
    ax.set_title("Classification metrics, test set (higher is better)", loc="left", fontsize=12, pad=26)
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="lower left", bbox_to_anchor=(-0.01, 1.0))
    save(fig, "metrics_summary_test.png")

def fig_per_class():
    n = np.bincount(MODELS["full"]["y"], minlength=K)
    names = [f"{c} (n = {k})" for c, k in zip(CLASSES, n)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, pre, title in zip(axes, ["sens", "spec"], ["Sensitivity", "Specificity (one class vs the rest)"]):
        grouped_barh(ax, names, [(m, [m["test"][f"{pre}_{c}"] for c in CLASSES]) for m in MODELS.values()])
        ax.set_title(title, loc="left")
    axes[0].legend(frameon=False, fontsize=8.5, ncol=2, loc="lower left", bbox_to_anchor=(-0.01, 1.06))
    fig.suptitle("Per-class sensitivity and specificity, test set", x=0.125, y=1.06, ha="left", fontsize=12)
    save(fig, "metrics_per_class_test.png")

def fig_confusion():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, m in zip(axes, MODELS.values()):
        cm = confusion_matrix(m["y"], m["p"]["before"].argmax(1), labels=range(K))
        share = cm / cm.sum(1, keepdims=True)
        assert np.allclose(np.diag(share), [m["test"][f"sens_{c}"] for c in CLASSES])
        im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
        for i in range(K):
            for j in range(K):
                ax.text(j, i, f"{share[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=7.5,
                        color="white" if share[i, j] > 0.55 else INK)
        ax.set(xticks=range(K), yticks=range(K), xticklabels=CLASSES, yticklabels=CLASSES, xlabel="predicted class")
        ax.set_title(f"{m['label']} — balanced accuracy {m['test']['bal_acc']:.3f}", loc="left")
        ax.grid(False)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    axes[0].set_ylabel("true class")
    fig.colorbar(im, ax=axes, fraction=0.022, pad=0.015, label="share of the true class (row)")
    fig.suptitle("Confusion matrices, test set (row share, image count in brackets)", x=0.125, y=0.97, ha="left", fontsize=12)
    save(fig, "metrics_confusion_test.png")

def fig_v1_forest(n_boot=2000, seed=0):
    """Paired, class-stratified bootstrap of validation balanced accuracy: every v1 run vs v1 base."""
    names = ["imb_balanced", "imb_sampler", "ls_0.1", "wd_1e-2", "dropout_0.4", "lr_same_3e-4", "lr_bb_3e-4",
             "bs_32", "imb_none", "lr_bb_3e-5"]
    def hit(name):
        z = np.load(ROOT / "runs" / f"val_logits_{SPLIT}_{name}.npz")
        return (z["logits"].argmax(1) == z["labels"]).astype(float), z["labels"]
    base, y = hit("base")
    idx = [np.where(y == c)[0] for c in range(K)]
    rng = np.random.default_rng(seed)
    draws = [[rng.choice(i, len(i)) for i in idx] for _ in range(n_boot)]
    sens = np.array([base[i].mean() for i in idx])
    half = 1.96 * np.sqrt((sens * (1 - sens) / [len(i) for i in idx]).sum()) / K
    rows = []
    for name in names:
        d = hit(name)[0] - base
        bs = np.array([np.mean([d[s].mean() for s in draw]) for draw in draws])
        rows.append((name, np.mean([d[i].mean() for i in idx]), *np.percentile(bs, [2.5, 97.5])))
    t = pd.DataFrame(rows, columns=["run", "delta", "lo", "hi"])
    print(t.round(3).to_string(index=False), f"\nbase: single-model 95 % half-width = {half:.3f}")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.axvline(0, color=INK, lw=1)
    for i, r in enumerate(t.itertuples()):
        yy, clear = len(t) - 1 - i, r.lo > 0 or r.hi < 0
        col = "#2a78d6" if clear else "#8f8e88"
        ax.plot([r.lo, r.hi], [yy, yy], color=col, lw=2, solid_capstyle="round")
        ax.plot(r.delta, yy, "o", ms=8, color=col, mec="white", mew=1.2)
        ax.text(0.093, yy, f"{r.delta + 0.0 if abs(r.delta) >= 5e-4 else 0.0:+.3f}  [{r.lo:+.3f}, {r.hi:+.3f}]", va="center", fontsize=8.5)
    ax.plot([], [], "o-", color="#2a78d6", lw=2, label="95 % CI excludes 0")
    ax.plot([], [], "o-", color="#8f8e88", lw=2, label="95 % CI contains 0")
    ax.set(yticks=range(len(t)), yticklabels=t["run"][::-1], xlim=(-0.1, 0.09),
           xlabel="Δ validation balanced accuracy vs v1 base (paired bootstrap, 2,000 resamples)")
    ax.tick_params(axis="y", labelcolor=INK, length=0)
    ax.grid(axis="y", visible=False)
    ax.set_title("v1 runs vs base: which differences exceed validation noise?", loc="left", fontsize=12, pad=26)
    ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="lower left", bbox_to_anchor=(-0.01, 1.0))
    save(fig, "metrics_v1_vs_base_bootstrap_val.png")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    load_models()
    for f in (fig_reliability, fig_ece_nll, fig_risk_coverage, fig_metrics, fig_per_class, fig_confusion, fig_v1_forest):
        f()
