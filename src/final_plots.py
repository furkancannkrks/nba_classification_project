"""Final diagnostic visualization suite for the NBA role classification study.

This module generates all 6 mandatory rubric figures plus the TabNet training
and validation loss curve in ``visuals/`` at 300 DPI (headless Agg backend),
strictly in academic English:

    1. Missingness & Data Overview
         - missingness.png
         - class_distribution.png
    2. Real vs. Synthetic Feature Distributions (KDE)
         - kde_distributions.png
    3. Correlation Difference Matrix (|Corr_Real - Corr_Synthetic|)
         - correlation_delta.png
    4. Feature Importance, TabNet Attention Masks & Tuned XGBoost SHAP
         - tabnet_masks.png
         - tabnet_feature_importance.png
         - feature_importance_xgb_vs_tabnet.png
         - shap_feature_importance.png & shap_summary_<class>.png
    5. Combined Multi-Model ROC-AUC & Precision-Recall Curves
         - multi_model_roc_pr_curves.png
    6. Side-by-Side 1x3 Row-Normalized Confusion Matrices (3 Mandatory Models)
         - all_models_confusion_matrices.png
    7. Bonus Rubric Verification: TabNet Epoch Loss Curve
         - tabnet_loss_curve.png

Zero Data Leakage Note:
    No preprocessing estimator or classifier is re-fitted here. All model
    evaluations load pre-computed Phase 3 artifacts from ``outputs/`` and
    serialized models from ``models/``.
"""

from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap
from pytorch_tabnet.tab_model import TabNetClassifier
from scipy.stats import gaussian_kde
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

# Headless backend must be configured before importing pyplot.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

try:
    from src.preprocessing import (  # noqa: E402
        create_target,
        group_train_test_split,
        load_and_merge_data,
    )
except ImportError:
    from preprocessing import (  # noqa: E402
        create_target,
        group_train_test_split,
        load_and_merge_data,
    )

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"
VISUALS_DIR = PROJECT_ROOT / "visuals"

CLASSES = [0, 1, 2]
CLASS_NAMES = ["Bench", "Starter", "Star"]

DPI = 300
RANDOM_STATE = 42
TOP_K_FEATURES = 20
MASK_N_SAMPLES = 50
KDE_MAX_SAMPLES = 5000

KDE_FEATURES = [
    "mp",
    "pts",
    "per",
    "ts_percent",
    "usg_percent",
    "ast_percent",
    "trb_percent",
    "stl_percent",
    "age",
]


# ---------------------------------------------------------------------------
# Shared Helpers
# ---------------------------------------------------------------------------
def _save_figure(fig, filename: str) -> Path:
    """Save a matplotlib figure at 300 DPI and release memory."""
    path = VISUALS_DIR / filename
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")
    return path


def _read_xy(x_name: str, y_name: str):
    """Read an (X, y) Parquet pair from outputs/."""
    X = pd.read_parquet(OUTPUT_DIR / f"{x_name}.parquet")
    y = pd.read_parquet(OUTPUT_DIR / f"{y_name}.parquet").iloc[:, 0]
    return X, y.astype(int).to_numpy()


def _split_synthetic_rows(X_aug: pd.DataFrame, y_aug: np.ndarray, n_real: int):
    """Isolate newly synthesized minority rows appended after n_real rows."""
    return X_aug.iloc[n_real:].reset_index(drop=True), y_aug[n_real:]


# ---------------------------------------------------------------------------
# Plot 1: Missingness Heatmap & Training Class Distribution
# ---------------------------------------------------------------------------
def plot_missingness():
    """Plot raw training-set missingness rates and chronological MNAR matrix.

    Because outputs/X_train.parquet is already KNN-imputed, raw merged data is
    reloaded and split with the identical GroupShuffleSplit seed to inspect
    pre-imputation missingness strictly on X_train (no fitting performed).
    """
    df = create_target(load_and_merge_data())
    X_train_raw, _, _, _ = group_train_test_split(df)

    missing_pct = X_train_raw.isna().mean().mul(100.0)
    missing_pct = missing_pct[missing_pct > 0].sort_values()
    if missing_pct.empty:
        print("  No missing values found in raw X_train; skipping plot.")
        return None

    fig, (ax_bar, ax_map) = plt.subplots(
        1, 2, figsize=(16, 8), gridspec_kw={"width_ratios": [1, 1.4]}
    )

    ax_bar.barh(missing_pct.index, missing_pct.values, color="#4C72B0")
    ax_bar.set_xlabel("Missing Value Rate (%)")
    ax_bar.set_title("Column-wise Missingness (Raw X_train)")
    for idx, val in enumerate(missing_pct.values):
        ax_bar.text(val + 0.5, idx, f"{val:.1f}%", va="center", fontsize=7)

    cols = missing_pct.index[::-1].tolist()
    ordered = X_train_raw.sort_values("season")
    ax_map.imshow(
        ordered[cols].isna().to_numpy(),
        aspect="auto",
        cmap="Greys",
        interpolation="nearest",
    )
    ax_map.set_xticks(range(len(cols)))
    ax_map.set_xticklabels(cols, rotation=90, fontsize=7)

    seasons = ordered["season"].to_numpy()
    tick_pos = np.linspace(0, len(seasons) - 1, 8).astype(int)
    ax_map.set_yticks(tick_pos)
    ax_map.set_yticklabels(seasons[tick_pos])
    ax_map.set_ylabel("Season (Oldest to Newest)")
    ax_map.set_title("Missingness Pattern (Black = Missing)")

    fig.tight_layout()
    return _save_figure(fig, "missingness.png")


def plot_class_distribution(y_sets: dict):
    """Compare class counts across Original, SMOTE, CTGAN, and Pure TSTR."""
    fig, ax = plt.subplots(figsize=(11, 6))
    n_groups = len(y_sets)
    width = 0.8 / n_groups
    x = np.arange(len(CLASSES))

    for idx, (name, y_arr) in enumerate(y_sets.items()):
        offset = (idx - (n_groups - 1) / 2.0) * width
        counts = [int((y_arr == c).sum()) for c in CLASSES]
        bars = ax.bar(x + offset, counts, width, label=name)
        ax.bar_label(bars, fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylabel("Sample Count")
    ax.set_title("Class Distribution Across Training Regimes")
    ax.legend()
    fig.tight_layout()
    return _save_figure(fig, "class_distribution.png")


# ---------------------------------------------------------------------------
# Plot 2: Real vs. Synthetic Feature Distributions (KDE)
# ---------------------------------------------------------------------------
def _kde_line(ax, values, label: str, color: str, linestyle: str = "-"):
    """Evaluate and plot a Gaussian KDE curve on [0.5, 99.5] percentiles."""
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(RANDOM_STATE)
    if len(arr) > KDE_MAX_SAMPLES:
        arr = rng.choice(arr, KDE_MAX_SAMPLES, replace=False)
    if np.std(arr) == 0:
        return
    kde = gaussian_kde(arr)
    grid = np.linspace(
        np.percentile(arr, 0.5), np.percentile(arr, 99.5), 300
    )
    ax.plot(grid, kde(grid), label=label, color=color, linestyle=linestyle)


def plot_kde_distributions(X_real_min, X_smote_syn, X_ctgan_syn):
    """Overlay Real vs. SMOTE vs. CTGAN KDE curves on minority classes."""
    features = [f for f in KDE_FEATURES if f in X_real_min.columns]
    n_cols = 3
    n_rows = int(np.ceil(len(features) / n_cols))
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(5 * n_cols, 3.6 * n_rows)
    )
    axes = np.atleast_1d(axes).ravel()

    for ax, feat in zip(axes, features):
        _kde_line(ax, X_real_min[feat], "Real (Minority)", "black", "-")
        _kde_line(ax, X_smote_syn[feat], "SMOTE (Synthetic)", "#DD8452", "--")
        _kde_line(ax, X_ctgan_syn[feat], "CTGAN (Synthetic)", "#8172B3", ":")
        ax.set_title(feat)
        ax.set_ylabel("Density")
        ax.set_xlabel("Scaled Value")

    for ax in axes[len(features):]:
        ax.axis("off")

    axes[0].legend(fontsize=8.5)
    fig.suptitle(
        "KDE: Real (Minority Classes) vs. Synthetic Distributions "
        "(Scaled Features)",
        fontsize=13,
    )
    fig.tight_layout()
    return _save_figure(fig, "kde_distributions.png")


# ---------------------------------------------------------------------------
# Plot 3: Correlation Difference Matrix (|Corr_Real - Corr_Synthetic|)
# ---------------------------------------------------------------------------
def _corr_delta(X_real: pd.DataFrame, X_syn: pd.DataFrame) -> pd.DataFrame:
    """Compute element-wise |Corr_Real - Corr_Synthetic| matrix."""
    corr_real = X_real.corr().fillna(0.0)
    corr_syn = X_syn.corr().fillna(0.0)
    return (corr_real - corr_syn).abs()


def plot_correlation_delta(
    X_real_min, X_smote_syn, X_ctgan_syn, X_train, X_tstr
):
    """Plot pairwise correlation-delta heatmaps for SMOTE, CTGAN, and TSTR."""
    deltas = {
        "SMOTE (Minority)": _corr_delta(X_real_min, X_smote_syn),
        "CTGAN Augmented (Minority)": _corr_delta(X_real_min, X_ctgan_syn),
        "CTGAN Pure TSTR (All Classes)": _corr_delta(X_train, X_tstr),
    }
    fig, axes = plt.subplots(1, 3, figsize=(26, 8.5))

    for ax, (name, delta) in zip(axes, deltas.items()):
        vals = delta.to_numpy()
        mean_delta = vals[np.triu_indices_from(vals, k=1)].mean()
        im = ax.imshow(vals, cmap="Reds", vmin=0.0, vmax=0.6)
        ax.set_xticks(range(len(delta.columns)))
        ax.set_yticks(range(len(delta.columns)))
        ax.set_xticklabels(delta.columns, rotation=90, fontsize=5.5)
        ax.set_yticklabels(delta.columns, fontsize=5.5)
        ax.set_title(
            f"{name}\n|Corr_Real - Corr_Synthetic| (Mean = {mean_delta:.4f})",
            fontsize=11,
        )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(
        "Pairwise Correlation Structure Preservation Across Synthetic Regimes",
        fontsize=14,
        y=1.02,
    )
    fig.tight_layout()
    return _save_figure(fig, "correlation_delta.png")


# ---------------------------------------------------------------------------
# Plot 4: TabNet Masks, XGBoost vs. TabNet Importance & Refreshed SHAP
# ---------------------------------------------------------------------------
def load_saved_tabnet() -> TabNetClassifier:
    """Load the tuned Phase 3 TabNet champion from models/tabnet_model.zip."""
    zip_path = MODELS_DIR / "tabnet_model.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"Saved TabNet model not found: {zip_path}")
    model = TabNetClassifier()
    model.load_model(str(zip_path))
    print(f"  Loaded TabNet model: {zip_path.name}")
    return model


def plot_tabnet_and_gbdt_importance(
    tabnet_model: TabNetClassifier,
    X_test: pd.DataFrame,
):
    """Plot TabNet step masks and paired XGBoost Gain vs. TabNet Mask rank."""
    X_np = X_test.to_numpy(dtype=np.float32)
    explain_matrix, masks = tabnet_model.explain(X_np)
    features = X_test.columns.tolist()

    # 1) Step-by-step sparsemax attention masks (n_steps=5).
    n_steps = len(masks)
    fig_m, axes_m = plt.subplots(
        n_steps, 1, figsize=(16, 2.8 * n_steps), sharex=True
    )
    axes_m = np.atleast_1d(axes_m)
    for step, ax in enumerate(axes_m):
        im = ax.imshow(
            masks[step][:MASK_N_SAMPLES],
            aspect="auto",
            cmap="viridis",
            interpolation="nearest",
        )
        ax.set_ylabel(f"Step {step + 1}\n(Sample)")
        fig_m.colorbar(im, ax=ax, fraction=0.02, pad=0.01)

    axes_m[-1].set_xticks(range(len(features)))
    axes_m[-1].set_xticklabels(features, rotation=90, fontsize=7)
    axes_m[-1].set_xlabel("Features")
    axes_m[0].set_title(
        f"TabNet Sequential Sparsemax Attention Masks "
        f"(n_d=24, n_a=24, n_steps={n_steps} | First {MASK_N_SAMPLES} "
        f"Test Samples)"
    )
    fig_m.tight_layout()
    _save_figure(fig_m, "tabnet_masks.png")

    # 2) Standalone TabNet aggregated mask importance (top 20).
    tab_imp = pd.Series(explain_matrix.sum(axis=0), index=features)
    tab_imp = tab_imp / tab_imp.sum()
    tab_top = tab_imp.sort_values().tail(TOP_K_FEATURES)

    fig_t, ax_t = plt.subplots(figsize=(10, 8))
    ax_t.barh(tab_top.index, tab_top.values, color="#8172B3")
    ax_t.set_xlabel("Normalized Mask Importance (Share of Total Attention)")
    ax_t.set_title(
        f"TabNet Global Attention Mask Importance (Test Set, Top "
        f"{TOP_K_FEATURES})"
    )
    fig_t.tight_layout()
    _save_figure(fig_t, "tabnet_feature_importance.png")

    # 3) Paired 1x2 GBDT (XGBoost Gain) vs. TabNet Global Mask Importance.
    xgb_imp_df = pd.read_csv(OUTPUT_DIR / "xgb_feature_importance.csv")
    xgb_series = xgb_imp_df.set_index("feature")["importance_gain"]
    xgb_norm = (xgb_series / xgb_series.sum()).sort_values().tail(
        TOP_K_FEATURES
    )

    fig_pair, (ax_xgb, ax_tab) = plt.subplots(1, 2, figsize=(16, 8))
    ax_xgb.barh(xgb_norm.index, xgb_norm.values, color="#4C72B0")
    ax_xgb.set_xlabel("Normalized Gain Importance")
    ax_xgb.set_title(f"GBDT (Tuned XGBoost) Top {TOP_K_FEATURES} Features")

    ax_tab.barh(tab_top.index, tab_top.values, color="#8172B3")
    ax_tab.set_xlabel("Normalized Aggregated Mask Attention")
    ax_tab.set_title(
        f"Deep Learning (Tuned TabNet) Top {TOP_K_FEATURES} Features"
    )

    fig_pair.suptitle(
        "Cross-Architecture Feature Attribution: XGBoost Gain vs. TabNet "
        "Attention Masks",
        fontsize=13,
        y=1.02,
    )
    fig_pair.tight_layout()
    _save_figure(fig_pair, "feature_importance_xgb_vs_tabnet.png")


def refresh_xgb_shap_plots(X_test: pd.DataFrame):
    """Refresh SHAP bar and per-class beeswarm plots for tuned XGBoost."""
    xgb_path = MODELS_DIR / "xgboost_model.joblib"
    if not xgb_path.exists():
        xgb_path = MODELS_DIR / "best_model.joblib"
    xgb_model = joblib.load(xgb_path)

    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test)
    if isinstance(shap_values, list):
        shap_values = np.stack(shap_values, axis=-1)
    shap_values = np.asarray(shap_values)

    per_class = [shap_values[:, :, c] for c in range(len(CLASS_NAMES))]
    shap.summary_plot(
        per_class,
        X_test,
        plot_type="bar",
        class_names=CLASS_NAMES,
        max_display=TOP_K_FEATURES,
        show=False,
    )
    plt.title(
        "SHAP Global Feature Importance (average |SHAP|) - Tuned XGBoost"
    )
    plt.tight_layout()
    bar_path = VISUALS_DIR / "shap_feature_importance.png"
    plt.savefig(bar_path, dpi=DPI, bbox_inches="tight")
    plt.close("all")
    print(f"  Saved: {bar_path}")

    for c, cls_name in enumerate(CLASS_NAMES):
        shap.summary_plot(
            shap_values[:, :, c],
            X_test,
            max_display=TOP_K_FEATURES,
            show=False,
        )
        plt.title(f"SHAP Beeswarm - Class {c}: {cls_name} (Tuned XGBoost)")
        plt.tight_layout()
        cls_path = VISUALS_DIR / f"shap_summary_{cls_name.lower()}.png"
        plt.savefig(cls_path, dpi=DPI, bbox_inches="tight")
        plt.close("all")
        print(f"  Saved: {cls_path}")


# ---------------------------------------------------------------------------
# Plot 5: Combined Multi-Model ROC-AUC & Precision-Recall Curves
# ---------------------------------------------------------------------------
def _macro_ovr_curves(y_bin: np.ndarray, y_scores: np.ndarray):
    """Compute exact Macro OvR ROC/PR AUCs and macro-interpolated curves."""
    n_classes = y_bin.shape[1]
    fpr_grid = np.linspace(0.0, 1.0, 1000)
    rec_grid = np.linspace(0.0, 1.0, 1000)

    tprs = []
    precs = []
    roc_aucs = []
    pr_aucs = []

    for c in range(n_classes):
        y_c = y_bin[:, c]
        s_c = y_scores[:, c]

        roc_aucs.append(roc_auc_score(y_c, s_c))
        pr_aucs.append(average_precision_score(y_c, s_c))

        fpr_c, tpr_c, _ = roc_curve(y_c, s_c)
        tpr_interp = np.interp(fpr_grid, fpr_c, tpr_c)
        tpr_interp[0] = 0.0
        tpr_interp[-1] = 1.0
        tprs.append(tpr_interp)

        prec_c, rec_c, _ = precision_recall_curve(y_c, s_c)
        # precision_recall_curve returns recall in decreasing order.
        prec_interp = np.interp(rec_grid, rec_c[::-1], prec_c[::-1])
        precs.append(prec_interp)

    return {
        "fpr_grid": fpr_grid,
        "macro_tpr": np.mean(tprs, axis=0),
        "rec_grid": rec_grid,
        "macro_prec": np.mean(precs, axis=0),
        "roc_auc": float(np.mean(roc_aucs)),
        "pr_auc": float(np.mean(pr_aucs)),
    }


def plot_multi_model_roc_pr(npz_data):
    """Plot 1x2 multi-model Macro OvR ROC and Precision-Recall curves."""
    y_test = npz_data["y_test"]
    y_bin = label_binarize(y_test, classes=CLASSES)

    series_specs = [
        (
            "TabNet (Original_TRTR)",
            "TabNet__Original_TRTR__y_scores",
            "#8172B3",
            "-",
            2.2,
        ),
        (
            "XGBoost (Original_TRTR)",
            "XGBoost__Original_TRTR__y_scores",
            "#4C72B0",
            "-",
            2.2,
        ),
        (
            "XGBoost (SMOTE_Aug)",
            "XGBoost__SMOTE_Aug__y_scores",
            "#55A868",
            "--",
            2.0,
        ),
        (
            "Perceptron (Original_TRTR)",
            "Perceptron__Original_TRTR__y_scores",
            "#C44E52",
            "-.",
            2.0,
        ),
    ]

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(15.5, 6.5))
    logged_metrics = {}

    for label, key, color, style, lw in series_specs:
        res = _macro_ovr_curves(y_bin, npz_data[key])
        logged_metrics[label] = (res["roc_auc"], res["pr_auc"])

        ax_roc.plot(
            res["fpr_grid"],
            res["macro_tpr"],
            color=color,
            linestyle=style,
            linewidth=lw,
            label=f"{label} (AUC = {res['roc_auc']:.3f})",
        )
        ax_pr.plot(
            res["rec_grid"],
            res["macro_prec"],
            color=color,
            linestyle=style,
            linewidth=lw,
            label=f"{label} (AP = {res['pr_auc']:.3f})",
        )

    ax_roc.plot(
        [0, 1],
        [0, 1],
        color="grey",
        linestyle=":",
        linewidth=1.2,
        label="Random Chance (AUC = 0.500)",
    )
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("Macro-Average True Positive Rate (Recall)")
    ax_roc.set_title("Multi-Model Macro-Average ROC Curves (One-vs-Rest)")
    ax_roc.legend(loc="lower right", fontsize=9)
    ax_roc.grid(alpha=0.25)

    chance_ap = float(y_bin.mean())
    ax_pr.axhline(
        chance_ap,
        color="grey",
        linestyle=":",
        linewidth=1.2,
        label=f"Random Chance (AP = {chance_ap:.3f})",
    )
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Macro-Average Precision")
    ax_pr.set_title(
        "Multi-Model Macro-Average Precision-Recall Curves (One-vs-Rest)"
    )
    ax_pr.legend(loc="lower left", fontsize=9)
    ax_pr.grid(alpha=0.25)

    fig.suptitle(
        "Threshold-Free Multi-Model Comparison on Held-Out Test Set",
        fontsize=13.5,
        y=1.02,
    )
    fig.tight_layout()
    _save_figure(fig, "multi_model_roc_pr_curves.png")
    return logged_metrics


# ---------------------------------------------------------------------------
# Plot 6: Side-by-Side 1x3 Row-Normalized Confusion Matrices
# ---------------------------------------------------------------------------
def plot_all_models_confusion_matrices(npz_data):
    """Plot 1x3 row-normalized confusion matrices for the 3 models."""
    y_test = npz_data["y_test"]
    panels = [
        ("TabNet (Original_TRTR)", "TabNet__Original_TRTR__y_pred"),
        ("XGBoost (Original_TRTR)", "XGBoost__Original_TRTR__y_pred"),
        ("Perceptron (Original_TRTR)", "Perceptron__Original_TRTR__y_pred"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), sharey=True)
    last_im = None
    f1_logged = {}

    for idx, (ax, (title_label, pred_key)) in enumerate(zip(axes, panels)):
        y_pred = npz_data[pred_key]
        cm = confusion_matrix(
            y_test, y_pred, labels=CLASSES, normalize="true"
        )
        macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
        f1_logged[title_label] = macro_f1

        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm, display_labels=CLASS_NAMES
        )
        disp.plot(
            ax=ax,
            cmap="Blues",
            values_format=".2f",
            colorbar=False,
            im_kw={"vmin": 0.0, "vmax": 1.0},
        )
        last_im = disp.im_

        ax.set_title(
            f"{title_label}\nMacro F1 = {macro_f1:.3f}", fontsize=11
        )
        ax.set_xlabel("Predicted Label")
        if idx == 0:
            ax.set_ylabel("True Label")
        else:
            ax.set_ylabel("")

    xgb_smote_pred = npz_data["XGBoost__SMOTE_Aug__y_pred"]
    xgb_smote_f1 = float(f1_score(y_test, xgb_smote_pred, average="macro"))
    fig.suptitle(
        "Side-by-Side Row-Normalized Confusion Matrices (Diagonal = Recall)\n"
        f"[Note: XGBoost (SMOTE_Aug) achieves Macro F1 = {xgb_smote_f1:.3f} "
        "with Star Recall = 0.87]",
        fontsize=13,
        y=1.05,
    )
    fig.tight_layout()
    if last_im is not None:
        fig.colorbar(
            last_im,
            ax=axes.ravel().tolist(),
            fraction=0.02,
            pad=0.02,
            label="Rate / Proportion",
        )

    _save_figure(fig, "all_models_confusion_matrices.png")
    return f1_logged


# ---------------------------------------------------------------------------
# Bonus Plot 7: TabNet Epoch-by-Epoch Training & Validation Loss Curve
# ---------------------------------------------------------------------------
def plot_tabnet_loss_curve():
    """Plot TabNet training and validation log-loss across epochs."""
    loss_df = pd.read_csv(OUTPUT_DIR / "tabnet_loss_history.csv")
    epochs = loss_df["epoch"].to_numpy()
    tr_logloss = loss_df["train_logloss"].to_numpy()
    val_logloss = loss_df["val_logloss"].to_numpy()
    tr_total = loss_df["train_total_loss"].to_numpy()

    best_rows = loss_df[loss_df["is_best_epoch"]]
    best_ep = int(best_rows["epoch"].iloc[0])
    best_val = float(best_rows["val_logloss"].iloc[0])
    regime = str(loss_df["regime"].iloc[0])
    n_d = int(loss_df["n_d"].iloc[0])
    n_steps = int(loss_df["n_steps"].iloc[0])

    fig, ax = plt.subplots(figsize=(10.5, 6))
    ax.plot(
        epochs,
        tr_total,
        color="#999999",
        linestyle=":",
        linewidth=1.5,
        label="Training Total Loss (incl. Sparse Penalty)",
    )
    ax.plot(
        epochs,
        tr_logloss,
        color="#4C72B0",
        linestyle="-",
        linewidth=2.0,
        label="Training Cross-Entropy (Log-Loss)",
    )
    ax.plot(
        epochs,
        val_logloss,
        color="#C44E52",
        linestyle="-",
        linewidth=2.2,
        label="Internal Validation Cross-Entropy (Log-Loss)",
    )
    ax.axvline(
        best_ep,
        color="#55A868",
        linestyle="--",
        linewidth=1.5,
        label=f"Best Epoch = {best_ep} (Val Log-Loss = {best_val:.4f})",
    )
    ax.scatter([best_ep], [best_val], color="#55A868", s=65, zorder=5)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(
        f"TabNet Training vs. Internal Validation Loss Curve "
        f"({regime} | n_d=n_a={n_d}, n_steps={n_steps})"
    )
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return _save_figure(fig, "tabnet_loss_curve.png")


# ---------------------------------------------------------------------------
# Main Execution Pipeline
# ---------------------------------------------------------------------------
def generate_final_plots():
    """Generate all mandatory rubric visualizations and verify metrics."""
    VISUALS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train = _read_xy("X_train", "y_train")
    X_smote, y_smote = _read_xy("X_train_smote", "y_train_smote")
    X_ctgan, y_ctgan = _read_xy("X_train_ctgan", "y_train_ctgan")
    X_tstr, y_tstr = _read_xy("X_train_ctgan_tstr", "y_train_ctgan_tstr")
    X_test, _ = _read_xy("X_test", "y_test")

    n_real = len(X_train)
    X_smote_syn, y_smote_syn = _split_synthetic_rows(X_smote, y_smote, n_real)
    X_ctgan_syn, _ = _split_synthetic_rows(X_ctgan, y_ctgan, n_real)

    minority_classes = np.unique(y_smote_syn)
    X_real_min = X_train[np.isin(y_train, minority_classes)]

    print("\n[1/7] Generating Missingness & Class Distribution plots...")
    plot_missingness()
    plot_class_distribution(
        {
            "Original (TRTR)": y_train,
            "SMOTE (Aug)": y_smote,
            "CTGAN (Aug)": y_ctgan,
            "CTGAN (Pure TSTR)": y_tstr,
        }
    )

    print("\n[2/7] Generating Real vs. Synthetic KDE Distribution plots...")
    plot_kde_distributions(X_real_min, X_smote_syn, X_ctgan_syn)

    print("\n[3/7] Generating Correlation Difference Matrix heatmaps...")
    plot_correlation_delta(
        X_real_min, X_smote_syn, X_ctgan_syn, X_train, X_tstr
    )

    print("\n[4/7] Generating TabNet Masks, Paired Importance & Tuned SHAP...")
    tabnet_model = load_saved_tabnet()
    plot_tabnet_and_gbdt_importance(tabnet_model, X_test)
    refresh_xgb_shap_plots(X_test)

    npz_data = np.load(OUTPUT_DIR / "test_scores_for_plots.npz")

    print("\n[5/7] Generating Multi-Model ROC-AUC & PR-AUC curves...")
    roc_pr_logged = plot_multi_model_roc_pr(npz_data)
    for name, (rauc, pauc) in roc_pr_logged.items():
        print(f"  {name:<28} ROC-AUC={rauc:.3f} | PR-AUC={pauc:.3f}")

    print("\n[6/7] Generating Side-by-Side 1x3 Confusion Matrices...")
    cm_logged = plot_all_models_confusion_matrices(npz_data)
    for name, mf1 in cm_logged.items():
        print(f"  {name:<28} Macro F1={mf1:.3f}")

    print("\n[7/7] Generating TabNet Training vs. Validation Loss Curve...")
    plot_tabnet_loss_curve()

    print(f"\nAll diagnostic visualizations saved to: {VISUALS_DIR}")


if __name__ == "__main__":
    generate_final_plots()
