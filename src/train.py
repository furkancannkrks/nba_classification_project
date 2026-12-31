"""Ana model egitimi, hiperparametre optimizasyonu ve TSTR/TRTR kiyas modulu.

Bu modul ``src/models.py`` icindeki sizintisiz (zero data leakage)
fonksiyonlari kullanarak su dogrusal is akisini calistirir:

    1. Veri Yukleme (4 egitim rejimi + dokunulmamis gercek X_test / y_test):
       - Original_TRTR   : Gercek dengesiz X_train (18,180 satir)
       - SMOTE_Aug       : Gercek + SMOTE azinlik cogaltma (31,665 satir)
       - CTGAN_Aug       : Gercek + CTGAN azinlik cogaltma (31,665 satir)
       - CTGAN_Pure_TSTR : %100 sentetik CTGAN seti (18,180 satir - saf TSTR)

    2. Hiperparametre Optimizasyonu ve 5-Katli Capraz Dogrulama (SADECE Train):
       - Perceptron : 5-katli CV ile eta0 ve class_weight taramasi
                      -> outputs/perceptron_lr_sweep.csv
       - XGBoost    : Kat-ici SMOTE + 5-katli CV + Optuna / GridSearchCV
                      -> outputs/xgb_tuning_results.csv
                      -> outputs/xgb_cv_results.csv
       - TabNet     : Ic dogrulama (%80/%20) + erken durdurma ile mimari arama
                      -> outputs/tabnet_tuning_results.csv

    3. 12 Deneylik Anaarsiv Karsilastirmasi (3 Model x 4 Rejim -> X_test):
       - Sonuclar -> outputs/model_comparison_results.csv
       - Sampiyon modeller -> models/ (XGBoost, TabNet, Perceptron)
       - XGBoost dogal ozellik onemi -> outputs/xgb_feature_importance.csv
       - TabNet kayip (loss) gecmisi -> outputs/tabnet_loss_history.csv
       - Faz 4 gorsellestirme skorlari -> outputs/test_scores_for_plots.npz
         ve outputs/best_models_meta.json
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

try:
    from src.models import (
        RANDOM_STATE,
        build_perceptron,
        build_xgboost,
        evaluate_predictions,
        fit_tabnet_with_val,
        get_cv_splitter,
        predict_with_scores,
        save_xgb_feature_importance,
        set_global_seeds,
        tune_and_cv_xgboost,
        tune_perceptron_lr,
        tune_tabnet_architecture,
    )
except ImportError:
    from models import (
        RANDOM_STATE,
        build_perceptron,
        build_xgboost,
        evaluate_predictions,
        fit_tabnet_with_val,
        get_cv_splitter,
        predict_with_scores,
        save_xgb_feature_importance,
        set_global_seeds,
        tune_and_cv_xgboost,
        tune_perceptron_lr,
        tune_tabnet_architecture,
    )

# ---------------------------------------------------------------------------
# Sabitler (Constants)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"

# 4 Egitim rejimi: TRTR, 2 Cogaltma (Augmentation) ve Saf TSTR.
TRAIN_REGIMES = {
    "Original_TRTR": ("X_train", "y_train"),
    "SMOTE_Aug": ("X_train_smote", "y_train_smote"),
    "CTGAN_Aug": ("X_train_ctgan", "y_train_ctgan"),
    "CTGAN_Pure_TSTR": ("X_train_ctgan_tstr", "y_train_ctgan_tstr"),
}

MODEL_FAMILIES = ["Perceptron", "XGBoost", "TabNet"]


# ---------------------------------------------------------------------------
# 1) Veri Yukleme
# ---------------------------------------------------------------------------
def _read_xy(x_stem: str, y_stem: str):
    """outputs/ altindan bir X / y parquet ciftini okur."""
    X = pd.read_parquet(OUTPUT_DIR / f"{x_stem}.parquet")
    y = pd.read_parquet(OUTPUT_DIR / f"{y_stem}.parquet").iloc[:, 0]
    return X, y.astype(int).to_numpy()


def load_all_regimes():
    """4 egitim rejimini ve dokunulmamis gercek test setini yukler."""
    regimes = {
        regime_name: _read_xy(x_stem, y_stem)
        for regime_name, (x_stem, y_stem) in TRAIN_REGIMES.items()
    }
    X_test, y_test = _read_xy("X_test", "y_test")

    for regime_name, (X_reg, _) in regimes.items():
        assert list(X_reg.columns) == list(X_test.columns), (
            f"'{regime_name}' sutun sirasi X_test ile uyusmuyor!"
        )
    return regimes, X_test, y_test


# ---------------------------------------------------------------------------
# 2) Geriye Donuk Uyumluluk Yardimcilari (Faz 4 import uyumu icin)
# ---------------------------------------------------------------------------
def train_model(
    model_name: str,
    X: pd.DataFrame,
    y: np.ndarray,
    params: dict = None,
):
    """Verilen model ailesini tek bir egitim kumesi uzerinde egitir."""
    params = params or {}
    if model_name == "Perceptron":
        model = build_perceptron(**params)
        model.fit(X, y)
        return model
    if model_name == "XGBoost":
        model = build_xgboost(params)
        model.fit(X, y)
        return model
    if model_name == "TabNet":
        cfg = {"n_d": 16, "n_a": 16, "n_steps": 4, **params}
        model, _, _ = fit_tabnet_with_val(X, y, **cfg)
        return model
    raise ValueError(f"Desteklenmeyen model adi: {model_name}")


def predict(model, model_name: str, X: pd.DataFrame):
    """Tahmin etiketlerini ve olasilik/karar skorlarini dondurur."""
    return predict_with_scores(model, model_name, X)


# ---------------------------------------------------------------------------
# 3) Raporlama ve Kayit Fonksiyonlari
# ---------------------------------------------------------------------------
def to_markdown_table(results: pd.DataFrame) -> str:
    """12 satirlik karsilastirma tablosunu temiz Markdown metnine cevirir."""
    columns = [
        ("model", "Model"),
        ("regime", "Regime"),
        ("macro_f1", "Macro F1"),
        ("weighted_f1", "Weighted F1"),
        ("roc_auc_ovr_macro", "ROC-AUC"),
        ("pr_auc_ovr_macro", "PR-AUC"),
        ("recall_bench", "Rec(0)"),
        ("recall_starter", "Rec(1)"),
        ("recall_star", "Rec(2)"),
    ]
    header = "| " + " | ".join(title for _, title in columns) + " |"
    separator = (
        "|"
        + "|".join(
            ":---" if key in ("model", "regime") else "---:"
            for key, _ in columns
        )
        + "|"
    )
    rows = []
    for _, row in results.iterrows():
        cells = [
            str(row[key]) if isinstance(row[key], str) else f"{row[key]:.4f}"
            for key, _ in columns
        ]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, separator, *rows])


def save_champions_and_plot_artifacts(
    best_per_family: dict,
    all_score_arrays: dict,
    y_test: np.ndarray,
    feature_names: list,
    tuned_params_map: dict,
    cv_splitter_name: str,
    xgb_engine_name: str,
):
    """3 model ailesinin sampiyonlarini ve Faz 4 test skorlarini kaydeder.

    Faz 4 Uyumlulugu:
        * Genel Sampiyon (Macro F1: TabNet) -> models/tabnet_model.zip
          ve models/best_model_info.json icinde top-level / overall_champion
        * En iyi agac modeli (XGBoost) -> models/best_model.joblib (TreeSHAP)
          ve models/xgboost_model.joblib (best_tree_shap_model anahtari)
          ve kayip gecmisi -> outputs/tabnet_loss_history.csv
        * Sampiyon Perceptron -> models/perceptron_model.joblib
        * Tum 12 kombinasyonun test skorlari + aile bazli en iyi skorlar
          -> outputs/test_scores_for_plots.npz ve outputs/best_models_meta.json
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    saved_paths = {}

    # 1) Perceptron sampiyonu kaydi.
    perc_entry = best_per_family["Perceptron"]
    perc_path = MODELS_DIR / "perceptron_model.joblib"
    joblib.dump(perc_entry["model"], perc_path)
    saved_paths["Perceptron"] = perc_path.name

    # 2) XGBoost sampiyonu, SHAP uyumlu best_model.joblib ve ozellik onemi.
    xgb_entry = best_per_family["XGBoost"]
    xgb_best_path = MODELS_DIR / "best_model.joblib"
    xgb_named_path = MODELS_DIR / "xgboost_model.joblib"
    joblib.dump(xgb_entry["model"], xgb_best_path)
    joblib.dump(xgb_entry["model"], xgb_named_path)
    saved_paths["XGBoost"] = xgb_best_path.name

    save_xgb_feature_importance(
        xgb_entry["model"],
        feature_names,
        OUTPUT_DIR / "xgb_feature_importance.csv",
    )

    # 3) TabNet sampiyonu ve epoch bazli kayip (loss) gecmisi.
    tab_entry = best_per_family["TabNet"]
    tab_zip_str = tab_entry["model"].save_model(
        str(MODELS_DIR / "tabnet_model")
    )
    saved_paths["TabNet"] = Path(tab_zip_str).name

    loss_df = tab_entry["history_df"].copy()
    loss_df.insert(0, "regime", tab_entry["regime"])
    loss_df.insert(1, "n_d", tuned_params_map["TabNet"]["n_d"])
    loss_df.insert(2, "n_a", tuned_params_map["TabNet"]["n_a"])
    loss_df.insert(3, "n_steps", tuned_params_map["TabNet"]["n_steps"])
    loss_df.to_csv(OUTPUT_DIR / "tabnet_loss_history.csv", index=False)

    # Genel sampiyon (Macro F1 lideri) + TreeSHAP XGBoost meta bilgisi.
    overall_winner = max(
        MODEL_FAMILIES, key=lambda fam: best_per_family[fam]["macro_f1"]
    )
    champ_entry = best_per_family[overall_winner]
    champ_metrics = {
        k: round(float(v), 6) for k, v in champ_entry["metrics"].items()
    }
    champ_block = {
        "model": overall_winner,
        "train_set": champ_entry["regime"],
        "model_path": saved_paths[overall_winner],
        "selection_metric": "macro_f1",
        "hyperparameters": tuned_params_map[overall_winner],
        "test_metrics": champ_metrics,
    }
    best_info = {
        **champ_block,
        "overall_champion": champ_block,
        "best_tree_shap_model": {
            "model": "XGBoost",
            "train_set": xgb_entry["regime"],
            "model_path": xgb_best_path.name,
            "named_model_path": xgb_named_path.name,
            "purpose": (
                "Exact TreeExplainer SHAP attribution & GBDT Gain analysis"
            ),
            "hyperparameters": tuned_params_map["XGBoost"],
            "test_metrics": {
                k: round(float(v), 6) for k, v in xgb_entry["metrics"].items()
            },
        },
    }
    with open(
        MODELS_DIR / "best_model_info.json", "w", encoding="utf-8"
    ) as f_info:
        json.dump(best_info, f_info, indent=2, ensure_ascii=False)

    # 4) Faz 4 gorsellestirme icin sikistirilmis NPZ skor paketi.
    npz_payload = {"y_test": np.asarray(y_test, dtype=int)}
    npz_payload.update(all_score_arrays)

    for family in MODEL_FAMILIES:
        entry = best_per_family[family]
        reg = entry["regime"]
        npz_payload[f"best__{family}__y_pred"] = all_score_arrays[
            f"{family}__{reg}__y_pred"
        ]
        npz_payload[f"best__{family}__y_scores"] = all_score_arrays[
            f"{family}__{reg}__y_scores"
        ]

    np.savez_compressed(
        OUTPUT_DIR / "test_scores_for_plots.npz", **npz_payload
    )

    # 5) Meta veri JSON dosyasi (outputs/best_models_meta.json).
    meta = {
        "overall_champion": {
            "model": overall_winner,
            "regime": best_per_family[overall_winner]["regime"],
            "macro_f1": round(
                float(best_per_family[overall_winner]["macro_f1"]), 6
            ),
        },
        "cv_splitter": cv_splitter_name,
        "xgb_tuning_engine": xgb_engine_name,
        "regimes_available": list(TRAIN_REGIMES.keys()),
        "models": {},
    }

    for family in MODEL_FAMILIES:
        entry = best_per_family[family]
        score_kind = (
            "decision_function" if family == "Perceptron" else "predict_proba"
        )
        meta["models"][family] = {
            "best_regime": entry["regime"],
            "saved_model_file": saved_paths[family],
            "score_type": score_kind,
            "hyperparameters": tuned_params_map[family],
            "npz_best_pred_key": f"best__{family}__y_pred",
            "npz_best_scores_key": f"best__{family}__y_scores",
            "test_metrics": {
                k: round(float(v), 6) for k, v in entry["metrics"].items()
            },
        }

    with open(
        OUTPUT_DIR / "best_models_meta.json", "w", encoding="utf-8"
    ) as f_meta:
        json.dump(meta, f_meta, indent=2, ensure_ascii=False)


# ---------------------------------------------------------------------------
# 4) Ana Egitim Akisi
# ---------------------------------------------------------------------------
def run_model_training():
    """Hiperparametre optimizasyonu, CV ve 3x4=12 deney akisini calistirir."""
    set_global_seeds(RANDOM_STATE)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    regimes, X_test, y_test = load_all_regimes()
    X_orig, y_orig = regimes["Original_TRTR"]

    # 1) CV Bolucu Secimi (X_test'e kesinlikle dokunulmaz).
    cv_splits, splitter_name = get_cv_splitter(OUTPUT_DIR, X_orig, y_orig)

    # 2) Model 1 - Perceptron eta0 & class_weight 5-katli CV taramasi.
    best_perc_params, _ = tune_perceptron_lr(
        X_orig, y_orig, cv_splits, OUTPUT_DIR / "perceptron_lr_sweep.csv"
    )

    # 3) Model 2 - XGBoost kat-ici SMOTE + 5-katli CV + Optuna/GridSearchCV.
    best_xgb_params, xgb_engine, _, _ = tune_and_cv_xgboost(
        X_orig,
        y_orig,
        cv_splits,
        splitter_name,
        OUTPUT_DIR / "xgb_tuning_results.csv",
        OUTPUT_DIR / "xgb_cv_results.csv",
    )

    # 4) Model 3 - TabNet mimari taramasi (ic %80/%20 dogrulama + early stop).
    best_tabnet_cfg, _ = tune_tabnet_architecture(
        X_orig, y_orig, OUTPUT_DIR / "tabnet_tuning_results.csv"
    )

    tuned_params_map = {
        "Perceptron": {
            "eta0": best_perc_params["eta0"],
            "class_weight": (
                "None"
                if best_perc_params["class_weight"] is None
                else str(best_perc_params["class_weight"])
            ),
        },
        "XGBoost": best_xgb_params,
        "TabNet": best_tabnet_cfg,
    }

    # 5) 3 Model x 4 Egitim Rejimi = 12 Deney (TRTR, Augmentation, Pure TSTR).
    records = []
    all_score_arrays = {}
    best_per_family = {fam: {"macro_f1": -1.0} for fam in MODEL_FAMILIES}

    for family in MODEL_FAMILIES:
        for regime_name, (X_reg, y_reg) in regimes.items():
            print(
                f"\n>>> Egitiliyor: {family:<10} | Rejim: {regime_name:<16} "
                f"({len(X_reg)} satir)"
            )
            history_df = None
            if family == "Perceptron":
                model = build_perceptron(**best_perc_params)
                model.fit(X_reg, y_reg)
            elif family == "XGBoost":
                model = build_xgboost(best_xgb_params)
                model.fit(X_reg, y_reg)
            else:
                model, _, history_df = fit_tabnet_with_val(
                    X_reg, y_reg, **best_tabnet_cfg
                )

            y_pred, y_scores = predict_with_scores(model, family, X_test)
            metrics = evaluate_predictions(y_test, y_pred, y_scores)

            all_score_arrays[f"{family}__{regime_name}__y_pred"] = y_pred
            all_score_arrays[f"{family}__{regime_name}__y_scores"] = y_scores

            row = {
                "model": family,
                "regime": regime_name,
                "train_rows": len(X_reg),
                **{k: round(v, 6) for k, v in metrics.items()},
            }
            records.append(row)
            print(
                f"    Test Macro F1: {metrics['macro_f1']:.4f} | "
                f"ROC-AUC: {metrics['roc_auc_ovr_macro']:.4f} | "
                f"PR-AUC: {metrics['pr_auc_ovr_macro']:.4f}"
            )

            if metrics["macro_f1"] > best_per_family[family]["macro_f1"]:
                best_per_family[family] = {
                    "macro_f1": metrics["macro_f1"],
                    "regime": regime_name,
                    "model": model,
                    "metrics": metrics,
                    "history_df": history_df,
                }

    results_df = (
        pd.DataFrame(records)
        .sort_values("macro_f1", ascending=False)
        .reset_index(drop=True)
    )
    results_df.to_csv(
        OUTPUT_DIR / "model_comparison_results.csv", index=False
    )

    save_champions_and_plot_artifacts(
        best_per_family=best_per_family,
        all_score_arrays=all_score_arrays,
        y_test=y_test,
        feature_names=X_test.columns.tolist(),
        tuned_params_map=tuned_params_map,
        cv_splitter_name=splitter_name,
        xgb_engine_name=xgb_engine,
    )

    print("\n" + "=" * 78)
    print("12 DENEYLIK TEST SONUCLARI (3 MODEL x 4 REJIM - Macro F1 Sirali)")
    print("=" * 78)
    print(to_markdown_table(results_df))
    for family in MODEL_FAMILIES:
        b = best_per_family[family]
        print(
            f"  En iyi {family:<10}: {b['regime']:<16} "
            f"(Macro F1 = {b['macro_f1']:.4f})"
        )


if __name__ == "__main__":
    run_model_training()
