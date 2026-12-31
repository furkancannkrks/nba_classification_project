"""Model kurucu, hiperparametre optimizasyonu, CV ve degerlendirme modulu.

Bu modul rubrikte zorunlu kilinan 3 farkli model ailesini, hiperparametre
optimizasyonunu ve sizintisiz (zero data leakage) degerlendirme mantigini
duz (flat) ve savunmada kolay aciklanabilir fonksiyonlarla icerir:

    1. Perceptron (Baseline dogrusal siniflandirici - ogrenme orani [eta0]
       ve sinif agirligi [class_weight] 5-katli CV taramasi ile)
    2. XGBoost (5-katli CV + kat-ici [in-fold] SMOTE + Optuna veya
       GridSearchCV hiperparametre optimizasyonu)
    3. TabNet (Dikkat maskeli derin ogrenme - (n_d, n_a, n_steps) mimari
       taramasi, erken durdurma ve epoch bazli kayip [loss] gecmisi kaydi)

KRITIK KURAL (Sifir Veri Sizintisi):
    * X_test / y_test hicbir CV, hiperparametre secimi, ogrenme orani
      taramasi veya erken durdurma (early stopping) adiminda KULLANILMAZ.
    * 5-katli CV sirasinda SMOTE yalnizca egitim katina (train fold)
      uygulanir; dogrulama katina (validation fold) ASLA uygulanmaz.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.linear_model import Perceptron
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedGroupKFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.preprocessing import label_binarize
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Sabitler (Constants)
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
CLASSES = [0, 1, 2]  # 0: Bench, 1: Starter, 2: Star
CV_SPLITS = 5

PERCEPTRON_ETA_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
PERCEPTRON_CW_GRID = [None, "balanced"]

# TabNet mimari taramasi: (n_d, n_a, n_steps) kombinasyonlari.
TABNET_CONFIGS = [
    (8, 8, 3),
    (16, 16, 4),
    (24, 24, 5),
]
TABNET_MAX_EPOCHS = 80
TABNET_PATIENCE = 15
TABNET_VAL_SIZE = 0.20


# ---------------------------------------------------------------------------
# 1) Ortak Degerlendirme ve CV Yardimcilari
# ---------------------------------------------------------------------------
def set_global_seeds(seed: int = RANDOM_STATE):
    """Tekrarlanabilirlik icin numpy ve PyTorch tohumlarini sabitler."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_cv_splitter(output_dir: Path, X: pd.DataFrame, y: np.ndarray):
    """outputs/ altinda groups_train varsa grup bazli, yoksa katmanli CV secer.

    Aciklama:
        preprocessing.py degistirilmeden once outputs/ dizininde groups_train
        dosyasi kontrol edilir. Mevcutsa oyuncu bazli StratifiedGroupKFold,
        yoksa sinif oranlarini koruyan StratifiedKFold kullanilir ve secim
        acikca terminale yazdirilir.
    """
    group_parquet = output_dir / "groups_train.parquet"
    group_csv = output_dir / "groups_train.csv"

    if group_parquet.exists():
        groups = pd.read_parquet(group_parquet).iloc[:, 0].to_numpy()
        splitter = StratifiedGroupKFold(n_splits=CV_SPLITS)
        name = f"StratifiedGroupKFold(n_splits={CV_SPLITS})"
        print(f"[CV] groups_train bulundu -> {name} kullaniliyor.")
        splits = list(splitter.split(X, y, groups=groups))
        return splits, name

    if group_csv.exists():
        groups = pd.read_csv(group_csv).iloc[:, 0].to_numpy()
        splitter = StratifiedGroupKFold(n_splits=CV_SPLITS)
        name = f"StratifiedGroupKFold(n_splits={CV_SPLITS})"
        print(f"[CV] groups_train.csv bulundu -> {name} kullaniliyor.")
        splits = list(splitter.split(X, y, groups=groups))
        return splits, name

    splitter = StratifiedKFold(
        n_splits=CV_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    name = (
        f"StratifiedKFold(n_splits={CV_SPLITS}, shuffle=True, "
        f"random_state={RANDOM_STATE})"
    )
    print(f"[CV] groups_train bulunamadi -> {name} kullaniliyor.")
    splits = list(splitter.split(X, y))
    return splits, name


def predict_with_scores(model, model_name: str, X: pd.DataFrame):
    """Tahmin etiketlerini ve surekli sinif skorlarini (3 sutun) dondurur.

    * XGBoost ve TabNet -> predict_proba(X) (sinif olasiliklari)
    * Perceptron        -> decision_function(X) (hiperduzlem uzaklik skorlari)
    """
    if model_name == "TabNet":
        X_in = X.to_numpy(dtype=np.float32)
    else:
        X_in = X

    y_pred = np.asarray(model.predict(X_in)).astype(int)
    if hasattr(model, "predict_proba"):
        y_scores = np.asarray(model.predict_proba(X_in), dtype=float)
    else:
        y_scores = np.asarray(model.decision_function(X_in), dtype=float)
    return y_pred, y_scores


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_scores: np.ndarray,
) -> dict:
    """Tum modeller icin birlesik cok-metrikli degerlendirme fonksiyonu.

    Perceptron uyumlulugu (One-vs-Rest ikili hesap):
        Perceptron olasilik (predict_proba) yerine isaretli karar skoru
        (decision_function) uretir ve satir toplamlari 1'e esit degildir.
        Hedefi label_binarize ile 3 ikili sutuna ayirip her sinif icin ayri
        ROC-AUC ve PR-AUC (Average Precision) hesaplayarak ortalamasini almak
        (Macro OvR) hem olasilik hem karar skorlari icin matematiksel olarak
        tam (exact) sonuc verir ve olasilik-toplami hatasini onler.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    y_true_bin = label_binarize(y_true_arr, classes=CLASSES)

    roc_per_class = [
        roc_auc_score(y_true_bin[:, c], y_scores[:, c])
        for c in range(len(CLASSES))
    ]
    pr_per_class = [
        average_precision_score(y_true_bin[:, c], y_scores[:, c])
        for c in range(len(CLASSES))
    ]
    recalls = recall_score(
        y_true_arr, y_pred_arr, labels=CLASSES, average=None, zero_division=0
    )

    return {
        "macro_f1": float(f1_score(y_true_arr, y_pred_arr, average="macro")),
        "weighted_f1": float(
            f1_score(y_true_arr, y_pred_arr, average="weighted")
        ),
        "roc_auc_ovr_macro": float(np.mean(roc_per_class)),
        "pr_auc_ovr_macro": float(np.mean(pr_per_class)),
        "recall_bench": float(recalls[0]),
        "recall_starter": float(recalls[1]),
        "recall_star": float(recalls[2]),
        "macro_precision": float(
            precision_score(
                y_true_arr, y_pred_arr, average="macro", zero_division=0
            )
        ),
        "macro_recall": float(
            recall_score(
                y_true_arr, y_pred_arr, average="macro", zero_division=0
            )
        ),
    }


# ---------------------------------------------------------------------------
# 2) Model 1: Baseline Perceptron (eta0 Ogrenme Orani CV Taramasi)
# ---------------------------------------------------------------------------
def build_perceptron(eta0: float = 0.1, class_weight=None) -> Perceptron:
    """Belirtilen ogrenme orani (eta0) ile tek katmanli Perceptron kurar.

    Perceptron, Rosenblatt'in klasik dogrusal siniflandiricisidir: yanlis
    siniflandirilan her ornekte agirlik vektorunu w <- w + eta0 * y * x
    kuraliyla gunceller. Karmasik agac ve derin ogrenme modellerinin
    dogrusal olmayan kazancini olcmek icin zorunlu referans (baseline)
    modeldir.
    """
    return Perceptron(
        eta0=eta0,
        max_iter=1000,
        tol=1e-3,
        class_weight=class_weight,
        random_state=RANDOM_STATE,
    )


def tune_perceptron_lr(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_splits: list,
    save_path: Path,
):
    """Perceptron icin 5-katli CV ile eta0 ve class_weight taramasi yapar.

    X_test kesinlikle kullanilmaz; en yuksek ortalama CV Macro F1 skorunu
    veren (eta0, class_weight) cifti secilir ve tum tablo CSV'ye kaydedilir.
    """
    records = []
    best_score = -1.0
    best_params = {"eta0": 0.1, "class_weight": None}

    for cw in PERCEPTRON_CW_GRID:
        for eta0 in PERCEPTRON_ETA_GRID:
            fold_metrics = []
            for tr_idx, val_idx in cv_splits:
                clf = build_perceptron(eta0=eta0, class_weight=cw)
                clf.fit(X_train.iloc[tr_idx], y_train[tr_idx])
                y_pred, y_scores = predict_with_scores(
                    clf, "Perceptron", X_train.iloc[val_idx]
                )
                fold_metrics.append(
                    evaluate_predictions(y_train[val_idx], y_pred, y_scores)
                )

            fold_df = pd.DataFrame(fold_metrics)
            mean_f1 = float(fold_df["macro_f1"].mean())
            cw_label = "None" if cw is None else str(cw)

            records.append(
                {
                    "eta0": eta0,
                    "class_weight": cw_label,
                    "cv_folds": len(cv_splits),
                    "mean_macro_f1": round(mean_f1, 6),
                    "std_macro_f1": round(
                        float(fold_df["macro_f1"].std(ddof=1)), 6
                    ),
                    "mean_weighted_f1": round(
                        float(fold_df["weighted_f1"].mean()), 6
                    ),
                    "mean_roc_auc_ovr_macro": round(
                        float(fold_df["roc_auc_ovr_macro"].mean()), 6
                    ),
                    "mean_pr_auc_ovr_macro": round(
                        float(fold_df["pr_auc_ovr_macro"].mean()), 6
                    ),
                }
            )

            if mean_f1 > best_score:
                best_score = mean_f1
                best_params = {"eta0": eta0, "class_weight": cw}

    sweep_df = pd.DataFrame(records)
    best_cw_str = (
        "None"
        if best_params["class_weight"] is None
        else str(best_params["class_weight"])
    )
    sweep_df["is_best"] = (
        (sweep_df["eta0"] == best_params["eta0"])
        & (sweep_df["class_weight"] == best_cw_str)
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    sweep_df.to_csv(save_path, index=False)
    print(
        f"[Perceptron-CV] En iyi parametreler: eta0={best_params['eta0']}, "
        f"class_weight={best_params['class_weight']} "
        f"(CV Macro F1={best_score:.4f})"
    )
    return best_params, sweep_df


# ---------------------------------------------------------------------------
# 3) Model 2: XGBoost (Kat-Ici SMOTE + 5-Katli CV + Optuna / GridSearchCV)
# ---------------------------------------------------------------------------
def build_xgboost(params: dict = None) -> XGBClassifier:
    """Verilen hiperparametrelerle cok sinifli XGBClassifier olusturur."""
    defaults = {
        "n_estimators": 400,
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 2,
        "reg_lambda": 1.0,
    }
    if params:
        defaults.update(params)

    return XGBClassifier(
        **defaults,
        objective="multi:softprob",
        num_class=len(CLASSES),
        eval_metric="mlogloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def _xgb_infold_smote_cv_score(
    params: dict,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_splits: list,
):
    """Tek bir XGBoost konfigurasyonunu kat-ici SMOTE ile 5 katta olcer.

    KRITIK SIZINTI ONLEMI:
        SMOTE her katta YALNIZCA X_train.iloc[tr_idx] uzerinde fit_resample
        yapar; dogrulama kati X_train.iloc[val_idx] tamamen gercek ve
        dokunulmamis kalir.
    """
    fold_f1s = []
    for tr_idx, val_idx in cv_splits:
        smote = SMOTE(
            sampling_strategy="not majority",
            k_neighbors=5,
            random_state=RANDOM_STATE,
        )
        X_tr_res, y_tr_res = smote.fit_resample(
            X_train.iloc[tr_idx], y_train[tr_idx]
        )
        clf = build_xgboost(params)
        clf.fit(X_tr_res, y_tr_res)
        preds = clf.predict(X_train.iloc[val_idx])
        score = f1_score(y_train[val_idx], preds, average="macro")
        fold_f1s.append(float(score))
    arr = np.asarray(fold_f1s, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1))


def _tune_xgboost_optuna(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_splits: list,
):
    """Optuna kuruluysa TPESampler(seed=42) ile 25 denemeli arama yapar."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    trial_rows = []

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 500),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.2, log=True
            ),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.6, 1.0
            ),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", 1e-2, 10.0, log=True
            ),
        }
        mean_f1, std_f1 = _xgb_infold_smote_cv_score(
            params, X_train, y_train, cv_splits
        )
        trial_rows.append(
            {
                "trial_id": trial.number + 1,
                "tuning_engine": "Optuna_TPE",
                **params,
                "mean_cv_macro_f1": round(mean_f1, 6),
                "std_cv_macro_f1": round(std_f1, 6),
            }
        )
        return mean_f1

    sampler = optuna.samplers.TPESampler(seed=RANDOM_STATE)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=25)
    return study.best_params, pd.DataFrame(trial_rows)


def _tune_xgboost_gridsearch(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_splits: list,
):
    """Optuna yoksa imblearn Pipeline + GridSearchCV ile kat-ici SMOTE aramasi.

    ImbPipeline icindeki SMOTE adimi, GridSearchCV her egitim katini fit
    ederken otomatik olarak SADECE o egitim katina uygulanir; dogrulama
    katinda predict cagrilirken SMOTE devre disi kalir (sifir sizinti).
    """
    pipe = ImbPipeline(
        steps=[
            (
                "smote",
                SMOTE(
                    sampling_strategy="not majority",
                    k_neighbors=5,
                    random_state=RANDOM_STATE,
                ),
            ),
            ("xgb", build_xgboost()),
        ]
    )

    param_grid = {
        "xgb__n_estimators": [250, 400],
        "xgb__max_depth": [4, 6, 8],
        "xgb__learning_rate": [0.04, 0.08],
        "xgb__subsample": [0.8],
        "xgb__colsample_bytree": [0.8],
        "xgb__min_child_weight": [2],
        "xgb__reg_lambda": [1.0, 5.0],
    }

    search = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv_splits,
        refit=False,
        n_jobs=1,
        verbose=1,
    )
    search.fit(X_train, y_train)

    cv_res = search.cv_results_
    rows = []
    for idx, raw_params in enumerate(cv_res["params"]):
        clean_p = {k.replace("xgb__", ""): v for k, v in raw_params.items()}
        rows.append(
            {
                "trial_id": idx + 1,
                "tuning_engine": "GridSearchCV_InFold_SMOTE",
                **clean_p,
                "mean_cv_macro_f1": round(
                    float(cv_res["mean_test_score"][idx]), 6
                ),
                "std_cv_macro_f1": round(
                    float(cv_res["std_test_score"][idx]), 6
                ),
            }
        )

    best_params = {
        k.replace("xgb__", ""): v for k, v in search.best_params_.items()
    }
    return best_params, pd.DataFrame(rows)


def tune_and_cv_xgboost(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_splits: list,
    splitter_name: str,
    tuning_save_path: Path,
    cv_save_path: Path,
):
    """XGBoost hiperparametre aramasini ve 5-kat CV raporunu uretir."""
    try:
        import optuna  # noqa: F401
        print("[XGBoost-Tune] Optuna bulundu -> 25 denemeli TPE basliyor...")
        best_params, tuning_df = _tune_xgboost_optuna(
            X_train, y_train, cv_splits
        )
        engine_name = "Optuna_TPE"
    except ImportError:
        print(
            "[XGBoost-Tune] Optuna kurulu degil -> GridSearchCV "
            "(kat-ici SMOTE, 16 kombinasyon x 5 kat) basliyor..."
        )
        best_params, tuning_df = _tune_xgboost_gridsearch(
            X_train, y_train, cv_splits
        )
        engine_name = "GridSearchCV_InFold_SMOTE"

    tuning_df = tuning_df.sort_values(
        "mean_cv_macro_f1", ascending=False
    ).reset_index(drop=True)
    tuning_df["rank"] = np.arange(1, len(tuning_df) + 1)
    tuning_save_path.parent.mkdir(parents=True, exist_ok=True)
    tuning_df.to_csv(tuning_save_path, index=False)

    print(f"[XGBoost-Tune] En iyi parametreler ({engine_name}): {best_params}")

    # Secilen en iyi parametrelerle ayrintili 5-kat CV tablosu (kat-ici SMOTE).
    metric_keys = [
        "macro_f1",
        "weighted_f1",
        "roc_auc_ovr_macro",
        "pr_auc_ovr_macro",
        "recall_bench",
        "recall_starter",
        "recall_star",
    ]
    fold_rows = []
    for fold_no, (tr_idx, val_idx) in enumerate(cv_splits, start=1):
        smote = SMOTE(
            sampling_strategy="not majority",
            k_neighbors=5,
            random_state=RANDOM_STATE,
        )
        X_tr_res, y_tr_res = smote.fit_resample(
            X_train.iloc[tr_idx], y_train[tr_idx]
        )
        clf = build_xgboost(best_params)
        clf.fit(X_tr_res, y_tr_res)
        y_val_pred, y_val_proba = predict_with_scores(
            clf, "XGBoost", X_train.iloc[val_idx]
        )
        m = evaluate_predictions(y_train[val_idx], y_val_pred, y_val_proba)
        row = {"fold": f"Fold_{fold_no}", "splitter": splitter_name}
        for k in metric_keys:
            row[k] = round(m[k], 6)
        fold_rows.append(row)

    numeric_df = pd.DataFrame(fold_rows)
    mean_row = {"fold": "Mean", "splitter": splitter_name}
    std_row = {"fold": "Std", "splitter": splitter_name}
    pm_row = {"fold": "Mean_pm_Std", "splitter": splitter_name}

    for k in metric_keys:
        mu = float(numeric_df[k].mean())
        sd = float(numeric_df[k].std(ddof=1))
        mean_row[k] = round(mu, 6)
        std_row[k] = round(sd, 6)
        pm_row[k] = f"{mu:.4f} +/- {sd:.4f}"

    cv_report_df = pd.DataFrame([*fold_rows, mean_row, std_row, pm_row])
    cv_report_df.to_csv(cv_save_path, index=False)
    return best_params, engine_name, tuning_df, cv_report_df


def save_xgb_feature_importance(
    xgb_model: XGBClassifier,
    feature_names: list,
    save_path: Path,
) -> pd.DataFrame:
    """XGBoost dogal ozellik onemlerini (gain, weight, cover) CSV'ye yazar."""
    booster = xgb_model.get_booster()
    gain_map = booster.get_score(importance_type="gain")
    weight_map = booster.get_score(importance_type="weight")
    cover_map = booster.get_score(importance_type="cover")
    sk_imp = getattr(
        xgb_model, "feature_importances_", np.zeros(len(feature_names))
    )

    rows = []
    for idx, feat in enumerate(feature_names):
        f_key = f"f{idx}"
        gain_val = gain_map.get(feat, gain_map.get(f_key, 0.0))
        weight_val = weight_map.get(feat, weight_map.get(f_key, 0.0))
        cover_val = cover_map.get(feat, cover_map.get(f_key, 0.0))
        rows.append(
            {
                "feature": feat,
                "importance_gain": round(float(gain_val), 6),
                "importance_weight": int(round(float(weight_val))),
                "importance_cover": round(float(cover_val), 6),
                "sklearn_gain_ratio": round(float(sk_imp[idx]), 6),
            }
        )

    imp_df = (
        pd.DataFrame(rows)
        .sort_values("importance_gain", ascending=False)
        .reset_index(drop=True)
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    imp_df.to_csv(save_path, index=False)
    return imp_df


# ---------------------------------------------------------------------------
# 4) Model 3: TabNet (Mimari Taramasi, Erken Durdurma ve Kayip Gecmisi)
# ---------------------------------------------------------------------------
def build_tabnet(n_d: int = 16, n_a: int = 16, n_steps: int = 4):
    """Verilen karar/dikkat boyutu ve adim sayisiyla TabNet kurar."""
    return TabNetClassifier(
        n_d=n_d,
        n_a=n_a,
        n_steps=n_steps,
        gamma=1.5,
        lambda_sparse=1e-4,
        optimizer_fn=torch.optim.Adam,
        optimizer_params={"lr": 2e-2},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        scheduler_params={"step_size": 10, "gamma": 0.9},
        seed=RANDOM_STATE,
        verbose=0,
    )


def fit_tabnet_with_val(
    X_regime: pd.DataFrame,
    y_regime: np.ndarray,
    n_d: int,
    n_a: int,
    n_steps: int,
):
    """Egitim kumesini iceride %80/%20 katmanli bolerek TabNet'i egitir.

    ONEMLI:
        Erken durdurma (early stopping) SADECE egitim setinin kendi icinden
        ayrilan %20'lik dogrulama (internal validation) alt kumesiyle yapilir.
        X_test kesinlikle kullanilmaz. TabNet egitim sonunda en dusuk
        val_logloss veren best_epoch agirliklarini otomatik geri yukler.
    """
    set_global_seeds(RANDOM_STATE)
    X_np = X_regime.to_numpy(dtype=np.float32)
    y_np = np.asarray(y_regime, dtype=int)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_np,
        y_np,
        test_size=TABNET_VAL_SIZE,
        stratify=y_np,
        random_state=RANDOM_STATE,
    )

    model = build_tabnet(n_d=n_d, n_a=n_a, n_steps=n_steps)
    model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_tr, y_tr), (X_val, y_val)],
        eval_name=["train", "val"],
        eval_metric=["logloss"],
        max_epochs=TABNET_MAX_EPOCHS,
        patience=TABNET_PATIENCE,
        batch_size=1024,
        virtual_batch_size=128,
        drop_last=False,
    )

    # Ic dogrulama performansi ve epoch bazli kayip gecmisi.
    val_pred = np.asarray(model.predict(X_val)).astype(int)
    val_proba = np.asarray(model.predict_proba(X_val), dtype=float)
    val_metrics = evaluate_predictions(y_val, val_pred, val_proba)

    hist = model.history.history
    n_ran = len(hist["loss"])
    best_ep = int(getattr(model, "best_epoch", n_ran - 1))
    history_df = pd.DataFrame(
        {
            "epoch": np.arange(1, n_ran + 1),
            "train_total_loss": np.round(hist["loss"], 6),
            "train_logloss": np.round(hist["train_logloss"], 6),
            "val_logloss": np.round(hist["val_logloss"], 6),
            "learning_rate": np.round(hist["lr"], 6),
            "is_best_epoch": [idx == best_ep for idx in range(n_ran)],
        }
    )
    return model, val_metrics, history_df


def tune_tabnet_architecture(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    save_path: Path,
):
    """3 farkli (n_d, n_a, n_steps) TabNet mimarisini dogrulamada kiyaslar."""
    records = []
    best_f1 = -1.0
    best_cfg = {"n_d": 16, "n_a": 16, "n_steps": 4}

    for idx, (n_d, n_a, n_steps) in enumerate(TABNET_CONFIGS, start=1):
        print(
            f"[TabNet-Tune] Deneme {idx}/{len(TABNET_CONFIGS)}: "
            f"n_d={n_d}, n_a={n_a}, n_steps={n_steps}..."
        )
        model, val_m, hist_df = fit_tabnet_with_val(
            X_train, y_train, n_d=n_d, n_a=n_a, n_steps=n_steps
        )
        best_ep = int(getattr(model, "best_epoch", len(hist_df) - 1)) + 1
        min_val = hist_df["val_logloss"].min()
        best_loss = float(getattr(model, "best_cost", min_val))

        records.append(
            {
                "config_id": idx,
                "n_d": n_d,
                "n_a": n_a,
                "n_steps": n_steps,
                "epochs_trained": len(hist_df),
                "best_epoch": best_ep,
                "best_val_logloss": round(best_loss, 6),
                "val_macro_f1": round(val_m["macro_f1"], 6),
                "val_weighted_f1": round(val_m["weighted_f1"], 6),
                "val_roc_auc_ovr_macro": round(
                    val_m["roc_auc_ovr_macro"], 6
                ),
                "val_pr_auc_ovr_macro": round(val_m["pr_auc_ovr_macro"], 6),
            }
        )

        if val_m["macro_f1"] > best_f1:
            best_f1 = val_m["macro_f1"]
            best_cfg = {"n_d": n_d, "n_a": n_a, "n_steps": n_steps}

    tune_df = pd.DataFrame(records)
    tune_df["is_best"] = (
        (tune_df["n_d"] == best_cfg["n_d"])
        & (tune_df["n_a"] == best_cfg["n_a"])
        & (tune_df["n_steps"] == best_cfg["n_steps"])
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    tune_df.to_csv(save_path, index=False)
    print(
        f"[TabNet-Tune] Secilen mimari: {best_cfg} "
        f"(Val Macro F1={best_f1:.4f})"
    )
    return best_cfg, tune_df
