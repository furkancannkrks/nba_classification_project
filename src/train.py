"""Model egitimi ve degerlendirme modulu.

Bu modul 3 farkli model mimarisini 3 farkli egitim seti uzerinde egitir
(toplam 9 egitim) ve hepsini AYNI, hic dokunulmamis test seti uzerinde
degerlendirir:

    Modeller:
        1. RandomForestClassifier  (Baseline - bagging ensemble)
        2. XGBClassifier           (Gradient Boosted Decision Trees)
        3. TabNetClassifier        (Derin ogrenme - attention tabanli)

    Egitim setleri:
        a. original : Dengesiz orijinal X_train
        b. smote    : SMOTE ile dengelenmis X_train
        c. ctgan    : CTGAN ile dengelenmis X_train

Test seti (X_test / y_test) sadece GERCEK veri icerir ve hicbir egitim,
erken durdurma (early stopping) ya da hiperparametre secimi adiminda
KULLANILMAZ. Sadece en sondaki performans olcumu icin kullanilir.

Metrikler hakkinda:
    Proje kurallarina gore sinif dengesizligi nedeniyle Accuracy yaniltici
    bir metriktir: Cogunluk sinifini (Starter) her zaman tahmin eden "aptal"
    bir model bile yuksek accuracy alabilir. Bu yuzden model secimi
    Macro F1-Score ile yapilir. Accuracy sadece karsilastirma amaciyla
    raporlanir. Ek olarak Weighted F1, ROC-AUC ve PR-AUC da hesaplanir.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Sabitler (Constants)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = 42
CLASSES = [0, 1, 2]  # 0: Bench, 1: Starter, 2: Star

# Egitim seti adi -> parquet dosya son eki. Orijinal set son ek almaz.
TRAIN_SETS = {
    "original": "",
    "smote": "_smote",
    "ctgan": "_ctgan",
}

# TabNet egitim tur sayisi. Test setini early stopping icin kullanmak veri
# sizintisi olacagindan ve egitim setinden rastgele bir dogrulama seti
# ayirmak ayni oyuncunun sezonlarini bolecegi icin (kural 2: sadece
# GroupShuffleSplit), TabNet sabit sayida epoch ile egitilir.
TABNET_MAX_EPOCHS = 50


# ---------------------------------------------------------------------------
# 1) Veri Yukleme
# ---------------------------------------------------------------------------
def _read_xy(suffix_x: str, suffix_y: str):
    """Bir X / y parquet ciftini okur. y tek sutunlu DataFrame -> Series."""
    X = pd.read_parquet(OUTPUT_DIR / f"{suffix_x}.parquet")
    y = pd.read_parquet(OUTPUT_DIR / f"{suffix_y}.parquet").iloc[:, 0]
    return X, y.astype(int).to_numpy()


def load_datasets():
    """Uc egitim setini ve tek test setini okur.

    Returns:
        train_sets (dict): {"original": (X, y), "smote": ..., "ctgan": ...}
        X_test, y_test : Hic dokunulmamis gercek test verisi.
    """
    train_sets = {
        name: _read_xy(f"X_train{suffix}", f"y_train{suffix}")
        for name, suffix in TRAIN_SETS.items()
    }
    X_test, y_test = _read_xy("X_test", "y_test")

    # Guvenlik kontrolu: tum setlerde sutunlar ayni sirada olmali; aksi
    # halde model, test setinde yanlis sutunlari yanlis anlamla okur.
    for name, (X, _) in train_sets.items():
        assert list(X.columns) == list(X_test.columns), (
            f"'{name}' egitim seti ile test seti sutunlari uyusmuyor!"
        )
    return train_sets, X_test, y_test


# ---------------------------------------------------------------------------
# 2) Model Tanimlari
# ---------------------------------------------------------------------------
def build_random_forest():
    """Model 1 - Baseline: Random Forest.

    Bagging mantigi: Yuzlerce karar agaci, verinin farkli bootstrap
    orneklemleri ve rastgele ozellik alt kumeleri uzerinde BAGIMSIZ
    olarak egitilir; tahmin, agaclarin oy cokluguyla yapilir. Agaclar
    birbirinden bagimsiz hata yaptigi icin ortalama almak varyansi
    (overfitting) azaltir. Olceklemeye ihtiyac duymaz, guclu bir
    referans (baseline) modeldir.

    Bilerek class_weight KULLANMIYORUZ: Boylece dengesizligin etkisini ve
    SMOTE / CTGAN'in katkisini "saf" olarak gorebiliriz.
    """
    return RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def build_xgboost():
    """Model 2 - GBDT Ensemble: XGBoost.

    Boosting mantigi: Agaclar SIRAYLA egitilir; her yeni agac, onceki
    agaclarin yaptigi hatalari (kayip fonksiyonunun gradyanini) duzeltmeye
    odaklanir. Random Forest'tan farki budur: RF varyansi, boosting ise
    yanliligi (bias) azaltir.

    Parametreler:
        * objective='multi:softprob' : 3 sinif icin olasilik ciktisi
          (softmax). ROC-AUC / PR-AUC hesabi icin olasiliklara ihtiyacimiz var.
        * learning_rate=0.05 : Her agacin katkisini kucultur; daha cok
          agacla daha genellenebilir bir model elde edilir.
        * subsample / colsample_bytree=0.8 : Her agac satir ve sutunlarin
          %80'ini gorur -> ek rastgelelik, daha az overfitting.
        * tree_method='hist' : Ozellikleri histogram kutularina bolerek
          egitimi ciddi olcude hizlandirir.
    """
    return XGBClassifier(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=len(CLASSES),
        eval_metric="mlogloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )


def build_tabnet():
    """Model 3 - Derin Ogrenme: TabNet.

    TabNet, tablo verisi icin tasarlanmis attention tabanli bir sinir agidir:
        * Sirali karar adimlari (n_steps): Her adimda model, "attentive
          transformer" ile hangi ozelliklere bakacagini secer.
        * Sparsemax maskesi: Softmax'tan farkli olarak cogu ozellige TAM
          SIFIR agirlik verir; yani her adimda az sayida ozellik secilir
          (ozellik secimi modelin icine gomulu).
        * Yorumlanabilirlik: Bu maskeler sayesinde hangi ozelligin hangi
          karar adiminda ne kadar kullanildigi gorulebilir (ileride
          "TabNet Masks" grafigi icin kullanilacak).

    Parametreler:
        * n_d / n_a : Karar ve attention katmanlarinin genisligi.
        * n_steps   : Karar adimi sayisi.
        * gamma     : Bir ozelligin farkli adimlarda tekrar kullanilmasini
          ne kadar cezalandiracagimiz (1.0 = hic tekrar kullanma egilimi
          yuksek, buyudukce tekrar kullanim serbestlesir).
        * lambda_sparse : Maskelerin seyrek olmasini tesvik eden ceza.
    """
    return TabNetClassifier(
        n_d=16,
        n_a=16,
        n_steps=4,
        gamma=1.5,
        lambda_sparse=1e-4,
        optimizer_fn=torch.optim.Adam,
        optimizer_params={"lr": 2e-2},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        scheduler_params={"step_size": 10, "gamma": 0.9},
        seed=RANDOM_STATE,
        verbose=10,
    )


MODEL_BUILDERS = {
    "RandomForest": build_random_forest,
    "XGBoost": build_xgboost,
    "TabNet": build_tabnet,
}


# ---------------------------------------------------------------------------
# 3) Egitim ve Tahmin
# ---------------------------------------------------------------------------
def train_model(model_name: str, X: pd.DataFrame, y: np.ndarray):
    """Verilen isimdeki modeli olusturur ve egitim seti uzerinde egitir.

    TabNet, pandas DataFrame yerine float32 numpy dizisi bekler (PyTorch
    tensorlerine donusturulecegi icin). Agac modelleri DataFrame ile
    calisir ve ozellik isimlerini saklar.
    """
    model = MODEL_BUILDERS[model_name]()

    if model_name == "TabNet":
        model.fit(
            X.to_numpy(dtype=np.float32),
            y,
            max_epochs=TABNET_MAX_EPOCHS,
            batch_size=1024,
            # Ghost Batch Normalization: buyuk batch kucuk sanal batch'lere
            # bolunerek normalize edilir; egitimi kararli hale getirir.
            virtual_batch_size=128,
            drop_last=False,
        )
    else:
        model.fit(X, y)
    return model


def predict(model, model_name: str, X: pd.DataFrame):
    """Sinif tahminlerini ve sinif olasiliklarini dondurur."""
    if model_name == "TabNet":
        X_in = X.to_numpy(dtype=np.float32)
    else:
        X_in = X
    y_pred = np.asarray(model.predict(X_in)).astype(int)
    y_proba = model.predict_proba(X_in)
    return y_pred, y_proba


# ---------------------------------------------------------------------------
# 4) Degerlendirme
# ---------------------------------------------------------------------------
def evaluate(y_true, y_pred, y_proba) -> dict:
    """Test seti metriklerini hesaplar.

    * Macro metrikler: Her sinif icin metrik ayri hesaplanir ve sinif
      buyuklugune BAKILMAKSIZIN esit agirlikla ortalanir. Boylece az
      sayidaki "Star" sinifindaki basari, "Starter" kadar onemsenir.
    * Weighted F1: Sinif buyuklugune gore agirlikli ortalama.
    * ROC-AUC (One-vs-Rest, macro): Her sinif "kendisi vs. digerleri"
      olarak ele alinir; modelin siniflari olasiliklarla ne kadar iyi
      SIRALADIGINI olcer (esik degerinden bagimsizdir).
    * PR-AUC (Average Precision, macro): Precision-Recall egrisi altindaki
      alan. Dengesiz veride ROC-AUC'den daha ayirt edicidir cunku cok
      sayidaki dogru negatiften etkilenmez.
    * zero_division=0: Model bir sinifi hic tahmin etmezse precision
      tanimsiz olur; uyari yerine 0 kabul edilir.
    """
    y_true_bin = label_binarize(y_true, classes=CLASSES)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "roc_auc_ovr": roc_auc_score(
            y_true, y_proba, multi_class="ovr", average="macro"
        ),
        "pr_auc_macro": average_precision_score(
            y_true_bin, y_proba, average="macro"
        ),
    }


# ---------------------------------------------------------------------------
# 5) Raporlama ve Kayit
# ---------------------------------------------------------------------------
def to_markdown_table(results: pd.DataFrame) -> str:
    """Sonuc tablosunu Markdown formatinda metne cevirir.

    pandas.to_markdown ek bir paket (tabulate) gerektirdigi icin tabloyu
    elle olusturuyoruz.
    """
    columns = [
        ("model", "Model"),
        ("train_set", "Train Set"),
        ("macro_f1", "Macro F1"),
        ("weighted_f1", "Weighted F1"),
        ("macro_precision", "Macro Prec."),
        ("macro_recall", "Macro Recall"),
        ("roc_auc_ovr", "ROC-AUC"),
        ("pr_auc_macro", "PR-AUC"),
        ("accuracy", "Accuracy"),
    ]
    header = "| " + " | ".join(title for _, title in columns) + " |"
    separator = "|" + "|".join(
        ":---" if key in ("model", "train_set") else "---:"
        for key, _ in columns
    ) + "|"
    rows = []
    for _, row in results.iterrows():
        cells = [
            str(row[key]) if isinstance(row[key], str) else f"{row[key]:.4f}"
            for key, _ in columns
        ]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, separator, *rows])


def save_best_model(model, model_name: str, train_set: str, metrics: dict):
    """En iyi modeli (en yuksek Macro F1) models/ klasorune kaydeder.

    * Agac modelleri (RF, XGBoost) joblib ile .joblib dosyasina yazilir.
    * TabNet bir PyTorch modelidir; kendi save_model metodu agirliklari ve
      parametreleri .zip arsivine yazar (ileride load_model ile yuklenir).
    Ayrica hangi modelin, hangi egitim setiyle secildigini ve test
    metriklerini iceren bir JSON dosyasi da kaydedilir.
    """
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    if model_name == "TabNet":
        # save_model dosya adina otomatik olarak .zip ekler.
        saved_path = model.save_model(str(MODELS_DIR / "best_model_tabnet"))
    else:
        saved_path = MODELS_DIR / "best_model.joblib"
        joblib.dump(model, saved_path)

    info = {
        "model": model_name,
        "train_set": train_set,
        "model_path": str(Path(saved_path).name),
        "selection_metric": "macro_f1",
        "test_metrics": {k: round(float(v), 6) for k, v in metrics.items()},
    }
    with open(MODELS_DIR / "best_model_info.json", "w",
              encoding="utf-8") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    return saved_path


def _set_seeds():
    """Tekrarlanabilirlik icin numpy ve torch tohumlarini sabitler."""
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)


# ---------------------------------------------------------------------------
# 6) Ana Akis
# ---------------------------------------------------------------------------
def run_model_training():
    """3 model x 3 egitim seti = 9 egitimi calistirir, raporlar, kaydeder."""
    _set_seeds()
    train_sets, X_test, y_test = load_datasets()

    records = []
    best = {"macro_f1": -1.0}

    for model_name in MODEL_BUILDERS:
        for set_name, (X_train, y_train) in train_sets.items():
            print(f"\n>>> Egitiliyor: {model_name} | train set: {set_name} "
                  f"({X_train.shape[0]} satir)")

            model = train_model(model_name, X_train, y_train)

            # Degerlendirme SADECE gercek ve dokunulmamis test seti uzerinde.
            y_pred, y_proba = predict(model, model_name, X_test)
            metrics = evaluate(y_test, y_pred, y_proba)
            records.append(
                {"model": model_name, "train_set": set_name, **metrics}
            )
            print(f"    Macro F1: {metrics['macro_f1']:.4f} | "
                  f"Accuracy: {metrics['accuracy']:.4f}")

            # En iyi modeli bellekte tutuyoruz; 9 modelin hepsini diske
            # yazmak yerine sadece kazanani kaydedecegiz.
            if metrics["macro_f1"] > best["macro_f1"]:
                best = {
                    "macro_f1": metrics["macro_f1"],
                    "model": model,
                    "model_name": model_name,
                    "train_set": set_name,
                    "metrics": metrics,
                }

    results = pd.DataFrame(records).sort_values(
        "macro_f1", ascending=False
    ).reset_index(drop=True)

    # Tum sonuclari ileride rapor / grafik icin CSV olarak da sakliyoruz.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUTPUT_DIR / "model_results.csv", index=False)

    saved_path = save_best_model(
        best["model"], best["model_name"], best["train_set"], best["metrics"]
    )

    print("\n" + "=" * 70)
    print("TEST SETI SONUCLARI (Macro F1'e gore sirali)")
    print("=" * 70)
    print(to_markdown_table(results))
    print(f"\nEn iyi model : {best['model_name']} "
          f"(train set: {best['train_set']}, "
          f"Macro F1: {best['macro_f1']:.4f})")
    print(f"Kaydedildi   : {saved_path}")


if __name__ == "__main__":
    run_model_training()
