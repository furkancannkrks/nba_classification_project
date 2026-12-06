"""Final gorsellestirme modulu (PROJECT_RULES.md zorunlu grafikleri).

Bu modul projenin kalan zorunlu grafiklerini uretir ve ``visuals/``
klasorune 300 DPI PNG olarak kaydeder:

    1. Eksik veri (Missingness) ve veri genel bakisi
         - missingness.png          : Ham verideki eksiklik orani + desen
         - class_distribution.png   : Orijinal / SMOTE / CTGAN sinif dagilimi
    2. KDE dagilimlari
         - kde_distributions.png    : Gercek vs. SMOTE vs. CTGAN
    3. Korelasyon farki (Correlation Delta)
         - correlation_delta.png    : |corr_gercek - corr_sentetik|
    4. TabNet dikkat (attention) maskeleri
         - tabnet_masks.png         : Karar adimi bazinda maskeler
         - tabnet_feature_importance.png
    5. PR ve ROC egrileri (sampiyon XGBoost)
         - xgb_roc_pr_curves.png
    6. Karmasiklik matrisleri (3 algoritmanin sampiyon konfigurasyonu)
         - all_models_confusion_matrices.png : 1x3, satir-normalize

Veri sizintisi notu: Bu modulde hicbir on isleme adimi (imputer, scaler,
encoder) yeniden fit EDILMEZ. Tek egitim islemleri, diskte kayitli olmayan
Random Forest ve TabNet modellerinin Step 3'teki AYNI parametrelerle ve
SADECE egitim seti uzerinde yeniden egitilmesidir. Test seti sadece
tahmin / degerlendirme icin kullanilir.
"""

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch
from pytorch_tabnet.tab_model import TabNetClassifier
from scipy.stats import gaussian_kde
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

# Ekransiz (GUI penceresi acmayan) cizim icin 'Agg' arka ucu. pyplot
# import edilmeden ONCE ayarlanmalidir.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Proje ici moduller: Hem "python src/final_plots.py" hem de
# "python -m src.final_plots" ile calisabilmesi icin iki yol deneniyor.
try:
    from src.preprocessing import (  # noqa: E402
        create_target,
        group_train_test_split,
        load_and_merge_data,
    )
    from src.train import predict, train_model  # noqa: E402
except ImportError:
    from preprocessing import (  # noqa: E402
        create_target,
        group_train_test_split,
        load_and_merge_data,
    )
    from train import predict, train_model  # noqa: E402

# ---------------------------------------------------------------------------
# Sabitler (Constants)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"
VISUALS_DIR = PROJECT_ROOT / "visuals"

CLASSES = [0, 1, 2]
CLASS_NAMES = ["Bench", "Starter", "Star"]
CLASS_COLORS = ["#4C72B0", "#55A868", "#C44E52"]

DPI = 300
RANDOM_STATE = 42

# KDE grafiginde gosterilecek, yorumlanmasi kolay basketbol istatistikleri.
# Veri setinde bulunmayanlar otomatik olarak atlanir.
KDE_FEATURES = [
    "mp", "pts", "per", "ts_percent", "usg_percent",
    "ws_48", "ast_percent", "trb_percent", "age",
]

# KDE hesaplamasini hizlandirmak icin grup basina en fazla orneklem.
KDE_MAX_SAMPLES = 5000

# TabNet maske grafiginde gosterilecek test ornegi sayisi.
MASK_N_SAMPLES = 50

TABNET_MODEL_STEM = MODELS_DIR / "tabnet_model"

# model_results.csv okunamazsa kullanilacak, Step 3'te belirlenen
# algoritma bazinda en iyi egitim setleri.
DEFAULT_BEST_TRAIN_SETS = {
    "XGBoost": "smote",
    "RandomForest": "smote",
    "TabNet": "original",
}


# ---------------------------------------------------------------------------
# Yardimci Fonksiyonlar
# ---------------------------------------------------------------------------
def _save_figure(fig, filename: str) -> Path:
    """Figuru 300 DPI olarak kaydeder ve bellekten temizler."""
    path = VISUALS_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Kaydedildi: {path}")
    return path


def _read_xy(x_name: str, y_name: str):
    """outputs/ altindan bir X / y parquet ciftini okur."""
    X = pd.read_parquet(OUTPUT_DIR / f"{x_name}.parquet")
    y = pd.read_parquet(OUTPUT_DIR / f"{y_name}.parquet").iloc[:, 0]
    return X, y.astype(int).to_numpy()


def _split_synthetic_rows(X_aug, y_aug, n_real):
    """Zenginlestirilmis setten sadece SENTETIK satirlari ayirir.

    Step 2'de hem SMOTE hem CTGAN ciktisinda gercek satirlar basta,
    sentetik satirlar sonda yer alir. Gercek satirlari da karsilastirmaya
    katsaydik, sentetik veri gercek veriye oldugundan daha benzer gorunurdu.
    """
    return X_aug.iloc[n_real:].reset_index(drop=True), y_aug[n_real:]


# ---------------------------------------------------------------------------
# 1) Eksik Veri ve Veri Genel Bakisi
# ---------------------------------------------------------------------------
def plot_missingness():
    """Ham (doldurulmamis) egitim verisindeki eksiklik yapisini cizer.

    outputs/ altindaki veriler KNNImputer ile doldurulmus oldugu icin
    eksiklik orada gorunmez. Bu yuzden Step 1'deki fonksiyonlarla ham veri
    yeniden yuklenir ve AYNI GroupShuffleSplit (ayni random_state) ile
    sadece Train kismi alinir. Burada hicbir fit islemi yoktur; sadece
    eksik hucreler sayilir.

    Sol panel : Her sutunun eksik deger yuzdesi.
    Sag panel : Eksiklik deseni (satirlar sezona gore sirali). Ornegin
                3 sayilik atis istatistikleri, 3 sayi cizgisinin NBA'e
                girdigi 1979-80 sezonundan once yapisal olarak eksiktir
                (MNAR - rastgele olmayan eksiklik). Bu desen, neden basit
                medyan yerine KNN ile doldurma yaptigimizi destekler.
    """
    df = create_target(load_and_merge_data())
    X_train_raw, _, _, _ = group_train_test_split(df)

    missing_pct = X_train_raw.isna().mean().mul(100)
    missing_pct = missing_pct[missing_pct > 0].sort_values()
    if missing_pct.empty:
        print("  Ham egitim verisinde eksik deger yok, grafik atlandi.")
        return None

    fig, (ax_bar, ax_map) = plt.subplots(
        1, 2, figsize=(16, 8), gridspec_kw={"width_ratios": [1, 1.4]}
    )

    ax_bar.barh(missing_pct.index, missing_pct.values, color="#4C72B0")
    ax_bar.set_xlabel("Eksik deger orani (%)")
    ax_bar.set_title("Sutun bazinda eksiklik (Ham X_train)")
    for i, value in enumerate(missing_pct.values):
        ax_bar.text(value + 0.5, i, f"{value:.1f}%", va="center",
                    fontsize=7)

    # Eksiklik matrisi: satirlar sezona gore siralanir; siyah = eksik.
    cols = missing_pct.index[::-1].tolist()
    ordered = X_train_raw.sort_values("season")
    ax_map.imshow(ordered[cols].isna().to_numpy(), aspect="auto",
                  cmap="Greys", interpolation="nearest")
    ax_map.set_xticks(range(len(cols)))
    ax_map.set_xticklabels(cols, rotation=90, fontsize=7)

    # Y eksenine birkac sezon etiketi koyarak zaman eksenini okunur kil.
    seasons = ordered["season"].to_numpy()
    tick_pos = np.linspace(0, len(seasons) - 1, 8).astype(int)
    ax_map.set_yticks(tick_pos)
    ax_map.set_yticklabels(seasons[tick_pos])
    ax_map.set_ylabel("Sezon (eskiden yeniye)")
    ax_map.set_title("Eksiklik deseni (siyah = eksik)")

    return _save_figure(fig, "missingness.png")


def plot_class_distribution(y_sets: dict):
    """Orijinal, SMOTE ve CTGAN egitim setlerinin sinif dagilimini cizer.

    Orijinal setteki dengesizligi ve iki sentetik yontemin azinlik
    siniflarini cogunluk sinifi seviyesine nasil tamamladigini gosterir.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    width = 0.25
    x = np.arange(len(CLASSES))

    for i, (name, y) in enumerate(y_sets.items()):
        counts = [int((y == c).sum()) for c in CLASSES]
        bars = ax.bar(x + (i - 1) * width, counts, width, label=name)
        ax.bar_label(bars, fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_ylabel("Satir sayisi")
    ax.set_title("Egitim setlerinde sinif dagilimi")
    ax.legend()
    return _save_figure(fig, "class_distribution.png")


# ---------------------------------------------------------------------------
# 2) KDE Dagilimlari
# ---------------------------------------------------------------------------
def _kde_line(ax, values, label, color, linestyle="-"):
    """Tek bir KDE egrisi cizer.

    KDE (Kernel Density Estimation): Her veri noktasinin uzerine kucuk
    bir Gauss "tepecigi" konur ve hepsi toplanir. Sonuc, histogramin
    puruzsuz bir versiyonu olan olasilik yogunluk tahminidir. Bant
    genisligi Scott kuralina gore otomatik secilir.
    """
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(RANDOM_STATE)
    if len(values) > KDE_MAX_SAMPLES:
        values = rng.choice(values, KDE_MAX_SAMPLES, replace=False)
    # Sabit sutunda KDE tanimsizdir (varyans 0), cizim atlanir.
    if np.std(values) == 0:
        return
    kde = gaussian_kde(values)
    grid = np.linspace(np.percentile(values, 0.5),
                       np.percentile(values, 99.5), 300)
    ax.plot(grid, kde(grid), label=label, color=color, linestyle=linestyle)


def plot_kde_distributions(X_real_min, X_smote_syn, X_ctgan_syn):
    """Secili ozelliklerde gercek ve sentetik dagilimlari ust uste cizer.

    Karsilastirma, gercek verinin AZINLIK siniflari ile yapilir; cunku
    sentetik satirlar sadece azinlik siniflari icin uretildi.
    Yorum: Egriler ne kadar ust uste biniyorsa sentetik veri o kadar
    sadiktir (Step 2'deki KS istatistiginin gorsel karsiligi).
    SMOTE interpolasyon yaptigi icin genelde gercek egriyi yakindan izler;
    CTGAN ise dagilimi ogrenmeye calistigi icin tepe noktalarinda sapmalar
    gosterebilir.
    """
    features = [f for f in KDE_FEATURES if f in X_real_min.columns]
    n_cols = 3
    n_rows = int(np.ceil(len(features) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(5 * n_cols, 3.6 * n_rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, feature in zip(axes, features):
        _kde_line(ax, X_real_min[feature], "Gercek", "black")
        _kde_line(ax, X_smote_syn[feature], "SMOTE", "#DD8452", "--")
        _kde_line(ax, X_ctgan_syn[feature], "CTGAN", "#8172B3", ":")
        ax.set_title(feature)
        ax.set_ylabel("Yogunluk")
    for ax in axes[len(features):]:
        ax.axis("off")

    axes[0].legend()
    fig.suptitle("KDE: Gercek (azinlik siniflari) vs. Sentetik dagilimlar "
                 "(olceklenmis degerler)", fontsize=13)
    return _save_figure(fig, "kde_distributions.png")


# ---------------------------------------------------------------------------
# 3) Korelasyon Farki
# ---------------------------------------------------------------------------
def _corr_delta(X_real, X_syn) -> pd.DataFrame:
    """|corr_gercek - corr_sentetik| matrisini hesaplar.

    Sabit sutunlarda korelasyon tanimsiz (NaN) oldugu icin 0 kabul edilir.
    """
    corr_real = X_real.corr().fillna(0.0)
    corr_syn = X_syn.corr().fillna(0.0)
    return (corr_real - corr_syn).abs()


def plot_correlation_delta(X_real_min, X_smote_syn, X_ctgan_syn):
    """SMOTE ve CTGAN icin korelasyon farki isi haritalari.

    KS / KDE ozellikleri TEK TEK inceler; bu grafik ise ozellikler ARASI
    iliskilerin (orn. fga ile pts arasindaki guclu pozitif iliski)
    sentetik veride korunup korunmadigini gosterir.
    Koyu hucre = o iki ozellik arasindaki iliski bozulmus.
    Baslikta ust ucgenin (kosegen haric) ortalama farki yazilir.
    """
    deltas = {
        "SMOTE": _corr_delta(X_real_min, X_smote_syn),
        "CTGAN": _corr_delta(X_real_min, X_ctgan_syn),
    }
    fig, axes = plt.subplots(1, 2, figsize=(22, 10))

    for ax, (name, delta) in zip(axes, deltas.items()):
        values = delta.to_numpy()
        mean_delta = values[np.triu_indices_from(values, k=1)].mean()
        im = ax.imshow(values, cmap="Reds", vmin=0, vmax=1)
        ax.set_xticks(range(len(delta.columns)))
        ax.set_yticks(range(len(delta.columns)))
        ax.set_xticklabels(delta.columns, rotation=90, fontsize=6)
        ax.set_yticklabels(delta.columns, fontsize=6)
        ax.set_title(f"{name}: |corr_gercek - corr_sentetik|  "
                     f"(ortalama = {mean_delta:.4f})")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    return _save_figure(fig, "correlation_delta.png")


# ---------------------------------------------------------------------------
# 4) TabNet Dikkat Maskeleri
# ---------------------------------------------------------------------------
def _best_train_set(model_name: str) -> str:
    """Step 3 sonuclarindan bir algoritmanin en iyi egitim setini bulur.

    Secim olcutu Macro F1'dir (model secimiyle tutarli). Sonuc dosyasi
    yoksa Step 3'te belirlenen varsayilan degerler kullanilir.
    """
    default = DEFAULT_BEST_TRAIN_SETS[model_name]
    results_path = OUTPUT_DIR / "model_results.csv"
    if not results_path.exists():
        return default
    results = pd.read_csv(results_path)
    rows = results[results["model"] == model_name]
    if rows.empty:
        return default
    return rows.sort_values("macro_f1", ascending=False).iloc[0][
        "train_set"
    ]


def _read_train_set(train_set: str):
    """Egitim seti adina gore (original / smote / ctgan) X, y okur."""
    suffix = "" if train_set == "original" else f"_{train_set}"
    return _read_xy(f"X_train{suffix}", f"y_train{suffix}")


def load_or_train_tabnet():
    """Kayitli TabNet modelini yukler; yoksa egitip kaydeder.

    Step 3'te sadece genel sampiyon (XGBoost) kaydedildigi icin diskte
    TabNet modeli bulunmayabilir. Bu durumda TabNet, Step 3'teki AYNI
    hiperparametrelerle (train.train_model) ve TabNet'in en iyi sonuc
    verdigi egitim seti ile yeniden egitilir, sonra tekrar kullanilmak
    uzere models/tabnet_model.zip olarak kaydedilir. Egitim SADECE
    egitim seti ile yapilir; test seti burada da kullanilmaz.
    """
    candidates = [
        Path(f"{TABNET_MODEL_STEM}.zip"),
        MODELS_DIR / "best_model_tabnet.zip",
    ]
    for path in candidates:
        if path.exists():
            model = TabNetClassifier()
            model.load_model(str(path))
            print(f"  TabNet modeli yuklendi: {path.name}")
            return model

    train_set = _best_train_set("TabNet")
    print(f"  Kayitli TabNet bulunamadi; '{train_set}' seti ile "
          f"egitiliyor...")
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)
    X_train, y_train = _read_train_set(train_set)
    model = train_model("TabNet", X_train, y_train)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    saved = model.save_model(str(TABNET_MODEL_STEM))
    print(f"  TabNet modeli kaydedildi: {saved}")
    return model


def plot_tabnet_masks(model, X_test: pd.DataFrame):
    """TabNet'in karar adimi bazindaki dikkat maskelerini cizer.

    TabNet her karar adiminda (n_steps) "attentive transformer" ile bir
    maske uretir. Maske, o adimda hangi ozelliklere ne kadar dikkat
    edildigini gosterir. Sparsemax kullanildigi icin cogu ozellik tam
    olarak 0 agirlik alir; yani her adimda sadece birkac ozellik secilir.

    model.explain(X) iki cikti verir:
        * explain_matrix : (n, ozellik) - tum adimlarin birlesik onemi.
        * masks          : {adim: (n, ozellik)} - adim bazinda maskeler.

    Grafik 1 (tabnet_masks.png): Her adim icin ilk N test orneginin
        maskesi. Satir = test ornegi, sutun = ozellik, parlak = yuksek
        dikkat. Farkli adimlarin farkli ozelliklere odaklandigini gosterir.
    Grafik 2 (tabnet_feature_importance.png): Test seti uzerindeki
        birlesik maskelerden hesaplanan global ozellik onemi (normalize).
        SHAP sonuclariyla karsilastirma yapilabilir.
    """
    X_np = X_test.to_numpy(dtype=np.float32)
    explain_matrix, masks = model.explain(X_np)
    features = X_test.columns.tolist()

    # --- Grafik 1: Adim bazinda maskeler ---
    n_steps = len(masks)
    fig, axes = plt.subplots(n_steps, 1, figsize=(16, 3.2 * n_steps),
                             sharex=True)
    axes = np.atleast_1d(axes)
    for step, ax in enumerate(axes):
        im = ax.imshow(masks[step][:MASK_N_SAMPLES], aspect="auto",
                       cmap="viridis", interpolation="nearest")
        ax.set_ylabel(f"Adim {step + 1}\n(test ornegi)")
        fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01)
    axes[-1].set_xticks(range(len(features)))
    axes[-1].set_xticklabels(features, rotation=90, fontsize=7)
    axes[0].set_title(f"TabNet dikkat maskeleri - ilk {MASK_N_SAMPLES} "
                      f"test ornegi")
    path_masks = _save_figure(fig, "tabnet_masks.png")

    # --- Grafik 2: Global ozellik onemi (maskelerden) ---
    importance = pd.Series(explain_matrix.sum(axis=0), index=features)
    importance = (importance / importance.sum()).sort_values().tail(20)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(importance.index, importance.values, color="#8172B3")
    ax.set_xlabel("Normalize edilmis onem (maskelerin toplami)")
    ax.set_title("TabNet global ozellik onemi (test seti, ilk 20)")
    path_imp = _save_figure(fig, "tabnet_feature_importance.png")

    return path_masks, path_imp


# ---------------------------------------------------------------------------
# 5) PR ve ROC Egrileri (Sampiyon XGBoost)
# ---------------------------------------------------------------------------
def load_champion():
    """models/ altindaki sampiyon modeli ve bilgi dosyasini yukler."""
    model = joblib.load(MODELS_DIR / "best_model.joblib")
    info_path = MODELS_DIR / "best_model_info.json"
    info = {}
    if info_path.exists():
        with open(info_path, encoding="utf-8") as f:
            info = json.load(f)
    return model, info


def plot_roc_pr_curves(y_test, y_proba, title_suffix: str):
    """One-vs-Rest ROC ve Precision-Recall egrilerini cizer.

    Cok sinifli problemde her sinif "kendisi vs. digerleri" olarak ikili
    bir probleme donusturulur (One-vs-Rest) ve ayri egri cizilir.

    ROC egrisi: Farkli esik degerlerinde TPR (duyarlilik) vs. FPR.
        Kosegen (kesikli cizgi) rastgele tahmini temsil eder; egri sol ust
        koseye ne kadar yakinsa model o kadar iyidir. Macro-ortalama ROC,
        uc sinifin TPR degerleri ortak bir FPR ekseni uzerinde
        interpolasyonla ortalanarak bulunur.
    PR egrisi: Farkli esiklerde Precision vs. Recall.
        Dengesiz veride ROC'tan daha bilgilendiricidir, cunku cok sayidaki
        dogru negatiften etkilenmez. Yatay kesikli cizgi, o sinifin
        orani kadar basari gosteren rastgele modelin taban cizgisidir.
        AP (Average Precision) egri altindaki alanin ozetidir.
    """
    y_bin = label_binarize(y_test, classes=CLASSES)
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(15, 6.5))

    fpr_grid = np.linspace(0, 1, 500)
    tpr_interp = []
    for c, (name, color) in enumerate(zip(CLASS_NAMES, CLASS_COLORS)):
        fpr, tpr, _ = roc_curve(y_bin[:, c], y_proba[:, c])
        tpr_interp.append(np.interp(fpr_grid, fpr, tpr))
        ax_roc.plot(fpr, tpr, color=color,
                    label=f"{name} (AUC = {auc(fpr, tpr):.3f})")

        precision, recall, _ = precision_recall_curve(
            y_bin[:, c], y_proba[:, c]
        )
        ap = average_precision_score(y_bin[:, c], y_proba[:, c])
        ax_pr.plot(recall, precision, color=color,
                   label=f"{name} (AP = {ap:.3f})")
        ax_pr.axhline(y_bin[:, c].mean(), color=color, linestyle=":",
                      linewidth=0.8)

    macro_tpr = np.mean(tpr_interp, axis=0)
    ax_roc.plot(fpr_grid, macro_tpr, color="black", linestyle="--",
                label=f"Macro ort. (AUC = {auc(fpr_grid, macro_tpr):.3f})")
    ax_roc.plot([0, 1], [0, 1], color="grey", linestyle=":", linewidth=1)
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.set_title(f"ROC egrileri (One-vs-Rest) - {title_suffix}")
    ax_roc.legend(loc="lower right")

    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title(f"Precision-Recall egrileri - {title_suffix}")
    ax_pr.legend(loc="lower left")

    return _save_figure(fig, "xgb_roc_pr_curves.png")


# ---------------------------------------------------------------------------
# 6) Karmasiklik Matrisleri (3 Algoritma Yan Yana - 1x3 Satir-Normalize)
# ---------------------------------------------------------------------------
def get_all_champion_predictions(
    X_test: pd.DataFrame,
    xgb_champion,
    xgb_info: dict,
    tabnet_model,
) -> list:
    """Uc algoritmanin sampiyon konfigurasyonlarinin test tahminlerini uretir.

    9 kombinasyonun tamamini cizip bilgi kirliligi yaratmak yerine,
    model_results.csv tablosuna gore her algoritmanin EN IYI (en yuksek
    Macro F1) sonuc verdigi egitim seti secilir:
        * XGBoost      -> smote    (best_model.joblib uzerinden yuklenir)
        * RandomForest -> smote    (Step 3 parametreleriyle kisa surede
                                    yeniden egitilir)
        * TabNet       -> original (Adim 4'te yuklenen/egitilen model
                                    yeniden kullanilir)

    Tum egitimler SADECE ilgili egitim seti uzerinde yapilir; X_test
    yalnizca tahmin uretmek icin kullanilir (sifir veri sizintisi).
    """
    train_cache = {}

    def _get_train(set_name: str):
        if set_name not in train_cache:
            train_cache[set_name] = _read_train_set(set_name)
        return train_cache[set_name]

    results = []
    model_order = ["XGBoost", "RandomForest", "TabNet"]

    for model_name in model_order:
        best_set = _best_train_set(model_name)

        if (
            model_name == "XGBoost"
            and xgb_info.get("model") == "XGBoost"
            and xgb_info.get("train_set") == best_set
        ):
            model = xgb_champion
            print(f"  {model_name} ({best_set}): Kayitli sampiyon model "
                  f"kullanildi.")
        elif model_name == "TabNet":
            model = tabnet_model
            print(f"  {model_name} ({best_set}): Hazir TabNet modeli "
                  f"kullanildi.")
        else:
            print(f"  {model_name} ({best_set}): Step 3 parametreleriyle "
                  f"egitiliyor...")
            np.random.seed(RANDOM_STATE)
            X_tr, y_tr = _get_train(best_set)
            model = train_model(model_name, X_tr, y_tr)

        y_pred, _ = predict(model, model_name, X_test)
        results.append((model_name, best_set, y_pred))

    return results


def plot_all_models_confusion_matrices(
    y_test: np.ndarray,
    champion_preds: list,
) -> Path:
    """Uc algoritmanin satir-normalize karmasiklik matrislerini 1x3 cizer.

    Juri gereksinimi:
        * Tek figurde 1x3 yan yana alt grafik (XGBoost | RandomForest |
          TabNet).
        * Satir bazinda (gercek etiket uzerinden, normalize='true')
          normalizasyon: Her satirin toplami 1.00 olur ve kosegendeki
          deger dogrudan o sinifin Recall oranini (orn. 0.89) gosterir.
        * Neden satir-normalize? Sinif dengesizligi oldugu icin ham
          sayilarda cogunluk sinifi (Starter) renk olcegini domine eder;
          normalize matris ise azinlik siniflarindaki (Bench ve Star)
          yakalama basarisini adil ve dogrudan karsilastirilabilir kilar.
        * Uc alt grafikte de ayni renk olcegi [0, 1] kullanilir; boylece
          hucre koyuluklari modeller arasinda birebir kiyaslanabilir.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.8), sharey=True)
    pretty_set = {"original": "Original", "smote": "SMOTE", "ctgan": "CTGAN"}
    last_im = None

    for idx, (ax, (model_name, train_set, y_pred)) in enumerate(
        zip(axes, champion_preds)
    ):
        cm = confusion_matrix(
            y_test, y_pred, labels=CLASSES, normalize="true"
        )
        macro_f1 = f1_score(y_test, y_pred, average="macro")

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

        set_label = pretty_set.get(train_set, train_set)
        ax.set_title(
            f"{model_name} ({set_label})\nMacro F1 = {macro_f1:.3f}",
            fontsize=11,
        )
        ax.set_xlabel("Tahmin Edilen Sinif")
        if idx == 0:
            ax.set_ylabel("Gercek Sinif")
        else:
            ax.set_ylabel("")

    fig.suptitle(
        "Modeller Arasi Satir-Normalize Karmasiklik Matrisleri "
        "(Kosegen = Recall)",
        fontsize=14,
        y=1.03,
    )
    fig.tight_layout()
    if last_im is not None:
        fig.colorbar(
            last_im,
            ax=axes.ravel().tolist(),
            fraction=0.02,
            pad=0.02,
            label="Oran (Recall / Hata Orani)",
        )

    path = VISUALS_DIR / "all_models_confusion_matrices.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Kaydedildi: {path}")
    return path


# ---------------------------------------------------------------------------
# Ana Akis
# ---------------------------------------------------------------------------
def generate_final_plots():
    """Tum zorunlu final grafiklerini sirayla uretir."""
    VISUALS_DIR.mkdir(parents=True, exist_ok=True)

    # Ortak veriler.
    X_train, y_train = _read_xy("X_train", "y_train")
    X_smote, y_smote = _read_xy("X_train_smote", "y_train_smote")
    X_ctgan, y_ctgan = _read_xy("X_train_ctgan", "y_train_ctgan")
    X_test, y_test = _read_xy("X_test", "y_test")

    n_real = len(X_train)
    X_smote_syn, y_smote_syn = _split_synthetic_rows(X_smote, y_smote, n_real)
    X_ctgan_syn, _ = _split_synthetic_rows(X_ctgan, y_ctgan, n_real)

    # Sentetik satirlarin ait oldugu (azinlik) siniflarin gercek satirlari.
    minority = np.unique(y_smote_syn)
    X_real_min = X_train[np.isin(y_train, minority)]

    print("\n[1/6] Eksik veri ve veri genel bakisi")
    plot_missingness()
    plot_class_distribution(
        {"Orijinal": y_train, "SMOTE": y_smote, "CTGAN": y_ctgan}
    )

    print("\n[2/6] KDE dagilimlari")
    plot_kde_distributions(X_real_min, X_smote_syn, X_ctgan_syn)

    print("\n[3/6] Korelasyon farki")
    plot_correlation_delta(X_real_min, X_smote_syn, X_ctgan_syn)

    print("\n[4/6] TabNet dikkat maskeleri")
    tabnet = load_or_train_tabnet()
    plot_tabnet_masks(tabnet, X_test)

    # Genel sampiyon model (XGBoost - SMOTE) tahminleri.
    champion, info = load_champion()
    title_suffix = (f"{info.get('model', type(champion).__name__)} "
                    f"({info.get('train_set', '?')})")
    y_proba = champion.predict_proba(X_test)

    print("\n[5/6] PR ve ROC egrileri (Sampiyon XGBoost)")
    plot_roc_pr_curves(y_test, y_proba, title_suffix)

    print("\n[6/6] Yan yana normalize karmasiklik matrisleri (3 model)")
    champion_preds = get_all_champion_predictions(
        X_test, champion, info, tabnet
    )
    plot_all_models_confusion_matrices(y_test, champion_preds)

    print(f"\nTum grafikler kaydedildi: {VISUALS_DIR}")


if __name__ == "__main__":
    generate_final_plots()
