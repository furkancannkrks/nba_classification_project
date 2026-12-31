"""Model aciklanabilirligi (Explainability) - SHAP grafikleri modulu.

Bu modul, Faz 3'te secilen en iyi agac modelini (hiperparametre optimizasyonlu
XGBoost) SHAP (SHapley Additive exPlanations) ile aciklar ve iki grafik uretir:

    1. SHAP Bar Plot      : Global ozellik onemi (genel olarak hangi
                            istatistikler en cok onemli?).
    2. SHAP Beeswarm Plot : Her sinif icin, bir ozelligin YUKSEK / DUSUK
                            degerlerinin modelin kararini hangi yone
                            ittigini gosterir.

Aciklama SADECE gercek ve dokunulmamis test seti (X_test) uzerinde yapilir.
Boylece modelin, egitimde gormedigi oyuncular icin nasil karar verdigini
inceleriz. Bu adimda hicbir model egitimi / fit islemi yapilmaz.
"""

import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import shap

# Grafik penceresi acmadan (ekransiz) dosyaya cizim yapabilmek icin
# 'Agg' arka ucu kullanilir. pyplot'tan ONCE ayarlanmalidir.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ---------------------------------------------------------------------------
# Sabitler (Constants)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "models"
VISUALS_DIR = PROJECT_ROOT / "visuals"

MODEL_PATH = MODELS_DIR / "best_model.joblib"
MODEL_INFO_PATH = MODELS_DIR / "best_model_info.json"
X_TEST_PATH = OUTPUT_DIR / "X_test.parquet"

# Sinif indeksleri -> okunabilir isimler (grafik etiketleri icin).
CLASS_NAMES = ["Bench", "Starter", "Star"]

# Grafiklerde gosterilecek en onemli ozellik sayisi.
MAX_DISPLAY = 20

# Yuksek cozunurluk (rapor / sunum icin).
DPI = 300


# ---------------------------------------------------------------------------
# 1) Model ve Veri Yukleme
# ---------------------------------------------------------------------------
def load_model_and_data():
    """Kaydedilmis en iyi TreeSHAP modelini ve test setini yukler.

    models/best_model_info.json icindeki 'best_tree_shap_model' anahtarini
    kontrol eder; yoksa dogrudan best_model.joblib dosyasini yukler.
    """
    target_path = MODEL_PATH
    if MODEL_INFO_PATH.exists():
        with open(MODEL_INFO_PATH, encoding="utf-8") as f_info:
            info = json.load(f_info)
        tree_meta = info.get("best_tree_shap_model", {})
        if "model_path" in tree_meta:
            target_path = MODELS_DIR / tree_meta["model_path"]

    model = joblib.load(target_path)
    X_test = pd.read_parquet(X_TEST_PATH)

    # XGBoost (sklearn API) egitimde gordugu sutun isimlerini saklar.
    expected = getattr(model, "feature_names_in_", None)
    if expected is not None:
        assert list(expected) == list(X_test.columns), (
            "Test seti sutunlari modelin egitim sutunlariyla uyusmuyor!"
        )
    return model, X_test


# ---------------------------------------------------------------------------
# 2) SHAP Degerlerinin Hesaplanmasi
# ---------------------------------------------------------------------------
def compute_shap_values(model, X: pd.DataFrame) -> np.ndarray:
    """TreeExplainer ile SHAP degerlerini hesaplar.

    SHAP nedir?
        Oyun teorisindeki Shapley degerlerine dayanir. Her tahmin bir
        "oyun", her ozellik bir "oyuncu" gibi dusunulur. Bir ozelligin
        SHAP degeri, o ozelligin tahmini ortalama tahminden (base value)
        ne kadar yukari veya asagi ittigidir. Toplamsallik ozelligi:
            tahmin(x) = base_value + sum(SHAP degerleri)
        Pozitif SHAP -> ilgili sinifin olasiligini ARTIRIR,
        negatif SHAP -> AZALTIR.

    Neden TreeExplainer?
        Genel amacli KernelExplainer modeli kara kutu gibi orneklemeyle
        aciklar; cok yavas ve yaklasiktir. TreeExplainer ise agac yapisini
        dogrudan kullanarak SHAP degerlerini TAM (exact) ve polinom surede
        hesaplar. XGBoost gibi agac modelleri icin en dogru secimdir.

    Cok sinifli (3 sinif) durum:
        XGBoost her sinif icin ayri bir skor (log-odds / margin) uretir.
        Bu yuzden her sinif icin ayri SHAP matrisi vardir. SHAP surumune
        gore cikti ya 3 elemanli liste ya da (n, ozellik, sinif) boyutlu
        3B dizi olarak gelir; ikisini de (n, ozellik, sinif) bicimine
        standartlastiriyoruz.

    Returns:
        np.ndarray: (satir sayisi, ozellik sayisi, sinif sayisi)
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    if isinstance(shap_values, list):
        # Eski SHAP surumleri: [sinif0 (n, f), sinif1 (n, f), sinif2 (n, f)]
        shap_values = np.stack(shap_values, axis=-1)
    shap_values = np.asarray(shap_values)

    assert shap_values.shape == (X.shape[0], X.shape[1], len(CLASS_NAMES)), (
        f"Beklenmeyen SHAP boyutu: {shap_values.shape}"
    )
    return shap_values


# ---------------------------------------------------------------------------
# 3) Grafikler
# ---------------------------------------------------------------------------
def _save_current_figure(path: Path):
    """Aktif matplotlib figurunu yuksek cozunurlukte kaydeder ve kapatir.

    Figurlerin kapatilmasi bellek sizintisini onler (cok sayida grafik
    uretildiginde matplotlib figurleri bellekte birikir).
    """
    plt.tight_layout()
    plt.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close("all")


def plot_feature_importance(shap_values: np.ndarray, X: pd.DataFrame):
    """SHAP Bar Plot: global ozellik onemi.

    Her ozellik icin onem skoru = ortalama |SHAP degeri|. Mutlak deger
    alinir cunku yon (artirma / azaltma) degil, ETKININ BUYUKLUGU olculur.

    Cok sinifli versiyonda her cubuk sinif renklerine bolunmustur
    (stacked bar): Cubugun toplam uzunlugu ozelligin genel onemini, her
    renkli parca ise o ozelligin hangi sinifin kararina ne kadar katkida
    bulundugunu gosterir.
    """
    # summary_plot cok sinifli bar grafigi icin sinif basina liste bekler.
    per_class = [shap_values[:, :, c] for c in range(len(CLASS_NAMES))]

    shap.summary_plot(
        per_class,
        X,
        plot_type="bar",
        class_names=CLASS_NAMES,
        max_display=MAX_DISPLAY,
        show=False,
    )
    plt.title("SHAP Global Feature Importance (average |SHAP|) - XGBoost")
    path = VISUALS_DIR / "shap_feature_importance.png"
    _save_current_figure(path)
    return path


def plot_beeswarm_per_class(shap_values: np.ndarray, X: pd.DataFrame):
    """SHAP Beeswarm (Summary) Plot: her sinif icin ayri grafik.

    Grafik nasil okunur?
        * Her satir bir ozellik; ozellikler onem sirasina gore dizilir.
        * Her nokta test setindeki bir oyuncu-sezon satiridir.
        * Yatay eksen (x): SHAP degeri. Sagda (pozitif) -> o sinifin
          olasiligini artirir; solda (negatif) -> azaltir.
        * Renk: Ozelligin GERCEK degeri. Kirmizi = yuksek, mavi = dusuk.
    Ornek yorum: "Star" grafiginde 'mp' (dakika) icin kirmizi noktalar
    sagda ise, cok dakika alan oyuncularin Star olarak tahmin edilme
    olasiligi artiyor demektir.

    Not: Step 1'de RobustScaler uygulandigi icin renkler olceklenmis
    degerlere dayanir; ancak olcekleme monoton oldugu icin "yuksek / dusuk"
    yorumu aynen gecerlidir.

    Her sinif icin ayri dosya uretilir, cunku bir ozellik bir sinifi
    artirirken digerini azaltabilir (orn. yuksek dakika Star'i artirir,
    Bench'i azaltir).
    """
    paths = []
    for c, class_name in enumerate(CLASS_NAMES):
        shap.summary_plot(
            shap_values[:, :, c],
            X,
            max_display=MAX_DISPLAY,
            show=False,
        )
        plt.title(f"SHAP Beeswarm - Class {c}: {class_name}")
        path = VISUALS_DIR / f"shap_summary_{class_name.lower()}.png"
        _save_current_figure(path)
        paths.append(path)
    return paths


# ---------------------------------------------------------------------------
# 4) Ana Akis
# ---------------------------------------------------------------------------
def generate_shap_plots():
    """Modeli yukler, SHAP degerlerini hesaplar ve grafikleri kaydeder."""
    VISUALS_DIR.mkdir(parents=True, exist_ok=True)

    model, X_test = load_model_and_data()
    print(f"Model yuklendi : {type(model).__name__} ({MODEL_PATH.name})")
    print(f"X_test boyutu  : {X_test.shape}")

    shap_values = compute_shap_values(model, X_test)
    print(f"SHAP boyutu    : {shap_values.shape} (satir, ozellik, sinif)")

    bar_path = plot_feature_importance(shap_values, X_test)
    beeswarm_paths = plot_beeswarm_per_class(shap_values, X_test)

    # Terminale en onemli 10 ozelligi de yazdiriyoruz (sunum notu icin).
    importance = pd.Series(
        np.abs(shap_values).mean(axis=(0, 2)), index=X_test.columns
    ).sort_values(ascending=False)
    print("\nEn onemli 10 ozellik (ortalama |SHAP|, tum siniflar):")
    for feature, value in importance.head(10).items():
        print(f"  {feature:<20} {value:.4f}")

    print("\nKaydedilen grafikler:")
    for path in [bar_path, *beeswarm_paths]:
        print(f"  {path}")


if __name__ == "__main__":
    generate_shap_plots()
