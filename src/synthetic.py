"""Sentetik veri uretimi ve istatistiksel sadakat (fidelity) olcumu modulu.

Bu modul sinif dengesizligini (class imbalance) gidermek icin SADECE egitim
verisi (X_train / y_train) uzerinde iki farkli sentetik veri teknigi uygular:

    1. Klasik yontem  : SMOTE (imblearn)
    2. Derin uretken  : CTGAN (bagimsiz ctgan paketi)

Ardindan uretilen sentetik satirlarin gercek veriye ne kadar benzedigini
iki istatistiksel olcutle degerlendirir:

    * Kolmogorov-Smirnov (KS) iki orneklem testi (ozellik bazinda)
    * Korelasyon matrisi farki (ozellikler arasi iliskilerin korunmasi)

ONEMLI: Test setine (X_test / y_test) bu modulde HIC dokunulmaz. Sentetik
veri sadece egitim setini zenginlestirmek icindir; test seti modelin gercek
dunya performansini olcmek icin "saf" ve gercek kalmalidir. Test setine
sentetik veri eklemek, modelin kendi urettigi veriyle sinanmasi anlamina
gelir ve sonuclari yapay olarak sisirir.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from ctgan import CTGAN
from imblearn.over_sampling import SMOTE
from scipy.stats import ks_2samp

# ---------------------------------------------------------------------------
# Sabitler (Constants)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"

TARGET_COL = "success_level"
RANDOM_STATE = 42

# Sinif numaralarinin okunabilir isimleri (terminal ciktisi icin).
CLASS_NAMES = {0: "Bench", 1: "Starter", 2: "Star"}

# CTGAN egitim tur (epoch) sayisi. Daha fazla epoch = genelde daha iyi
# kalite ama daha uzun sure.
CTGAN_EPOCHS = 100

# Kosullu ornekleme icin en fazla kac tur uretim denenecegi.
CTGAN_MAX_SAMPLING_ROUNDS = 50

# Bu sayidan az farkli degere sahip sayisal sutunlar (orn. was_drafted,
# draft_round) CTGAN'a "kategorik" olarak tanitilir. Aksi halde CTGAN bu
# sutunlari surekli kabul edip 0.37 gibi gercekte var olmayan ara degerler
# uretebilir.
DISCRETE_MAX_UNIQUE = 10

# KS testinde anlamlilik duzeyi (alpha).
KS_ALPHA = 0.05


# ---------------------------------------------------------------------------
# 1) Veri Yukleme
# ---------------------------------------------------------------------------
def load_train_data():
    """``outputs/`` altindan SADECE egitim verisini okur.

    y_train parquet dosyasinda tek sutunlu DataFrame olarak saklandigi icin
    ilk sutunu Series olarak aliyoruz.
    """
    X_train = pd.read_parquet(OUTPUT_DIR / "X_train.parquet")
    y_train = pd.read_parquet(OUTPUT_DIR / "y_train.parquet").iloc[:, 0]
    y_train = y_train.astype(int).rename(TARGET_COL)
    return X_train, y_train


def get_class_deficits(y: pd.Series) -> dict:
    """Her azinlik sinifinin cogunluk sinifina ulasmak icin eksik sayisi.

    Ornek: {0: 5000, 1: 12000, 2: 2500} ise cogunluk sinifi 1'dir ve
    cikti {0: 7000, 2: 9500} olur. Bu sayilar, her iki yontemde de kac
    sentetik satir uretilecegini belirler (adil karsilastirma).
    """
    counts = y.value_counts()
    majority_count = counts.max()
    return {
        int(cls): int(majority_count - cnt)
        for cls, cnt in counts.items()
        if cnt < majority_count
    }


# ---------------------------------------------------------------------------
# 2) Yontem 1: SMOTE (Klasik)
# ---------------------------------------------------------------------------
def generate_smote(X: pd.DataFrame, y: pd.Series):
    """SMOTE ile tum azinlik siniflarini cogunluk sinifi boyutuna esitler.

    SMOTE (Synthetic Minority Over-sampling Technique) nasil calisir?
        1. Azinlik sinifindan bir ornek (x) secilir.
        2. Ayni siniftan en yakin k komsusu (varsayilan k=5) bulunur.
        3. Komsulardan biri (x_nn) rastgele secilir.
        4. Yeni ornek iki nokta arasindaki dogru parcasi uzerinde uretilir:
               x_yeni = x + lambda * (x_nn - x),  lambda ~ U(0, 1)
    Yani SMOTE "kopyalama" yapmaz, mevcut ornekler arasinda interpolasyon
    yapar. Avantaji: hizli ve basit. Dezavantaji: sadece dogrusal ara
    noktalar urettigi icin dagilimin seklini tam ogrenemez ve siniflar
    arasindaki sinira gurultulu ornekler ekleyebilir.

    Neden mesafe tabanli SMOTE burada uygun?
        Step 1'de tum ozellikler RobustScaler ile olceklendi ve eksik
        degerler dolduruldu; SMOTE'un ihtiyac duydugu "NaN olmayan, ayni
        olcekte sayisal veri" sarti saglanmis durumda.
    """
    # 'not majority': cogunluk sinifi haric tum siniflar cogunluk sayisina
    # tamamlanir (imblearn'deki 'auto' ile ayni davranis).
    smote = SMOTE(
        sampling_strategy="not majority",
        k_neighbors=5,
        random_state=RANDOM_STATE,
    )
    X_res, y_res = smote.fit_resample(X, y)

    # imblearn, orijinal satirlari basa, sentetik satirlari sona ekler.
    # Bu sayede sadece yeni uretilen satirlari ayirip sadakat olcumunde
    # kullanabiliyoruz.
    X_res = pd.DataFrame(X_res, columns=X.columns)
    y_res = pd.Series(y_res, name=TARGET_COL).astype(int)
    n_real = len(X)
    X_syn = X_res.iloc[n_real:].reset_index(drop=True)
    y_syn = y_res.iloc[n_real:].reset_index(drop=True)

    return (
        X_res.reset_index(drop=True),
        y_res.reset_index(drop=True),
        X_syn,
        y_syn,
    )


# ---------------------------------------------------------------------------
# 3) Yontem 2: CTGAN (Derin Uretken Model)
# ---------------------------------------------------------------------------
def _detect_discrete_columns(df: pd.DataFrame) -> list:
    """Az sayida farkli degere sahip sutunlari kategorik kabul eder."""
    return [
        col for col in df.columns
        if df[col].nunique() <= DISCRETE_MAX_UNIQUE
    ]


def _set_seeds():
    """Tekrarlanabilirlik icin numpy ve torch tohumlarini sabitler."""
    np.random.seed(RANDOM_STATE)
    try:
        import torch
        torch.manual_seed(RANDOM_STATE)
    except ImportError:
        pass


def _fit_ctgan(data: pd.DataFrame, discrete_cols: list) -> CTGAN:
    """Bagimsiz ``ctgan`` paketiyle CTGAN modelini egitir.

    discrete_columns parametresi CTGAN'a hangi sutunlarin kategorik
    oldugunu soyler. Kategorik sutunlar one-hot kodlanir ve kosullu vektor
    (conditional vector) olarak kullanilabilir; surekli sutunlar ise
    mode-specific normalization ile kodlanir.
    """
    model = CTGAN(epochs=CTGAN_EPOCHS, verbose=True)
    model.fit(data, discrete_columns=discrete_cols)
    return model


def _sample_minority_classes(model: CTGAN, deficits: dict) -> pd.DataFrame:
    """Her azinlik sinifi icin eksik sayida sentetik satir uretir.

    ctgan paketindeki kosullu ornekleme (condition_column/condition_value)
    sonucu GARANTI etmez: kosul, uretecin girdisine verilen bir "ipucu"dur
    ve uretec bazen farkli sinifta satir uretebilir. Bu yuzden istenen
    siniftan yeterli satir toplanana kadar uretip filtreliyoruz
    (rejection sampling). Sonsuz donguye girmemek icin deneme sayisi
    sinirlandirildi.
    """
    parts = []
    for cls, n_rows in deficits.items():
        batches, n_collected = [], 0
        for _ in range(CTGAN_MAX_SAMPLING_ROUNDS):
            if n_collected >= n_rows:
                break
            batch = model.sample(
                n_rows,
                condition_column=TARGET_COL,
                condition_value=cls,
            )
            batch = batch[batch[TARGET_COL] == cls]
            batches.append(batch)
            n_collected += len(batch)
        if n_collected < n_rows:
            raise RuntimeError(
                f"CTGAN {cls} sinifi icin yeterli satir uretemedi "
                f"({n_collected}/{n_rows}). Epoch sayisini artirin."
            )
        class_rows = pd.concat(batches, ignore_index=True)
        parts.append(class_rows.iloc[:n_rows])
    return pd.concat(parts, ignore_index=True)


def generate_ctgan(X: pd.DataFrame, y: pd.Series):
    """CTGAN ile azinlik siniflarini cogunluk sinifi boyutuna esitler.

    CTGAN (Conditional Tabular GAN) nasil calisir?
        * GAN mimarisi: Bir Uretec (Generator) rastgele gurultuden sahte
          satirlar uretir; bir Ayirt Edici (Discriminator/Critic) satirin
          gercek mi sahte mi oldugunu tahmin etmeye calisir. Ikisi birbirine
          karsi egitildikce uretec gercekci veri uretmeyi ogrenir.
        * Mode-specific normalization: Sayisal sutunlar genelde cok tepeli
          (multimodal) ve carpik dagilir. CTGAN her sutunu bir Gauss Karisim
          Modeli (VGM) ile modelleyip degerleri "hangi tepe + tepe icindeki
          konum" seklinde kodlar. Bu, SMOTE'un yakalayamadigi karmasik
          dagilim sekillerini ogrenmesini saglar.
        * Conditional vector + training-by-sampling: Egitim sirasinda
          kategorik sutunlarin her degeri esit sansla kosul olarak secilir.
          Boylece nadir siniflar (orn. Star) da iyi ogrenilir ve uretim
          sirasinda "sadece Star sinifindan uret" diyebiliriz.

    Neden hedef sutunu (success_level) da modele veriyoruz?
        CTGAN'in ozellikler ile sinif arasindaki iliskiyi ogrenmesi ve
        istenen siniftan kosullu uretim yapabilmesi icin hedef, egitim
        tablosunun bir sutunu olarak (kategorik) verilir. Uretimden sonra
        tekrar X ve y olarak ayrilir.
    """
    _set_seeds()
    deficits = get_class_deficits(y)

    # X ve y'yi tek tabloda birlestiriyoruz.
    data = X.copy()
    data[TARGET_COL] = y.values

    discrete_cols = _detect_discrete_columns(X) + [TARGET_COL]

    print(f"[CTGAN] Egitim basliyor ({CTGAN_EPOCHS} epoch, "
          f"{len(discrete_cols)} kategorik sutun)...")
    model = _fit_ctgan(data, discrete_cols)
    synthetic = _sample_minority_classes(model, deficits)

    # Sentetik tabloyu X ve y olarak ayir; sutun sirasini gercekle ayni tut.
    X_syn = synthetic[X.columns].astype(float).reset_index(drop=True)
    y_syn = synthetic[TARGET_COL].astype(int).rename(TARGET_COL)
    y_syn = y_syn.reset_index(drop=True)

    # Gercek egitim verisi + sentetik azinlik satirlari = dengeli set.
    X_aug = pd.concat([X, X_syn], ignore_index=True)
    y_aug = pd.concat([y, y_syn], ignore_index=True).rename(TARGET_COL)
    return X_aug, y_aug, X_syn, y_syn


# ---------------------------------------------------------------------------
# 4) Istatistiksel Sadakat (Fidelity) Olcumu
# ---------------------------------------------------------------------------
def evaluate_fidelity(X_real, y_real, X_syn, y_syn):
    """Sentetik satirlarin gercek veriye istatistiksel benzerligini olcer.

    Karsilastirma SINIF BAZINDA yapilir:
        Sentetik satirlar sadece azinlik siniflarindan uretildi. Bunlari
        tum gercek veriyle (cogunluk sinifi dahil) karsilastirmak elma ile
        armudu karsilastirmak olurdu. Bu yuzden "sentetik Star" satirlari
        "gercek Star" satirlariyla, "sentetik Bench" satirlari "gercek Bench"
        satirlariyla karsilastirilir. Sonuclar, her siniftan uretilen satir
        sayisina gore agirlikli ortalama ile tek skora indirgenir.

    Metrik 1 - Kolmogorov-Smirnov (KS) iki orneklem testi:
        Iki orneklemin AYNI surekli dagilimdan gelip gelmedigini test eder.
        KS istatistigi (D), iki birikimli dagilim fonksiyonu (ECDF)
        arasindaki en buyuk dikey mesafedir:
            D = max_x | F_gercek(x) - F_sentetik(x) |
        * D = 0 -> dagilimlar birebir ayni, D = 1 -> tamamen farkli.
        * "KS benzerlik skoru" = 1 - D (yuksek = iyi). SDMetrics
          kutuphanesindeki KSComplement metrigi de bu sekilde tanimlidir.
        * p-degeri < 0.05 ise "dagilimlar ayni" sifir hipotezi reddedilir.
          Not: Binlerce satirlik orneklemlerde test cok hassastir; kucuk ve
          pratikte onemsiz farklar bile anlamli cikabilir. Bu yuzden asil
          yorumu D istatistigi uzerinden yapiyoruz, p-degeri destekleyicidir.

    Metrik 2 - Korelasyon farki (Correlation Delta):
        KS her ozelligi TEK BASINA inceler; ozellikler arasi iliskileri
        (orn. sut atisi arttikca sayinin artmasi) olcmez. Bunun icin gercek
        ve sentetik verinin Pearson korelasyon matrisleri hesaplanir ve
        ortalama mutlak fark alinir:
            delta = ortalama | corr_gercek(i, j) - corr_sentetik(i, j) |
        * 0'a yakin -> ozellikler arasi iliski yapisi korunmus.

    Returns:
        summary (dict): ortalama KS istatistigi, KS benzerlik skoru,
            p < alpha olan ozellik orani ve ortalama korelasyon farki.
        ks_table (DataFrame): ozellik bazinda agirlikli KS istatistigi.
    """
    weights = y_syn.value_counts()
    total = weights.sum()

    ks_stat = pd.Series(0.0, index=X_real.columns)
    ks_reject = pd.Series(0.0, index=X_real.columns)
    corr_delta = 0.0

    for cls, n_syn in weights.items():
        real_c = X_real[y_real.values == cls]
        syn_c = X_syn[y_syn.values == cls]
        w = n_syn / total

        # Ozellik bazinda KS testi.
        for col in X_real.columns:
            result = ks_2samp(real_c[col], syn_c[col])
            ks_stat[col] += w * result.statistic
            ks_reject[col] += w * float(result.pvalue < KS_ALPHA)

        # Korelasyon matrisi farki. Sabit (varyansi 0) sutunlarda korelasyon
        # tanimsiz (NaN) oldugu icin bu hucreler 0 kabul edilir.
        corr_real = real_c.corr().fillna(0.0)
        corr_syn = syn_c.corr().fillna(0.0)
        diff = (corr_real - corr_syn).abs().to_numpy()
        # Kosegen (bir ozelligin kendisiyle korelasyonu = 1) karsilastirmaya
        # dahil edilmez; sadece ust ucgen alinir (matris simetrik).
        upper = diff[np.triu_indices_from(diff, k=1)]
        corr_delta += w * upper.mean()

    summary = {
        "mean_ks_statistic": ks_stat.mean(),
        "ks_similarity_score": 1.0 - ks_stat.mean(),
        "share_features_p_below_alpha": ks_reject.mean(),
        "mean_abs_corr_delta": corr_delta,
    }
    ks_table = ks_stat.sort_values(ascending=False).rename("ks_statistic")
    return summary, ks_table


# ---------------------------------------------------------------------------
# 5) Kayit ve Ana Akis
# ---------------------------------------------------------------------------
def save_augmented(X_aug, y_aug, suffix):
    """Zenginlestirilmis egitim setini parquet olarak kaydeder."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X_aug.to_parquet(OUTPUT_DIR / f"X_train_{suffix}.parquet", index=False)
    y_aug.to_frame().to_parquet(
        OUTPUT_DIR / f"y_train_{suffix}.parquet", index=False
    )


def _print_distribution(title, y):
    """Sinif dagilimini sayi ve yuzde olarak yazdirir."""
    counts = y.value_counts().sort_index()
    print(f"\n{title} (toplam: {len(y)})")
    for cls, cnt in counts.items():
        name = CLASS_NAMES.get(int(cls), str(cls))
        print(f"  {int(cls)} ({name:<7}): {cnt:>6}  ({cnt / len(y):.1%})")


def _print_fidelity(method, summary, ks_table, top_n=5):
    """Sadakat skorlarini okunabilir bicimde yazdirir."""
    print(f"\n[{method}] Istatistiksel Sadakat (Fidelity)")
    print(f"  Ortalama KS istatistigi (D)    : "
          f"{summary['mean_ks_statistic']:.4f}  (0 = ayni)")
    print(f"  KS benzerlik skoru (1 - D)     : "
          f"{summary['ks_similarity_score']:.4f}  (1 = ayni)")
    print(f"  p < {KS_ALPHA} olan ozellik orani   : "
          f"{summary['share_features_p_below_alpha']:.1%}")
    print(f"  Ort. mutlak korelasyon farki   : "
          f"{summary['mean_abs_corr_delta']:.4f}  (0 = ayni)")
    print(f"  En kotu {top_n} ozellik (KS D):")
    for col, val in ks_table.head(top_n).items():
        print(f"    {col:<20} {val:.4f}")


def run_synthetic_generation():
    """Sentetik veri uretim ve sadakat olcum akisinin tamamini calistirir."""
    X_train, y_train = load_train_data()
    _print_distribution("Orijinal X_train sinif dagilimi", y_train)

    # Yontem 1: SMOTE
    X_smote, y_smote, X_syn_smote, y_syn_smote = generate_smote(
        X_train, y_train
    )
    save_augmented(X_smote, y_smote, "smote")
    _print_distribution("SMOTE sonrasi sinif dagilimi", y_smote)

    # Yontem 2: CTGAN
    X_ctgan, y_ctgan, X_syn_ctgan, y_syn_ctgan = generate_ctgan(
        X_train, y_train
    )
    save_augmented(X_ctgan, y_ctgan, "ctgan")
    _print_distribution("CTGAN sonrasi sinif dagilimi", y_ctgan)

    # Sadakat olcumu: sadece YENI uretilen satirlar gercek veriyle
    # karsilastirilir (gercek satirlar dahil edilseydi skorlar yapay olarak
    # iyi gorunurdu).
    smote_summary, smote_ks = evaluate_fidelity(
        X_train, y_train, X_syn_smote, y_syn_smote
    )
    ctgan_summary, ctgan_ks = evaluate_fidelity(
        X_train, y_train, X_syn_ctgan, y_syn_ctgan
    )

    print("\n" + "=" * 60)
    print("SENTETIK VERI SADAKAT KARSILASTIRMASI")
    print("=" * 60)
    _print_fidelity("SMOTE", smote_summary, smote_ks)
    _print_fidelity("CTGAN", ctgan_summary, ctgan_ks)
    print(f"\nDosyalar kaydedildi: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_synthetic_generation()
