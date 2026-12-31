"""Sentetik veri uretimi, TSTR veri seti ve istatistiksel sadakat modulu.

Bu modul sinif dengesizligini (class imbalance) gidermek ve sentetik veri
kalitesini olcmek icin SADECE egitim verisi (X_train / y_train) uzerinde
calisir:

    1. Klasik cogaltma  : SMOTE (X_train_smote / y_train_smote)
    2. Derin cogaltma   : CTGAN (X_train_ctgan / y_train_ctgan)
    3. Saf TSTR veri seti: %100 sentetik CTGAN egitim seti
       (X_train_ctgan_tstr / y_train_ctgan_tstr - gercek X_train ile birebir
       ayni satir sayisi [18,180] ve sinif dagilimi [{0: 5974, 1: 10555,
       2: 1651}]). Boylece Adim 3'te elma-elma TSTR (Train on Synthetic,
       Test on Real) vs. TRTR (Train on Real, Test on Real) karsilastirmasi
       yapilabilir.

Istatistiksel sadakat (fidelity) raporu (outputs/synthetic_fidelity_report.csv)
uc tamamlayici metrik hesaplar (SADECE gercek X_train'e karsi):
    * Kolmogorov-Smirnov (KS) iki orneklem testi (ks_2samp)
    * Wasserstein Mesafesi / Earth Mover's Distance (wasserstein_distance)
    * Korelasyon matrisi mutlak farki (|corr_real - corr_synth|)

ONEMLI: Test setine (X_test / y_test) bu modulde HIC dokunulmaz (sifir
veri sizintisi / zero data leakage).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from ctgan import CTGAN
from imblearn.over_sampling import SMOTE
from scipy.stats import ks_2samp, wasserstein_distance

# ---------------------------------------------------------------------------
# Sabitler (Constants)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIDELITY_REPORT_PATH = OUTPUT_DIR / "synthetic_fidelity_report.csv"

TARGET_COL = "success_level"
RANDOM_STATE = 42

# Sinif numaralarinin okunabilir isimleri (terminal ve rapor ciktisi icin).
CLASS_NAMES = {0: "Bench", 1: "Starter", 2: "Star"}

# CTGAN egitim tur (epoch) sayisi. Mevcut pipeline ile birebir ayni tutuldu.
CTGAN_EPOCHS = 100

# Kosullu ornekleme icin en fazla kac tur uretim denenecegi.
CTGAN_MAX_SAMPLING_ROUNDS = 100

# Bu sayidan az farkli degere sahip sayisal sutunlar (orn. was_drafted,
# draft_round) CTGAN'a "kategorik" olarak tanitilir.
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
    y_train = y_train.astype(np.int64).rename(TARGET_COL)
    return X_train, y_train


def get_class_deficits(y: pd.Series) -> dict:
    """Her azinlik sinifinin cogunluk sinifina ulasmak icin eksik sayisi.

    Ornek: {1: 10555, 0: 5974, 2: 1651} ise cogunluk sinifi 1'dir ve
    cikti {0: 4581, 2: 8904} olur.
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

    SMOTE (Synthetic Minority Over-sampling Technique), her azinlik ornegi
    ile ayni siniftaki en yakin k=5 komsusu arasinda dogrusal interpolasyon
    yaparak yeni sentetik ornekler uretir.
    """
    smote = SMOTE(
        sampling_strategy="not majority",
        k_neighbors=5,
        random_state=RANDOM_STATE,
    )
    X_res, y_res = smote.fit_resample(X, y)

    # imblearn, orijinal satirlari basa, sentetik satirlari sona ekler.
    X_res = pd.DataFrame(X_res, columns=X.columns).astype(X.dtypes)
    y_res = pd.Series(y_res, name=TARGET_COL).astype(y.dtype)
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
# 3) Yontem 2: CTGAN (Cogaltma + Saf TSTR Veri Seti)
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
    """Bagimsiz ``ctgan`` paketiyle global CTGAN modelini egitir.

    discrete_columns parametresi CTGAN'a hangi sutunlarin kategorik
    oldugunu bildirir; boylece hedef sutun (success_level) uzerinden
    her sinif icin kosullu ornekleme (conditional sampling) yapilabilir.
    """
    model = CTGAN(epochs=CTGAN_EPOCHS, verbose=True)
    model.fit(data, discrete_columns=discrete_cols)
    return model


def _sample_by_class_counts(model: CTGAN, class_counts: dict) -> pd.DataFrame:
    """Verilen {sinif: adet} sozlugune gore kosullu sentetik satir uretir.

    ctgan paketindeki condition_column / condition_value yumusak bir
    kosuldur (sonucu %100 garanti etmez). Bu nedenle hedef siniftan tam
    istenen sayida satir toplanana kadar rejection sampling uygulanir.
    """
    parts = []
    for cls, n_rows in class_counts.items():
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
    """Global CTGAN modelini egitir ve azinlik cogaltma setini uretir.

    Mevcut boru hattiyla tam tutarlilik icin once azinlik eksikleri
    (deficits) ayni tohum ve ayni RNG sirasiyla uretilir; egitilmis global
    model de TSTR uretiminde yeniden kullanilmak uzere dondurulur.
    """
    _set_seeds()
    deficits = get_class_deficits(y)

    data = X.copy()
    data[TARGET_COL] = y.values
    discrete_cols = _detect_discrete_columns(X) + [TARGET_COL]

    print(f"[CTGAN] Egitim basliyor ({CTGAN_EPOCHS} epoch, "
          f"{len(discrete_cols)} kategorik sutun)...")
    model = _fit_ctgan(data, discrete_cols)
    synthetic = _sample_by_class_counts(model, deficits)

    X_syn = synthetic[X.columns].astype(X.dtypes).reset_index(drop=True)
    y_syn = synthetic[TARGET_COL].astype(y.dtype).rename(TARGET_COL)
    y_syn = y_syn.reset_index(drop=True)

    X_aug = pd.concat([X, X_syn], ignore_index=True)
    y_aug = pd.concat([y, y_syn], ignore_index=True).rename(TARGET_COL)
    return X_aug, y_aug, X_syn, y_syn, model


def generate_ctgan_tstr(model: CTGAN, X: pd.DataFrame, y: pd.Series):
    """%100 sentetik TSTR (Train on Synthetic, Test on Real) seti uretir.

    Neden Pure TSTR?
        Cogaltilmis setlerde (X_train_ctgan) gercek satirlar da bulundugu
        icin model gercek veriden dogrudan yararlanir. Saf TSTR testinde ise
        model YALNIZCA sentetik satirlarla egitilir ve gercek X_test
        uzerinde sinanir. Adil (apples-to-apples) bir TSTR vs. TRTR
        karsilastirmasi icin uretilen set, gercek X_train ile birebir ayni
        satir sayisina (18,180) ve sinif dagilimina ({0: 5974, 1: 10555,
        2: 1651}) sahip olmalidir.
    """
    real_counts = {
        int(cls): int(cnt)
        for cls, cnt in y.value_counts().sort_index().items()
    }
    print(f"[CTGAN-TSTR] %100 sentetik set uretiliyor: {real_counts}...")
    syn_full = _sample_by_class_counts(model, real_counts)

    X_tstr = syn_full[X.columns].astype(X.dtypes).reset_index(drop=True)
    y_tstr = syn_full[TARGET_COL].astype(y.dtype).rename(TARGET_COL)
    y_tstr = y_tstr.reset_index(drop=True)

    # Sinif bloklarini deterministik olarak karistir (shuffle).
    perm = np.random.default_rng(RANDOM_STATE).permutation(len(X_tstr))
    X_tstr = X_tstr.iloc[perm].reset_index(drop=True)
    y_tstr = y_tstr.iloc[perm].reset_index(drop=True)

    # Sema, boyut, NaN ve sinif dagilimi dogrulamalari.
    assert X_tstr.shape == X.shape, (
        f"TSTR boyutu uyusmuyor: {X_tstr.shape} != {X.shape}"
    )
    assert list(X_tstr.columns) == list(X.columns), "Sutun sirasi bozuldu!"
    assert (X_tstr.dtypes == X.dtypes).all(), "Sutun veri tipleri uyusmuyor!"
    assert not X_tstr.isna().any().any(), "X_train_ctgan_tstr icinde NaN var!"
    assert not y_tstr.isna().any(), "y_train_ctgan_tstr icinde NaN var!"
    tstr_counts = y_tstr.value_counts().sort_index().to_dict()
    assert tstr_counts == real_counts, (
        f"TSTR sinif dagilimi hatali: {tstr_counts} != {real_counts}"
    )
    return X_tstr, y_tstr


# ---------------------------------------------------------------------------
# 4) Istatistiksel Sadakat (Fidelity) Olcumu ve Raporlama
# ---------------------------------------------------------------------------
def _compute_slice_metrics(X_r: pd.DataFrame, X_s: pd.DataFrame) -> dict:
    """Tek bir (gercek, sentetik) veri dilimi icin sadakat metriklerini olcer.

    Hesaplanan metrikler:
        1. KS Istatistigi (D) ve KS Benzerligi (1 - D): Iki birikimli
           dagilim (ECDF) arasindaki maksimum dikey fark.
        2. Wasserstein Mesafesi (Earth Mover's Distance): Bir marjinal
           dagilimi digerine donusturmek icin tasinmasi gereken minimum
           "olasillik kutlesi x mesafe" maliyeti. KS sadece en buyuk dikey
           farka bakarken, Wasserstein kuyruk kaymalarinin buyuklugunu de
           yakalar. Aykiri olcekli sutunlardan etkilenmemek icin hem
           ortalama hem medyan raporlanir.
        3. Ortalama Mutlak Korelasyon Farki: Ozellikler arasi Pearson
           korelasyon yapisinin ne olcude korundugunu gosterir.
    """
    ks_stats = pd.Series(0.0, index=X_r.columns)
    ks_rejects = pd.Series(0.0, index=X_r.columns)
    w_dists = pd.Series(0.0, index=X_r.columns)

    for col in X_r.columns:
        real_col = X_r[col].to_numpy()
        syn_col = X_s[col].to_numpy()
        ks_res = ks_2samp(real_col, syn_col)
        ks_stats[col] = ks_res.statistic
        ks_rejects[col] = float(ks_res.pvalue < KS_ALPHA)
        w_dists[col] = wasserstein_distance(real_col, syn_col)

    corr_real = X_r.corr().fillna(0.0)
    corr_syn = X_s.corr().fillna(0.0)
    diff = (corr_real - corr_syn).abs().to_numpy()
    upper = diff[np.triu_indices_from(diff, k=1)]

    return {
        "ks_stats": ks_stats,
        "ks_rejects": ks_rejects,
        "w_dists": w_dists,
        "corr_delta": float(upper.mean()),
    }


def _format_fidelity_row(
    method: str,
    scope: str,
    n_real: int,
    n_syn: int,
    ks_stats: pd.Series,
    ks_rejects: pd.Series,
    w_dists: pd.Series,
    corr_delta: float,
) -> dict:
    """Ozellik bazli serileri rapor tablosu satirina donusturur."""
    mean_ks = float(ks_stats.mean())
    return {
        "method": method,
        "scope": scope,
        "n_real": int(n_real),
        "n_synthetic": int(n_syn),
        "mean_ks_stat": round(mean_ks, 4),
        "mean_ks_similarity_1_minus_d": round(1.0 - mean_ks, 4),
        "pct_features_p_lt_0_05": round(float(ks_rejects.mean() * 100.0), 2),
        "mean_wasserstein_dist": round(float(w_dists.mean()), 4),
        "median_wasserstein_dist": round(float(w_dists.median()), 4),
        "mean_abs_corr_delta": round(float(corr_delta), 4),
    }


def _evaluate_method_by_class(
    method: str,
    overall_label: str,
    X_real: pd.DataFrame,
    y_real: pd.Series,
    X_syn: pd.DataFrame,
    y_syn: pd.Series,
) -> list:
    """Bir yontemi sinif bazinda ve agirlikli genel ortalama ile degerlendirir.

    Sentetik satir sayisina gore agirlikli ortalama kullanilir; boylece
    cogaltma setlerinde azinlik sinif oranlarinin gercek veriden farkli
    olmasinin yarattigi yapay karisim kaymasi engellenir.
    """
    rows = []
    syn_counts = y_syn.value_counts().sort_index()
    total_syn = int(syn_counts.sum())
    total_real = 0

    w_ks = pd.Series(0.0, index=X_real.columns)
    w_rej = pd.Series(0.0, index=X_real.columns)
    w_was = pd.Series(0.0, index=X_real.columns)
    w_corr = 0.0

    for cls, n_syn_cls in syn_counts.items():
        cls_int = int(cls)
        real_c = X_real[y_real.to_numpy() == cls_int]
        syn_c = X_syn[y_syn.to_numpy() == cls_int]
        total_real += len(real_c)

        metrics = _compute_slice_metrics(real_c, syn_c)
        cls_name = CLASS_NAMES.get(cls_int, str(cls_int))
        rows.append(
            _format_fidelity_row(
                method,
                f"Class {cls_int} ({cls_name})",
                len(real_c),
                len(syn_c),
                metrics["ks_stats"],
                metrics["ks_rejects"],
                metrics["w_dists"],
                metrics["corr_delta"],
            )
        )

        weight = int(n_syn_cls) / total_syn
        w_ks += weight * metrics["ks_stats"]
        w_rej += weight * metrics["ks_rejects"]
        w_was += weight * metrics["w_dists"]
        w_corr += weight * metrics["corr_delta"]

    rows.append(
        _format_fidelity_row(
            method,
            overall_label,
            total_real,
            total_syn,
            w_ks,
            w_rej,
            w_was,
            w_corr,
        )
    )
    return rows


def build_fidelity_report(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_syn_smote: pd.DataFrame,
    y_syn_smote: pd.Series,
    X_syn_ctgan: pd.DataFrame,
    y_syn_ctgan: pd.Series,
    X_tstr: pd.DataFrame,
    y_tstr: pd.Series,
) -> pd.DataFrame:
    """SMOTE, CTGAN Cogaltma ve CTGAN Saf TSTR sadakat raporunu olusturur.

    TUM karsilastirmalar yalnizca gercek X_train uzerinden yapilir; X_test
    kesinlikle kullanilmaz.
    """
    report_rows = []

    # a) SMOTE: Sentetik azinlik satirlari vs. gercek azinlik X_train.
    report_rows.extend(
        _evaluate_method_by_class(
            "SMOTE",
            "Minority Overall (Weighted Avg)",
            X_train,
            y_train,
            X_syn_smote,
            y_syn_smote,
        )
    )

    # b) CTGAN Augmented: Sentetik azinlik satirlari vs. gercek azinlik.
    report_rows.extend(
        _evaluate_method_by_class(
            "CTGAN_Augmented",
            "Minority Overall (Weighted Avg)",
            X_train,
            y_train,
            X_syn_ctgan,
            y_syn_ctgan,
        )
    )

    # c) CTGAN Pure TSTR: Sinif bazinda (0, 1, 2), sinif agirlikli ortalama
    #    ve tam 18,180 satirlik dogrudan bilesik karsilastirma.
    report_rows.extend(
        _evaluate_method_by_class(
            "CTGAN_Pure_TSTR",
            "All Classes (Class-Weighted Avg)",
            X_train,
            y_train,
            X_tstr,
            y_tstr,
        )
    )
    full_metrics = _compute_slice_metrics(X_train, X_tstr)
    report_rows.append(
        _format_fidelity_row(
            "CTGAN_Pure_TSTR",
            "All Classes (Full 18,180 Dataset)",
            len(X_train),
            len(X_tstr),
            full_metrics["ks_stats"],
            full_metrics["ks_rejects"],
            full_metrics["w_dists"],
            full_metrics["corr_delta"],
        )
    )

    report_df = pd.DataFrame(report_rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(FIDELITY_REPORT_PATH, index=False)
    return report_df


# ---------------------------------------------------------------------------
# 5) Kayit ve Ana Akis
# ---------------------------------------------------------------------------
def save_dataset(X_df: pd.DataFrame, y_ser: pd.Series, suffix: str):
    """Bir egitim setini ``outputs/`` altina parquet olarak kaydeder."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X_df.to_parquet(OUTPUT_DIR / f"X_train_{suffix}.parquet", index=False)
    y_ser.to_frame().to_parquet(
        OUTPUT_DIR / f"y_train_{suffix}.parquet", index=False
    )


def _print_distribution(title: str, y: pd.Series):
    """Sinif dagilimini sayi ve yuzde olarak yazdirir."""
    counts = y.value_counts().sort_index()
    print(f"\n{title} (toplam: {len(y)})")
    for cls, cnt in counts.items():
        name = CLASS_NAMES.get(int(cls), str(cls))
        print(f"  {int(cls)} ({name:<7}): {cnt:>6}  ({cnt / len(y):.1%})")


def run_synthetic_generation():
    """Sentetik veri uretim, TSTR uretim ve sadakat raporlama ana akisi."""
    X_train, y_train = load_train_data()
    _print_distribution("Orijinal X_train sinif dagilimi", y_train)

    # 1) Klasik Yontem: SMOTE cogaltma
    X_smote, y_smote, X_syn_smote, y_syn_smote = generate_smote(
        X_train, y_train
    )
    save_dataset(X_smote, y_smote, "smote")
    _print_distribution("SMOTE sonrasi sinif dagilimi", y_smote)

    # 2) Derin Yontem: CTGAN cogaltma + ayni modelden Saf TSTR seti
    X_ctgan, y_ctgan, X_syn_ctgan, y_syn_ctgan, ctgan_model = generate_ctgan(
        X_train, y_train
    )
    save_dataset(X_ctgan, y_ctgan, "ctgan")
    _print_distribution("CTGAN (Augmented) sonrasi sinif dagilimi", y_ctgan)

    X_tstr, y_tstr = generate_ctgan_tstr(ctgan_model, X_train, y_train)
    save_dataset(X_tstr, y_tstr, "ctgan_tstr")
    _print_distribution("CTGAN (Pure TSTR) sinif dagilimi", y_tstr)

    # 3) Nicel sadakat raporu (KS, Wasserstein, Korelasyon Farki)
    fidelity_df = build_fidelity_report(
        X_train,
        y_train,
        X_syn_smote,
        y_syn_smote,
        X_syn_ctgan,
        y_syn_ctgan,
        X_tstr,
        y_tstr,
    )

    print("\n" + "=" * 78)
    print("SENTETIK VERI ISTATISTIKSEL SADAKAT RAPORU (SADECE X_train)")
    print("=" * 78)
    print(fidelity_df.to_string(index=False))
    print(f"\nSadakat raporu kaydedildi : {FIDELITY_REPORT_PATH}")
    print(f"Parquet dosyalari konumu  : {OUTPUT_DIR}")


if __name__ == "__main__":
    run_synthetic_generation()
