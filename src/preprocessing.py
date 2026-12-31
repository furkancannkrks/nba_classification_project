"""NBA oyuncu verisi icin on isleme (preprocessing), veri kalitesi ve MVI.

Bu modul su adimlari uygular:
    1. Veri yukleme ve birlestirme (Player Totals + Advanced + Draft).
    2. ``vorp`` sutunundan 3 sinifli ``success_level`` hedef degiskeni.
    3. ``player_id`` bazli GroupShuffleSplit ile %80 / %20 Train-Test ayrimi.
    4. Veri kalitesi ve dogrulama raporu (outputs/data_quality_report.csv):
       Tekillestirme kayitlari, alan (domain) anomalileri ve IQR aykiri deger
       analizi.
    5. Iki farkli eksik deger doldurma (MVI) pipeline'i:
       - Baseline: SimpleImputer(strategy='median')
       - Gelismis : KNNImputer(n_neighbors=5, weights='distance')
    6. Kategorik sutunlar icin TargetEncoder, sayisal sutunlar icin
       RobustScaler.
    7. Nicel MVI karsilastirmasi (outputs/mvi_benchmark.csv):
       - Maskelenmis yeniden yapilandirma hatasi (orijinal birimlerde RMSE/MAE)
       - Alt akis siniflandirma faydasi (XGBoost Macro F1, Weighted F1, AUC)
    8. Gelismis (KNN) pipeline ciktilarinin ``outputs/`` klasorune ``.parquet``
       olarak kaydedilmesi.

ONEMLI: Tum ``.fit()`` islemleri SADECE ``X_train`` uzerinde yapilir;
``X_test`` sadece ``.transform()`` gorur (veri sizintisi / data leakage yok).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from category_encoders import TargetEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

# ---------------------------------------------------------------------------
# Sabitler (Constants)
# ---------------------------------------------------------------------------
# Proje kok dizini: bu dosya src/ altinda oldugu icin bir ust klasore
# cikiyoruz. Boylece script hangi klasorden calistirilirsa calistirilsin
# yollar dogru olur.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

TOTALS_PATH = DATA_DIR / "Player Totals.csv"
ADVANCED_PATH = DATA_DIR / "Advanced.csv"
DRAFT_PATH = DATA_DIR / "Draft Pick History.csv"

QUALITY_REPORT_PATH = OUTPUT_DIR / "data_quality_report.csv"
MVI_BENCHMARK_PATH = OUTPUT_DIR / "mvi_benchmark.csv"

# Tekrarlanabilirlik (reproducibility) icin sabit rastgelelik tohumu.
RANDOM_STATE = 42
TEST_SIZE = 0.20
MVI_MASK_FRACTION = 0.05

TARGET_COL = "success_level"
GROUP_COL = "player_id"
MERGE_KEYS = ["player_id", "season"]

# VORP esik degerleri: < 0 Bench, [0, 2.5) Starter, >= 2.5 Star.
VORP_STARTER_THRESHOLD = 0.0
VORP_STAR_THRESHOLD = 2.5

# Modele girmeyecek sutunlar uc gruptur:
#  1) Kimlik sutunlari (player / player_id): ogrenilebilir bir "istatistik"
#     degil. player_id sadece GroupShuffleSplit icin grup anahtaridir.
#  2) Sizinti (leakage) sutunlari: asagida ayrintili aciklandi.
#  3) success_level: hedefin kendisi.
ID_COLS = ["player", "player_id"]

# Hedef sizintisi (target leakage) yaratan metrikler:
#  - vorp : hedef dogrudan bu sutundan turetildi.
#  - bpm  : VORP = (BPM - (-2.0)) x (oynanan dakika orani) x (takim mac
#           sayisi / 82) formuluyle hesaplanir. BPM + dakika ile model
#           VORP'u neredeyse birebir yeniden hesaplayabilir.
#  - obpm / dbpm : BPM'in hucum ve savunma bilesenleri (obpm + dbpm = bpm),
#           yani ayni bilgiyi parcali olarak tasirlar.
#  - ws / ows / dws / ws_48 : Win Shares ve alt bilesenleri, VORP ile ayni
#           "oyuncunun takima kattigi deger" kavramini olcen ozet metriklerdir.
LEAKAGE_COLS = ["vorp", "bpm", "obpm", "dbpm", "ws", "ows", "dws", "ws_48"]

NON_FEATURE_COLS = ID_COLS + LEAKAGE_COLS + [TARGET_COL]

# Alan (domain) dogrulamasi icin oran ve yuzde sutun gruplari:
#  - Standart isabet oranlari matematiksel olarak [0, 1] araligindadir.
#  - eFG% ve TS%, 3 sayilik atis agirligi nedeniyle [0, 1.5] araligina
#    cikabilir (ornegin 1/1 ucluk isabetinde eFG% = 1.50 olur).
#  - Ileri seviye pay metrikleri (orb_percent vb.) [0, 100] olcegindedir.
RATIO_01_COLS = ["fg_percent", "x3p_percent", "x2p_percent", "ft_percent"]
WEIGHTED_EFF_COLS = ["e_fg_percent", "ts_percent"]
RATE_0_100_COLS = [
    "orb_percent",
    "drb_percent",
    "trb_percent",
    "ast_percent",
    "stl_percent",
    "blk_percent",
    "tov_percent",
    "usg_percent",
]

# IQR aykiri deger analizinden haric tutulan ikili (0/1) ve takvim sutunlari.
IQR_EXCLUDE_COLS = {"was_drafted", "season", "draft_season", "draft_round"}


# ---------------------------------------------------------------------------
# 1) Veri Yukleme ve Birlestirme
# ---------------------------------------------------------------------------
def _keep_one_row_per_player_season(df: pd.DataFrame) -> pd.DataFrame:
    """Her (player_id, season) cifti icin tek satir birakir.

    Sezon icinde takas edilen oyuncular icin veri setinde birden fazla satir
    vardir: once toplam satiri (team = '2TM', '3TM' ...) ve ardindan her takim
    icin ayri satirlar gelir. Bu satirlari silmezsek, merge sirasinda
    kartezyen carpim olusur (3 satir x 3 satir = 9 satir) ve ayni sezon
    yapay olarak cogalir. Dosyada toplam satiri her zaman ILK sirada
    geldigi icin keep='first' ile sezonun tamamini temsil eden satiri
    tutuyoruz.
    """
    return df.drop_duplicates(subset=MERGE_KEYS, keep="first")


def load_and_merge_data() -> pd.DataFrame:
    """Uc CSV dosyasini okur ve tek bir DataFrame'de birlestirir.

    Adimlar:
        * Player Totals ve Advanced -> ``player_id`` + ``season`` uzerinden
          inner merge (iki tablo da ayni oyuncu-sezon satirlarini icerir).
        * Sonuc -> Draft Pick History ile SADECE ``player_id`` uzerinden
          left merge (draft edilmemis oyuncular da veri setinde kalir).
    """
    totals = pd.read_csv(TOTALS_PATH)
    advanced = pd.read_csv(ADVANCED_PATH)
    draft = pd.read_csv(DRAFT_PATH)

    totals = _keep_one_row_per_player_season(totals)
    advanced = _keep_one_row_per_player_season(advanced)

    # Advanced tablosunda Totals ile ortak olan tanimlayici sutunlar var
    # (player, age, team, pos, g, gs, mp, lg). Bunlari tekrar almamak icin
    # Advanced'tan sadece birlestirme anahtarlarini ve yeni metrikleri
    # seciyoruz.
    shared_cols = [
        c for c in advanced.columns
        if c in totals.columns and c not in MERGE_KEYS
    ]
    advanced = advanced.drop(columns=shared_cols)

    merged = totals.merge(advanced, on=MERGE_KEYS, how="inner")

    # Draft tablosu hazirligi:
    # Bazi oyuncular birden fazla kez draft edilmis (ornegin tekrar draft
    # listesine girenler). player_id tekil olmazsa left merge satirlari
    # cogaltir. Bu yuzden her oyuncunun EN GUNCEL draft kaydini tutuyoruz.
    draft = (
        draft.sort_values("season", ascending=False)
        .drop_duplicates(subset=GROUP_COL, keep="first")
        .drop(columns=["player"])  # isim zaten Totals'ta var.
        .rename(
            columns={
                # Draft tablosundaki 'season' ve 'lg', oyuncunun oynadigi
                # sezonla karismasin diye yeniden adlandiriliyor.
                "season": "draft_season",
                "lg": "draft_lg",
                "tm": "draft_team",
                "round": "draft_round",
            }
        )
    )

    # Sadece player_id ile left merge: oyuncunun draft bilgisi, kariyerindeki
    # her sezon satirina ayni sekilde eklenir.
    merged = merged.merge(draft, on=GROUP_COL, how="left")

    # Draft edilmemis oyuncularda draft sutunlari NaN olur. Bu "eksiklik"
    # aslinda bilgi tasir (oyuncu draft edilmemis). Imputer bu NaN'lari
    # doldurdugunda bu bilgi kaybolmasin diye ikili bir bayrak ekliyoruz.
    merged["was_drafted"] = merged["overall_pick"].notna().astype(int)

    return merged


# ---------------------------------------------------------------------------
# 2) Hedef Degisken
# ---------------------------------------------------------------------------
def create_target(df: pd.DataFrame) -> pd.DataFrame:
    """``vorp`` sutunundan 3 sinifli ``success_level`` hedefini olusturur.

    Siniflar:
        0 -> Bench   : vorp < 0
        1 -> Starter : 0 <= vorp < 2.5
        2 -> Star    : vorp >= 2.5

    ``vorp`` NaN olan satirlarda hedef de NaN kalir ve bu satirlar silinir.
    """
    df = df.copy()

    # np.select kosullari sirayla kontrol eder; vorp NaN ise hicbir kosul
    # True olmaz ve 'default' (NaN) atanir. Boylece eksik vorp yanlislikla
    # bir sinifa atanmaz.
    conditions = [
        df["vorp"] < VORP_STARTER_THRESHOLD,
        (df["vorp"] >= VORP_STARTER_THRESHOLD)
        & (df["vorp"] < VORP_STAR_THRESHOLD),
        df["vorp"] >= VORP_STAR_THRESHOLD,
    ]
    df[TARGET_COL] = np.select(conditions, [0, 1, 2], default=np.nan)

    # Hedefi bilinmeyen satirlar denetimli ogrenmede kullanilamaz.
    df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)
    df[TARGET_COL] = df[TARGET_COL].astype(int)
    return df


# ---------------------------------------------------------------------------
# 3) Grup Bazli Train / Test Ayrimi
# ---------------------------------------------------------------------------
def group_train_test_split(df: pd.DataFrame):
    """``player_id`` bazinda %80 Train / %20 Test ayrimi yapar.

    Neden GroupShuffleSplit?
        Bir oyuncunun birden fazla sezonu (satiri) vardir. Normal
        train_test_split kullanilsaydi ayni oyuncunun 2020 sezonu Train'e,
        2021 sezonu Test'e dusebilirdi. Model oyuncuyu "ezberleyip" Test'te
        yapay olarak yuksek skor alirdi (data leakage). GroupShuffleSplit
        bir oyuncunun TUM sezonlarini ya Train'e ya da Test'e koyar.
    """
    feature_cols = [c for c in df.columns if c not in NON_FEATURE_COLS]
    X = df[feature_cols]
    y = df[TARGET_COL]
    groups = df[GROUP_COL]

    splitter = GroupShuffleSplit(
        n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    # Guvenlik kontrolu: Train ve Test'te ortak oyuncu OLMAMALI.
    overlap = set(groups.iloc[train_idx]) & set(groups.iloc[test_idx])
    assert not overlap, f"Grup sizintisi tespit edildi: {len(overlap)} oyuncu"

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# 4) Veri Kalitesi ve Dogrulama Raporu
# ---------------------------------------------------------------------------
def _make_quality_row(
    category: str,
    check_name: str,
    count: int,
    total: int,
    notes: str,
) -> dict:
    """Tek bir veri kalitesi kontrol satirini standart sozluk olarak uretir."""
    pct = (count / total * 100.0) if total > 0 else 0.0
    return {
        "category": category,
        "check_name": check_name,
        "affected_count": int(count),
        "total_evaluated": int(total),
        "percentage": round(float(pct), 4),
        "notes": notes,
    }


def _check_bounds(df: pd.DataFrame, cols: list, low: float, high: float):
    """Verilen sutunlarda [low, high] araligi disindaki gozlemleri sayar."""
    present = [c for c in cols if c in df.columns]
    values = df[present]
    observed = int(values.notna().sum().sum())
    violations = int(((values < low) | (values > high)).sum().sum())
    return violations, observed


def generate_data_quality_report(
    merged_raw: pd.DataFrame,
    df_clean: pd.DataFrame,
    X_train_raw: pd.DataFrame,
    numeric_cols: list,
) -> pd.DataFrame:
    """Tekillestirme, alan anomalileri ve IQR aykiri deger raporunu uretir.

    ONEMLI (Veri Sizintisi Onlemi):
        * Tekillestirme ve yapisal alan kurallari (orn. negatif dakika, yas
          sinirlari) verinin dogasina ait deterministik kurallardir.
        * Dagilim istatistigi gerektiren IQR (Q1, Q3) hesabi ise SADECE
          ``X_train_raw`` uzerinde yapilir; test setinin dagilimina bakilmaz.
        * Tespit edilen basketbol aykiri degerleri (orn. elit blokcular veya
          yuksek ucluk isabeti) gercek oyuncu performansini temsil ettigi icin
          SILINMEZ; pipeline'daki RobustScaler bu aykiri degerlere karsi
          medyan ve IQR ile dayaniklilik saglar.
    """
    rows = []

    # --- A) Tekillestirme (Deduplication) ve hedef filtreleme kayitlari ---
    totals_keys = pd.read_csv(TOTALS_PATH, usecols=MERGE_KEYS)
    adv_keys = pd.read_csv(ADVANCED_PATH, usecols=MERGE_KEYS)
    draft_keys = pd.read_csv(DRAFT_PATH, usecols=[GROUP_COL])

    dup_totals = int(totals_keys.duplicated(subset=MERGE_KEYS).sum())
    dup_adv = int(adv_keys.duplicated(subset=MERGE_KEYS).sum())
    dup_draft = int(draft_keys.duplicated(subset=[GROUP_COL]).sum())
    dropped_vorp = len(merged_raw) - len(df_clean)

    rows.append(
        _make_quality_row(
            "deduplication",
            "Player Totals duplicate (player_id, season) removed",
            dup_totals,
            len(totals_keys),
            "Sezon ici takas (2TM/3TM) alt takim satirlari temizlendi",
        )
    )
    rows.append(
        _make_quality_row(
            "deduplication",
            "Advanced duplicate (player_id, season) removed",
            dup_adv,
            len(adv_keys),
            "Sezon ici takas (2TM/3TM) alt takim satirlari temizlendi",
        )
    )
    rows.append(
        _make_quality_row(
            "deduplication",
            "Draft Pick History duplicate player_id removed",
            dup_draft,
            len(draft_keys),
            "Tekrar draft edilen oyuncularda en guncel kayit tutuldu",
        )
    )
    rows.append(
        _make_quality_row(
            "target_filtering",
            "Missing target (vorp is NaN) rows dropped",
            dropped_vorp,
            len(merged_raw),
            "1973-74 oncesi VORP hesaplanmayan sezon satirlari cikarildi",
        )
    )

    # --- B) Yapisal ve alan (domain) anomalisi kontrolleri ---
    n_rows = len(df_clean)
    g_anom = int((df_clean["g"].dropna() <= 0).sum())
    mp_anom = int((df_clean["mp"].dropna() < 0).sum())
    age_s = df_clean["age"].dropna()
    age_anom = int(((age_s < 18) | (age_s > 45)).sum())

    r01_bad, r01_obs = _check_bounds(df_clean, RATIO_01_COLS, 0.0, 1.0)
    eff01_bad, eff_obs = _check_bounds(df_clean, WEIGHTED_EFF_COLS, 0.0, 1.0)
    eff15_bad, _ = _check_bounds(df_clean, WEIGHTED_EFF_COLS, 0.0, 1.5)
    rate_bad, rate_obs = _check_bounds(df_clean, RATE_0_100_COLS, 0.0, 100.0)

    rows.extend(
        [
            _make_quality_row(
                "domain_anomaly",
                "Games played g <= 0",
                g_anom,
                int(df_clean["g"].notna().sum()),
                f"Toplam {n_rows} satirda mac sayisi pozitiflik kontrolu",
            ),
            _make_quality_row(
                "domain_anomaly",
                "Minutes played mp < 0",
                mp_anom,
                int(df_clean["mp"].notna().sum()),
                "Negatif sure kontrolu",
            ),
            _make_quality_row(
                "domain_anomaly",
                "Player age outside [18, 45]",
                age_anom,
                len(age_s),
                "NBA yas araligi [18, 45] disi gozlem kontrolu",
            ),
            _make_quality_row(
                "domain_anomaly",
                "Shooting ratios (fg/x3p/x2p/ft_percent) outside [0, 1]",
                r01_bad,
                r01_obs,
                "Standart sut isabet oranlari [0, 1] sinir kontrolu",
            ),
            _make_quality_row(
                "domain_anomaly",
                "Weighted efficiency (e_fg/ts_percent) > 1.0 (valid <= 1.5)",
                eff01_bad,
                eff_obs,
                "3 sayi agirligiyla [1.0, 1.5] arasi gecerli uc vakalar",
            ),
            _make_quality_row(
                "domain_anomaly",
                "Weighted efficiency (e_fg/ts_percent) outside [0, 1.5]",
                eff15_bad,
                eff_obs,
                "Teorik maksimum 1.5 disinda gecersiz deger kontrolu",
            ),
            _make_quality_row(
                "domain_anomaly",
                "Advanced rate percentages (*_percent) outside [0, 100]",
                rate_bad,
                rate_obs,
                "0-100 olcekli ileri yuzde sutunlari sinir kontrolu",
            ),
        ]
    )

    # --- C) IQR tabanli aykiri deger analizi (SADECE X_train uzerinde) ---
    iqr_cols = [c for c in numeric_cols if c not in IQR_EXCLUDE_COLS]
    q1 = X_train_raw[iqr_cols].quantile(0.25)
    q3 = X_train_raw[iqr_cols].quantile(0.75)
    iqr = q3 - q1

    col_outliers = []
    total_outliers = 0
    total_observed = 0

    for col in iqr_cols:
        series = X_train_raw[col].dropna()
        lower = q1[col] - 1.5 * iqr[col]
        upper = q3[col] + 1.5 * iqr[col]
        out_cnt = int(((series < lower) | (series > upper)).sum())
        obs_cnt = len(series)
        total_outliers += out_cnt
        total_observed += obs_cnt
        rate = (out_cnt / obs_cnt * 100.0) if obs_cnt > 0 else 0.0
        col_outliers.append((col, out_cnt, obs_cnt, rate, lower, upper))

    rows.append(
        _make_quality_row(
            "iqr_outlier_summary",
            f"Total IQR outlier cells across {len(iqr_cols)} X_train columns",
            total_outliers,
            total_observed,
            "Gercek performans uclari korundu; RobustScaler ile yonetildi",
        )
    )

    col_outliers.sort(key=lambda item: item[3], reverse=True)
    for rank, (col, out_cnt, obs_cnt, _, lo, hi) in enumerate(
        col_outliers[:5], start=1
    ):
        rows.append(
            _make_quality_row(
                "iqr_outlier_top5",
                f"Top {rank} IQR outlier column: {col}",
                out_cnt,
                obs_cnt,
                f"X_train IQR esikleri: [{lo:.3f}, {hi:.3f}]",
            )
        )

    report_df = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_df.to_csv(QUALITY_REPORT_PATH, index=False)
    return report_df


# ---------------------------------------------------------------------------
# 5-6) MVI + Encoding + Scaling Pipeline'lari
# ---------------------------------------------------------------------------
def get_column_types(X: pd.DataFrame):
    """Sutunlari sayisal ve kategorik olarak ikiye ayirir."""
    numeric_cols = X.select_dtypes(include="number").columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    return numeric_cols, categorical_cols


def build_preprocessor(numeric_cols, categorical_cols, imputer):
    """Verilen imputer ile tam bir on isleme ColumnTransformer'i kurar.

    Sayisal dal  : RobustScaler -> Imputer
    Kategorik dal: TargetEncoder

    Neden once olcekleme, sonra doldurma?
        KNNImputer komsulari Oklid mesafesiyle bulur. Olceklenmemis veride
        'mp' (dakika, binlerce) gibi buyuk degerli sutunlar mesafeye hakim
        olur, 'fg_percent' (0-1 arasi) gibi sutunlar neredeyse etkisiz kalir.
        RobustScaler (medyan ve IQR kullanir, aykiri degerlere dayaniklidir)
        NaN degerleri fit sirasinda yok sayar, bu yuzden doldurmadan once
        guvenle uygulanabilir. Median imputer icin sira sonucu degistirmez
        (olceklenmis medyan = medyanin olceklenmis hali), bu yuzden iki
        pipeline'da da ayni sirayi kullanarak adil bir karsilastirma
        sagliyoruz.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("scaler", RobustScaler()),
            ("imputer", imputer),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "target_encoder",
                TargetEncoder(
                    handle_missing="value",
                    handle_unknown="value",
                    smoothing=10.0,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    # Ciktilarin numpy dizisi yerine sutun isimli DataFrame olmasini sagliyoruz
    # (parquet kaydi ve sonraki analizler icin gerekli).
    preprocessor.set_output(transform="pandas")
    return preprocessor


def build_baseline_preprocessor(numeric_cols, categorical_cols):
    """Baseline MVI: her sutunun Train medyani ile doldurma."""
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    return build_preprocessor(numeric_cols, categorical_cols, imputer)


def build_advanced_preprocessor(numeric_cols, categorical_cols):
    """Gelismis MVI: KNNImputer.

    Eksik bir degeri, o oyuncu-sezona en cok benzeyen 5 Train satirinin
    ilgili degerlerinin (mesafeye gore agirlikli) ortalamasiyla doldurur.
    """
    imputer = KNNImputer(
        n_neighbors=5, weights="distance", keep_empty_features=True
    )
    return build_preprocessor(numeric_cols, categorical_cols, imputer)


def fit_transform_split(preprocessor, X_train, X_test, y_train):
    """Pipeline'i SADECE Train'e fit eder, Train ve Test'i transform eder.

    TargetEncoder hedefe ihtiyac duydugu icin fit sirasinda y_train verilir.
    y_test hicbir sekilde fit adimina girmez.
    """
    X_train_proc = preprocessor.fit_transform(X_train, y_train)
    X_test_proc = preprocessor.transform(X_test)
    return X_train_proc, X_test_proc


# ---------------------------------------------------------------------------
# 7) Nicel MVI Karsilastirmasi (SimpleImputer vs KNNImputer)
# ---------------------------------------------------------------------------
def _masked_reconstruction_errors(
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    numeric_cols: list,
) -> dict:
    """Test kopyasindaki gozlenen hucrelerin %5'ini gizleyip hatayi olcer.

    Metodoloji:
        1. Gercek X_train ve X_test asla degistirilmez; bellek ici kopyalar
           alinir.
        2. Test kopyasindaki dolu (NaN olmayan) sayisal hucrelerin %5'i
           sabit tohumla (random_state=42) yapay olarak NaN yapilir.
        3. SimpleImputer(median) SADECE ham train kopyasina fit edilir ve
           maskelenmis test kopyasini doldurur.
        4. RobustScaler + KNNImputer(k=5) SADECE train kopyasina fit edilir,
           maskelenmis test kopyasini olcekli uzayda doldurur ve ardindan
           ``scaler.inverse_transform`` ile orijinal birimlere geri cevrilir.
        5. RMSE ve MAE yalnizca yapay olarak gizlenen bu hucreler uzerinde,
           orijinal (olceklenmemis) sayisal birimlerde hesaplanir.
    """
    train_num = X_train_raw[numeric_cols].copy()
    test_num = X_test_raw[numeric_cols].copy()

    observed_coords = np.argwhere(test_num.notna().to_numpy())
    rng = np.random.default_rng(RANDOM_STATE)
    n_masked = int(len(observed_coords) * MVI_MASK_FRACTION)
    chosen = observed_coords[
        rng.choice(len(observed_coords), size=n_masked, replace=False)
    ]
    row_idx, col_idx = chosen[:, 0], chosen[:, 1]

    ground_truth = test_num.to_numpy()[row_idx, col_idx]

    masked_array = test_num.to_numpy(copy=True)
    masked_array[row_idx, col_idx] = np.nan
    test_masked = pd.DataFrame(
        masked_array, columns=numeric_cols, index=test_num.index
    )

    # 1) Baseline: SimpleImputer(strategy='median') - dogrudan orijinal birim.
    median_imputer = SimpleImputer(
        strategy="median", keep_empty_features=True
    )
    median_imputer.fit(train_num)
    pred_median = median_imputer.transform(test_masked)[row_idx, col_idx]

    # 2) Gelismis: RobustScaler -> KNNImputer(k=5) -> inverse_transform.
    scaler = RobustScaler()
    train_scaled = scaler.fit_transform(train_num)
    knn_imputer = KNNImputer(
        n_neighbors=5, weights="distance", keep_empty_features=True
    )
    knn_imputer.fit(train_scaled)
    pred_knn_scaled = knn_imputer.transform(scaler.transform(test_masked))
    pred_knn = scaler.inverse_transform(pred_knn_scaled)[row_idx, col_idx]

    med_err = ground_truth - pred_median
    knn_err = ground_truth - pred_knn
    return {
        "n_masked": n_masked,
        "median_rmse": float(np.sqrt(np.mean(med_err ** 2))),
        "median_mae": float(np.mean(np.abs(med_err))),
        "knn_rmse": float(np.sqrt(np.mean(knn_err ** 2))),
        "knn_mae": float(np.mean(np.abs(knn_err))),
    }


def _downstream_xgb_utility(X_tr, X_te, y_tr, y_te) -> dict:
    """Sabit tohumlu hizli XGBClassifier ile MVI alt akis faydasini olcer."""
    clf = XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=RANDOM_STATE,
        eval_metric="mlogloss",
    )
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    y_proba = clf.predict_proba(X_te)
    return {
        "macro_f1": float(f1_score(y_te, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_te, y_pred, average="weighted")),
        "roc_auc_ovr": float(
            roc_auc_score(y_te, y_proba, multi_class="ovr", average="macro")
        ),
    }


def evaluate_mvi_methods(
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    X_train_base: pd.DataFrame,
    X_test_base: pd.DataFrame,
    X_train_knn: pd.DataFrame,
    X_test_knn: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    numeric_cols: list,
) -> pd.DataFrame:
    """SimpleImputer(median) ve KNNImputer(k=5) yontemlerini karsilastirir.

    Iki tamamlayici kriter kullanilir:
        a) Maskelenmis yeniden yapilandirma hatasi (orijinal birimlerde RMSE
           ve MAE): Imputer'in gizlenen gercek degerleri ne kadar dogru
           tahmin ettigini dogrudan olcer.
        b) Alt akis (downstream) siniflandirma faydasi: Doldurulmus veriyle
           egitilen sabit bir XGBoost modelinin test Macro F1, Weighted F1 ve
           ROC-AUC performansi.
    """
    recon = _masked_reconstruction_errors(
        X_train_raw, X_test_raw, numeric_cols
    )
    base_cls = _downstream_xgb_utility(
        X_train_base, X_test_base, y_train, y_test
    )
    knn_cls = _downstream_xgb_utility(
        X_train_knn, X_test_knn, y_train, y_test
    )

    benchmark_df = pd.DataFrame(
        [
            {
                "mvi_method": "SimpleImputer(strategy='median')",
                "masked_test_cells": recon["n_masked"],
                "masked_rmse_unscaled": round(recon["median_rmse"], 4),
                "masked_mae_unscaled": round(recon["median_mae"], 4),
                "downstream_macro_f1": round(base_cls["macro_f1"], 6),
                "downstream_weighted_f1": round(base_cls["weighted_f1"], 6),
                "downstream_roc_auc_ovr": round(base_cls["roc_auc_ovr"], 6),
            },
            {
                "mvi_method": "KNNImputer(n_neighbors=5, weights='distance')",
                "masked_test_cells": recon["n_masked"],
                "masked_rmse_unscaled": round(recon["knn_rmse"], 4),
                "masked_mae_unscaled": round(recon["knn_mae"], 4),
                "downstream_macro_f1": round(knn_cls["macro_f1"], 6),
                "downstream_weighted_f1": round(knn_cls["weighted_f1"], 6),
                "downstream_roc_auc_ovr": round(knn_cls["roc_auc_ovr"], 6),
            },
        ]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    benchmark_df.to_csv(MVI_BENCHMARK_PATH, index=False)
    return benchmark_df


# ---------------------------------------------------------------------------
# 8) Kayit ve Ana Akis
# ---------------------------------------------------------------------------
def save_outputs(X_train, X_test, y_train, y_test):
    """Islenmis verileri ``outputs/`` altina parquet olarak kaydeder.

    Parquet, sutun bazli ve sikistirilmis bir format oldugu icin CSV'ye gore
    hem daha az yer kaplar hem de veri tiplerini korur.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    X_train.to_parquet(OUTPUT_DIR / "X_train.parquet", index=False)
    X_test.to_parquet(OUTPUT_DIR / "X_test.parquet", index=False)
    # Parquet DataFrame bekledigi icin Series'leri tek sutunlu DataFrame'e
    # ceviriyoruz.
    y_train.to_frame().to_parquet(OUTPUT_DIR / "y_train.parquet", index=False)
    y_test.to_frame().to_parquet(OUTPUT_DIR / "y_test.parquet", index=False)


def run_preprocessing():
    """On isleme, veri kalitesi ve MVI kiyaslama akisini calistirir."""
    # 1) Yukle ve birlestir.
    merged_raw = load_and_merge_data()

    # 2) Hedef degiskeni olustur, hedefi NaN olan satirlari at.
    df = create_target(merged_raw)

    # 3) Oyuncu bazli ayrim (split her seyden ONCE; fit islemleri sonra).
    X_train, X_test, y_train, y_test = group_train_test_split(df)
    numeric_cols, categorical_cols = get_column_types(X_train)

    # 4) Veri kalitesi ve dogrulama raporu (veriyi degistirmez, raporlar).
    quality_df = generate_data_quality_report(
        merged_raw, df, X_train, numeric_cols
    )

    # 5a) Baseline pipeline (SimpleImputer - median).
    baseline = build_baseline_preprocessor(numeric_cols, categorical_cols)
    X_train_base, X_test_base = fit_transform_split(
        baseline, X_train, X_test, y_train
    )

    # 5b) Gelismis pipeline (KNNImputer - k=5). Kaydedilecek olan budur.
    advanced = build_advanced_preprocessor(numeric_cols, categorical_cols)
    X_train_adv, X_test_adv = fit_transform_split(
        advanced, X_train, X_test, y_train
    )

    # Doldurma sonrasi hicbir NaN kalmamali.
    assert not X_train_adv.isna().any().any(), "X_train'de NaN kaldi!"
    assert not X_test_adv.isna().any().any(), "X_test'te NaN kaldi!"

    # 6) Nicel MVI karsilastirmasi (SimpleImputer vs KNNImputer).
    mvi_df = evaluate_mvi_methods(
        X_train,
        X_test,
        X_train_base,
        X_test_base,
        X_train_adv,
        X_test_adv,
        y_train,
        y_test,
        numeric_cols,
    )

    # 7) Kaydet (index'ler sifirlanarak X ve y satirlari hizali tutulur).
    y_train_clean = y_train.reset_index(drop=True)
    y_test_clean = y_test.reset_index(drop=True)
    save_outputs(
        X_train_adv.reset_index(drop=True),
        X_test_adv.reset_index(drop=True),
        y_train_clean,
        y_test_clean,
    )

    # 8) Terminale ozet bilgi.
    print("=" * 70)
    print("VERI KALITESI VE DOGRULAMA RAPORU OZETI")
    print("=" * 70)
    print(
        quality_df[
            ["category", "check_name", "affected_count", "percentage"]
        ].to_string(index=False)
    )
    print(f"Rapor kaydedildi: {QUALITY_REPORT_PATH}\n")

    print("=" * 70)
    print("NICEL MVI KARSILASTIRMASI (SimpleImputer vs KNNImputer)")
    print("=" * 70)
    print(mvi_df.to_string(index=False))
    print(f"Rapor kaydedildi: {MVI_BENCHMARK_PATH}\n")

    print("=" * 70)
    print("ON ISLEME TAMAMLANDI (Gelismis MVI: KNNImputer)")
    print("=" * 70)
    print(f"Sayisal sutun sayisi   : {len(numeric_cols)}")
    print(f"Cikarilan sizinti sut. : {LEAKAGE_COLS}")
    print(f"Kategorik sutun sayisi : {len(categorical_cols)} "
          f"{categorical_cols}")
    print(f"Baseline X_train shape : {X_train_base.shape}")
    print(f"Baseline X_test shape  : {X_test_base.shape}")
    print(f"X_train shape          : {X_train_adv.shape} "
          f"(satir: {X_train_adv.shape[0]}, sutun: {X_train_adv.shape[1]})")
    print(f"X_test shape           : {X_test_adv.shape} "
          f"(satir: {X_test_adv.shape[0]}, sutun: {X_test_adv.shape[1]})")
    print(f"y_train shape          : {y_train_clean.shape}")
    print(f"y_test shape           : {y_test_clean.shape}")
    print("Train sinif dagilimi   :",
          y_train_clean.value_counts().sort_index().to_dict())
    print("Test sinif dagilimi    :",
          y_test_clean.value_counts().sort_index().to_dict())
    print(f"Dosyalar kaydedildi    : {OUTPUT_DIR}")


if __name__ == "__main__":
    run_preprocessing()
