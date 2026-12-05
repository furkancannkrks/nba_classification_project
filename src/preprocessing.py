"""NBA oyuncu verisi icin on isleme (preprocessing) modulu.

Bu modul su adimlari uygular:
    1. Veri yukleme ve birlestirme (Player Totals + Advanced + Draft).
    2. ``vorp`` sutunundan 3 sinifli ``success_level`` hedef degiskeni.
    3. ``player_id`` bazli GroupShuffleSplit ile %80 / %20 Train-Test ayrimi.
    4. Iki farkli eksik deger doldurma (MVI) pipeline'i:
       - Baseline: SimpleImputer(strategy='median')
       - Gelismis : KNNImputer
    5. Kategorik sutunlar icin TargetEncoder, sayisal sutunlar icin
       RobustScaler.
    6. Gelismis pipeline ciktilarinin ``outputs/`` klasorune ``.parquet``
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
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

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

# Tekrarlanabilirlik (reproducibility) icin sabit rastgelelik tohumu.
RANDOM_STATE = 42
TEST_SIZE = 0.20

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
#  - ws   : Win Shares, VORP ile ayni "oyuncunun takima kattigi deger"
#           kavramini olcen ozet bir metriktir; hedefle asiri koreledir.
# Bu sutunlar modele verilirse model oyuncunun istatistiklerinden
# "ogrenmek" yerine hedefin formulunu ezberler ve gercek dunyada
# genellenemeyen, yapay olarak yuksek skorlar elde edilir.
LEAKAGE_COLS = ["vorp", "bpm", "obpm", "dbpm", "ws","ows", "dws", "ws_48"]

NON_FEATURE_COLS = ID_COLS + LEAKAGE_COLS + [TARGET_COL]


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
    # Aksi halde pandas '_x' / '_y' ekli kopya sutunlar uretirdi.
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
    # Bu satir bazli bir islem oldugu icin split'ten once yapmak sizinti
    # yaratmaz.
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

    Not: test_size grup (oyuncu) sayisina gore uygulanir; satir orani
    bu nedenle tam olarak %20 olmayabilir.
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
# 4-5) MVI + Encoding + Scaling Pipeline'lari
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

    TargetEncoder hakkinda:
        'team', 'pos', 'college' gibi cok sayida kategorisi olan sutunlarda
        One-Hot Encoding yuzlerce sutun uretirdi. TargetEncoder her kategoriyi
        o kategorideki ortalama hedef degeri ile degistirir. success_level
        siralidir (0 < 1 < 2), bu yuzden ortalama anlamli bir "basari egilimi"
        verir. 'smoothing' az ornekli kategorilerde genel ortalamaya cekerek
        asiri uyumu (overfitting) azaltir. Eksik / Test'te yeni gorulen
        kategoriler genel ortalama (prior) ile kodlanir.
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
    Medyandan farkli olarak sutunlar arasi iliskileri kullanir (orn. az
    sut atan bir pivotun 3P% degeri, benzer pivotlara gore tahmin edilir).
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
# 6) Kayit ve Ana Akis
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
    """On isleme akisinin tamamini calistirir ve son boyutlari yazdirir."""
    # 1) Yukle ve birlestir.
    df = load_and_merge_data()

    # 2) Hedef degiskeni olustur, hedefi NaN olan satirlari at.
    df = create_target(df)

    # 3) Oyuncu bazli ayrim (split her seyden ONCE; fit islemleri sonra).
    X_train, X_test, y_train, y_test = group_train_test_split(df)
    numeric_cols, categorical_cols = get_column_types(X_train)

    # 4a) Baseline pipeline (median). Karsilastirma amacli calistirilir.
    baseline = build_baseline_preprocessor(numeric_cols, categorical_cols)
    X_train_base, X_test_base = fit_transform_split(
        baseline, X_train, X_test, y_train
    )

    # 4b) Gelismis pipeline (KNN). Kaydedilecek olan budur.
    advanced = build_advanced_preprocessor(numeric_cols, categorical_cols)
    X_train_adv, X_test_adv = fit_transform_split(
        advanced, X_train, X_test, y_train
    )

    # Doldurma sonrasi hicbir NaN kalmamali.
    assert not X_train_adv.isna().any().any(), "X_train'de NaN kaldi!"
    assert not X_test_adv.isna().any().any(), "X_test'te NaN kaldi!"

    # 5) Kaydet (index'ler sifirlanarak X ve y satirlari hizali tutulur).
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)
    save_outputs(
        X_train_adv.reset_index(drop=True),
        X_test_adv.reset_index(drop=True),
        y_train,
        y_test,
    )

    # 6) Terminale ozet bilgi.
    print("=" * 60)
    print("ON ISLEME TAMAMLANDI (Gelismis MVI: KNNImputer)")
    print("=" * 60)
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
    print(f"y_train shape          : {y_train.shape}")
    print(f"y_test shape           : {y_test.shape}")
    print("Train sinif dagilimi   :",
          y_train.value_counts().sort_index().to_dict())
    print("Test sinif dagilimi    :",
          y_test.value_counts().sort_index().to_dict())
    print(f"Dosyalar kaydedildi    : {OUTPUT_DIR}")


if __name__ == "__main__":
    run_preprocessing()
