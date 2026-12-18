"""
Очистка данных о продажах автомобилей в Казахстане за 2019 год.
Курсовой проект: предподготовка и анализ данных.
"""
import pandas as pd
import numpy as np
import re

def clean_production_year(df: pd.DataFrame) -> pd.DataFrame:
    """Убираем пробелы внутри года: «2 018» → 2018."""
    if "ProductionYear" in df.columns:
        df["ProductionYear"] = pd.to_numeric(
            df["ProductionYear"].astype(str).str.replace(" ", "", regex=False),
            errors="coerce"
        ).astype("Int64")
    return df

def load_raw(path: str = "autokz2019.csv") -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", decimal=",", encoding="utf-8")
    english_cols = [
        "Year", "Month", "Company", "Brand", "Model", "Modification",
        "ProductionYear", "Country", "FuelType", "EngineVolume",
        "Transmission", "DriveType", "Segment", "Region", "DealerName",
        "ClientType", "PaymentType", "Quantity", "Price", "SaleAmount",
        "Region2", "Segment2013", "Class2013", "SegmentEng", "Localization",
    ]
    df.columns = english_cols
    print(f"Исходный размер: {df.shape}")
    return df


def drop_useless_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Удаляем столбцы без аналитической ценности / с критичным числом пропусков.
    SegmentEng (Сегмент ЕПР) тоже удаляется — так требует задание.
    """
    cols_to_drop = [
        "ClientType", "PaymentType", "Segment", "Segment2013",
        "Localization", "DealerName", "Modification", "SegmentEng",
    ]
    df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])
    print(f"После удаления столбцов: {df.shape}")
    return df


def drop_empty_and_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Удаляем полностью пустые строки и явные дубликаты. Выводим число удалённых."""
    before = len(df)
    df = df.dropna(how="all")
    after_empty = len(df)
    df = df.drop_duplicates()
    after_dedup = len(df)
    print(f"Удалено пустых строк: {before - after_empty}")
    print(f"Удалено явных дубликатов: {after_empty - after_dedup}")
    print(f"Итог: {after_dedup} строк")
    return df.reset_index(drop=True)


def encode_country(df: pd.DataFrame) -> pd.DataFrame:
    """Приводим названия стран к ALPHA-3."""
    country_map = {
        "Германия": "DEU", "США": "USA", "Казахстан": "KAZ",
        "Республика Казахстан": "KAZ", "Япония": "JPN",
        "Южная Корея": "KOR", "Корея": "KOR", "Франция": "FRA",
        "Италия": "ITA", "Швеция": "SWE", "Китай": "CHN",
        "Великобритания": "GBR", "UK": "GBR", "Австрия": "AUT",
        "Российская Федерация": "RUS", "Россия": "RUS",
        "Таиланд": "THA", "Узбекистан": "UZB", "Венгрия": "HUN",
        "Турция": "TUR", "Испания": "ESP", "Нидерланды": "NLD",
        "Польша": "POL", "Белоруссия": "BLR", "Бельгия": "BEL",
    }
    df["Country"] = df["Country"].apply(
        lambda x: country_map.get(str(x).strip(), x) if pd.notna(x) else x
    )
    return df


def encode_fuel(df: pd.DataFrame) -> pd.DataFrame:
    """
    Бензин→F, Дизель→D, Электро→E, Гибрид→HYB.
    Всё остальное → NaN. Показываем, сколько строк потеряли топливо.
    """
    fuel_map = {
        "Бензин": "F", "бензин": "F",
        "Дизель": "D", "дизель": "D",
        "Электро": "E", "Электричество": "E",
        "Гибрид": "HYB", "гибрид": "HYB",
    }
    before_notna = df["FuelType"].notna().sum()
    df["FuelType"] = df["FuelType"].apply(
        lambda x: fuel_map.get(str(x).strip(), np.nan) if pd.notna(x) else np.nan
    )
    after_notna = df["FuelType"].notna().sum()
    print(f"Топливо: было непустых {before_notna}, стало {after_notna}, "
          f"потеряно {before_notna - after_notna} (не распознано)")
    return df


def normalize_drive(df: pd.DataFrame) -> pd.DataFrame:
    """4WD / FWD / RWD / Unknown."""
    def _norm(x):
        if pd.isna(x):
            return "Unknown"
        s = str(x).strip().lower()
        if s in ["передний", "fwd", "front-wheel drive", "ff", "передний привод"]:
            return "FWD"
        if s in ["задний", "rwd", "rear-wheel drive", "задний привод"]:
            return "RWD"
        if s in ["полный", "4wd", "awd", "quattro", "4motion", "полный привод",
                 "4x4", "4 x 4", "4wd permanent", "4х4", "full-time 4wd"]:
            return "4WD"
        if any(p in s for p in ["4х", "4x", "4wd"]):
            return "4WD"
        return "Unknown"
    df["DriveType"] = df["DriveType"].apply(_norm)
    return df


def normalize_transmission(df: pd.DataFrame) -> pd.DataFrame:
    """Только «Автомат» и «Механика»."""
    manual_patterns = ["мт", "мкпп", "мкп", "мех", "механика", "mt", "m/t"]
    auto_patterns = ["ат", "акпп", "акп", "автомат", "at", "dct", "dsg",
                     "pdk", "powershift", "tronic", "steptronic", "tiptronic",
                     "cvt", "вари", "a/t", "авт"]

    def _norm(x):
        if pd.isna(x):
            return np.nan
        s = str(x).strip().lower()
        if any(p in s for p in manual_patterns):
            return "Механика"
        if any(p in s for p in auto_patterns):
            return "Автомат"
        return np.nan

    df["Transmission"] = df["Transmission"].apply(_norm)
    return df


def clean_engine_volume(df: pd.DataFrame) -> pd.DataFrame:
    """
    Объём двигателя:
    - запятые → точки, убираем 'L' и текстовые суффиксы;
    - Niva: 26.7, 25.7, ..., 2.7 → 1.7 (только для модели Niva!);
    - Jaguar: 400 → 4.0;
    - всё, что > 50 после исправлений → NaN.
    Возвращаем также счётчик исправленных аномалий для отчёта.
    """
    niva_fixed = 0
    jag_fixed = 0

    def _extract(row):
        nonlocal niva_fixed, jag_fixed
        x = row["EngineVolume"]
        if pd.isna(x):
            return np.nan
        s = str(x).strip().replace("L", "").replace("l", "")
        s = re.sub(
            r"\s*(MPI|GDI|CRDI|TDI|Turbo|TFSI|TDCI|Common Rail|T-GDI|DI|VGT|WGT)\s*",
            "", s, flags=re.IGNORECASE,
        )
        m = re.search(r"([\d.,]+)", s)
        if not m:
            return np.nan
        try:
            val = float(m.group(1).replace(",", "."))
        except ValueError:
            return np.nan

        model = str(row.get("Model", "")).lower()

        # Аномалия Niva: 2.7..26.7 → 1.7 (только для Niva)
        if "niva" in model and 2.0 < val < 30.0:
            niva_fixed += 1
            return 1.7

        # Аномалия Jaguar: 400 → 4.0
        if val >= 100:
            jag_fixed += 1
            return round(val / 100.0, 1)

        if val > 50:
            return np.nan

        return val

    df["EngineVolume"] = df.apply(_extract, axis=1)
    print(f"Объём двигателя: исправлено Niva-аномалий: {niva_fixed}, "
          f"Jaguar-аномалий (>=100): {jag_fixed}")
    return df


def to_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Числовые столбцы + обоснованная обработка возвратов и опта."""
    for col in ["Quantity", "Price", "SaleAmount"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["is_return"] = (df["Quantity"] == -1).astype("int8")
    print(f"Возвратов (Quantity=-1): {df['is_return'].sum()}")

    df["is_wholesale"] = (df["Quantity"] >= 10).astype("int8")
    print(f"Оптовых заказов (Quantity>=10): {df['is_wholesale'].sum()}")

    bad_zero = df[(df["SaleAmount"] == 0) & (df["Quantity"].isna())]
    if len(bad_zero):
        print(f"Удалено строк с SaleAmount=0 и Quantity=NaN: {len(bad_zero)}")
        df = df.drop(index=bad_zero.index)

    return df


def create_sale_date(df: pd.DataFrame) -> pd.DataFrame:
    """Векторизованное создание SaleDate = последний день месяца."""
    month_map = {
        "Январь": 1, "Февраль": 2, "Март": 3, "Апрель": 4,
        "Май": 5, "Июнь": 6, "Июль": 7, "Август": 8,
        "Сентябрь": 9, "Октябрь": 10, "Ноябрь": 11, "Декабрь": 12,
    }
    df["MonthNum"] = df["Month"].map(month_map).astype("Int64")
    bad_month = df["MonthNum"].isna().sum()
    if bad_month:
        print(f"ВНИМАНИЕ: не распознано месяцев: {bad_month}")

    # Безопасно: собираем дату только там, где есть год и месяц
    year_str = df["Year"].astype("Int64").astype(str)
    month_str = df["MonthNum"].astype("Int64").astype(str)
    raw = year_str + "-" + month_str + "-01"
    raw = raw.where(df["Year"].notna() & df["MonthNum"].notna(), other=None)

    df["SaleDate"] = (
        pd.to_datetime(raw, errors="coerce")
        + pd.offsets.MonthEnd(0)
    )
    df = df.drop(columns=["Year", "Month", "MonthNum"])
    return df


def normalize_company(df: pd.DataFrame) -> pd.DataFrame:
    """Устраняем неявные дубликаты компаний."""
    def _norm(x):
        if pd.isna(x):
            return x
        s = str(x).strip().lower()
        if "mercur" in s or "меркур" in s:
            return "Mercur Auto"
        if "бавария" in s or "bavaria" in s:
            return "AvtoTsentr-Bavaria"
        if "autokapital" in s or "автокапитал" in s:
            return "Autokapital"
        if "ммс рус" in s or "mmc rus" in s:
            return "MMC Rus"
        if "равон" in s or "ravon" in s:
            return "Ravon Motors Kazakhstan"
        if "caspian" in s or "каспиан" in s:
            return "Caspian Motors"
        return str(x).strip()

    df["Company"] = df["Company"].apply(_norm)
    return df


def normalize_regions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Регистр: каждое слово с заглавной буквы.
    Дефисные слова капитализируются по частям: Нур-Султан, Усть-Каменогорск.
    «область» — строчным.
    """
    def _cap_word(w: str) -> str:
        return "-".join(part.capitalize() for part in w.split("-"))

    def _norm(x):
        if pd.isna(x):
            return x
        s = str(x).strip()
        if not s:
            return s
        words = s.split()
        out = []
        for w in words:
            lw = w.lower()
            if lw == "область":
                out.append("область")
            elif lw in {"г.", "город"}:
                out.append(w.capitalize())
            else:
                out.append(_cap_word(w))
        return " ".join(out)

    df["Region"] = df["Region"].apply(_norm)
    df["Region2"] = df["Region2"].apply(_norm)
    return df


def finalize_types(df: pd.DataFrame) -> pd.DataFrame:
    """Финальные типы."""
    df["SaleDate"] = pd.to_datetime(df["SaleDate"], errors="coerce")
    for col in ["FuelType", "Transmission", "DriveType", "Class2013",
                "Brand", "Country"]:
        if col in df.columns:
            df[col] = df[col].astype("category")
    return df


def main():
    df = load_raw()
    df = drop_useless_columns(df)
    df = drop_empty_and_duplicates(df)
    df = encode_country(df)
    df = encode_fuel(df)
    df = normalize_drive(df)
    df = normalize_transmission(df)
    df = clean_engine_volume(df)
    df = to_numeric_columns(df)
    df = create_sale_date(df)
    df = normalize_company(df)
    df = normalize_regions(df)
    df = clean_production_year(df)
    df = finalize_types(df)

    print("\n=== КОНТРОЛЬ ===")
    print(f"Финальный размер: {df.shape}")
    print(f"\nПропуски:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
    print(f"\nУникальные компании:\n{df['Company'].value_counts().to_string()}")
    print(f"\nMercur Auto по брендам (единицы):\n"
      f"{df[df['Company']=='Mercur Auto'].groupby('Brand', observed=True)['Quantity'].sum().sort_values(ascending=False).head(10).to_string()}")
    # Проверка регионов (для контроля регистра)
    print(f"\nПример регионов (топ-15):\n"
          f"{df['Region'].value_counts().head(15).to_string()}")

    df.to_csv("autokz2019_cleaned.csv", sep=";", index=False, encoding="utf-8-sig")
    print("\nСохранено: autokz2019_cleaned.csv")


if __name__ == "__main__":
    main()