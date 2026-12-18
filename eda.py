"""
EDA очищенного датасета + анализ позиции «Меркур Авто».
Все ключевые цифры выводятся в консоль и сохраняются в eda_results.txt.
"""
import pandas as pd
import numpy as np


def load_clean(path: str = "autokz2019_cleaned.csv") -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    df["SaleDate"] = pd.to_datetime(df["SaleDate"], errors="coerce")
    print(f"Загружено: {df.shape[0]} строк, {df.shape[1]} столбцов")
    return df


def _weighted_avg_price(df: pd.DataFrame) -> float:
    """Взвешенный средний чек. Единая функция — чтобы не было расхождений."""
    qty = df["Quantity"].sum()
    if qty == 0 or pd.isna(qty):
        return np.nan
    return float((df["Price"] * df["Quantity"]).sum() / qty)


def market_overview(df: pd.DataFrame) -> dict:
    """Собираем все рыночные агрегаты в один словарь."""
    res = {}

    res["brand_sales"] = df.groupby("Brand", observed=True).agg(
        units=("Quantity", "sum"),
        revenue=("SaleAmount", "sum"),
        avg_price=("Price", "mean"),
    ).sort_values("units", ascending=False)

    res["model_sales"] = df.groupby("Model", observed=True).agg(
        units=("Quantity", "sum"),
        revenue=("SaleAmount", "sum"),
    ).sort_values("units", ascending=False)

    res["production_year"] = df.groupby("ProductionYear", observed=True).agg(
        units=("Quantity", "sum"),
        revenue=("SaleAmount", "sum"),
    ).sort_values("ProductionYear")

    df_valid = df[df["SaleDate"].notna()].copy()
    df_valid["Month"] = df_valid["SaleDate"].dt.month
    res["monthly_sales"] = df_valid.groupby("Month")["Quantity"].sum()

    res["country_sales"] = df.groupby("Country", observed=True).agg(
        units=("Quantity", "sum"), revenue=("SaleAmount", "sum")
    ).sort_values("units", ascending=False)

    res["fuel_sales"] = df.groupby("FuelType", observed=True).agg(
        units=("Quantity", "sum"), revenue=("SaleAmount", "sum")
    )
    res["drive_sales"] = df.groupby("DriveType", observed=True).agg(
        units=("Quantity", "sum"), revenue=("SaleAmount", "sum")
    )
    res["trans_sales"] = df.groupby("Transmission", observed=True).agg(
        units=("Quantity", "sum"), revenue=("SaleAmount", "sum")
    )
    res["region_sales"] = df.groupby("Region", observed=True).agg(
        units=("Quantity", "sum"), revenue=("SaleAmount", "sum")
    ).sort_values("units", ascending=False)
    res["class_sales"] = df.groupby("Class2013", observed=True).agg(
        units=("Quantity", "sum"), revenue=("SaleAmount", "sum")
    ).sort_values("units", ascending=False)

    res["market_avg_price_weighted"] = _weighted_avg_price(df)
    res["market_avg_price_simple"] = df["Price"].mean()
    res["market_median_price"] = df["Price"].median()

    res["price_desc"] = df["Price"].describe()
    res["engine_desc"] = df["EngineVolume"].describe()

    # Возвраты и опт — выносим в сводку
    res["returns"] = int(df["is_return"].sum()) if "is_return" in df else 0
    res["wholesale"] = int(df["is_wholesale"].sum()) if "is_wholesale" in df else 0

    return res


def mercur_analysis(df: pd.DataFrame, market: dict) -> dict:
    """Анализ «Меркур Авто» с корректными базами сравнения."""
    mercur = df[df["Company"] == "Mercur Auto"].copy()
    res = {}

    res["records"] = len(mercur)
    res["units"] = mercur["Quantity"].sum()
    res["revenue"] = mercur["SaleAmount"].sum()

    total_units = df["Quantity"].sum()
    total_revenue = df["SaleAmount"].sum()
    res["share_units"] = res["units"] / total_units * 100
    res["share_revenue"] = res["revenue"] / total_revenue * 100

    # Взвешенный средний чек — та же функция, что и для рынка
    res["avg_price_weighted"] = _weighted_avg_price(mercur)
    res["avg_price_simple"] = mercur["Price"].mean()
    res["avg_price_diff_pct"] = (
        (res["avg_price_weighted"] - market["market_avg_price_weighted"])
        / market["market_avg_price_weighted"] * 100
    )

    res["by_brand"] = mercur.groupby("Brand", observed=True).agg(
        units=("Quantity", "sum"), revenue=("SaleAmount", "sum"),
        avg_price=("Price", "mean")
    ).sort_values("revenue", ascending=False)

    res["by_model"] = mercur.groupby("Model", observed=True).agg(
        units=("Quantity", "sum"), revenue=("SaleAmount", "sum")
    ).sort_values("units", ascending=False)

    res["by_region"] = mercur.groupby("Region", observed=True).agg(
        units=("Quantity", "sum"), revenue=("SaleAmount", "sum")
    ).sort_values("revenue", ascending=False)

    res["by_class"] = mercur.groupby("Class2013", observed=True).agg(
        units=("Quantity", "sum"), revenue=("SaleAmount", "sum")
    ).sort_values("revenue", ascending=False)

    res["by_fuel"] = mercur.groupby("FuelType", observed=True).agg(
        units=("Quantity", "sum"), revenue=("SaleAmount", "sum")
    )
    res["by_drive"] = mercur.groupby("DriveType", observed=True).agg(
        units=("Quantity", "sum"), revenue=("SaleAmount", "sum")
    )

    # Доли привода Mercur: от всех и от известных (без Unknown)
    res["drive_share_all"] = (
        res["by_drive"]["units"] / res["units"] * 100
    ).round(1).to_dict()

    known = res["by_drive"].drop(index="Unknown", errors="ignore")
    res["drive_share_known"] = (
        known["units"] / known["units"].sum() * 100
    ).round(1).to_dict() if known["units"].sum() else {}

    # Доли топлива Mercur: от всех и от известных (без NaN)
    res["fuel_share_all"] = (
        res["by_fuel"]["units"] / res["units"] * 100
    ).round(1).to_dict()

    known_fuel = res["by_fuel"].dropna(subset=["units"])
    res["fuel_share_known"] = (
        known_fuel["units"] / known_fuel["units"].sum() * 100
    ).round(1).to_dict() if known_fuel["units"].sum() else {}

    # Сравнение структуры: доля бренда в Mercur vs доля на рынке
    brand_share = []
    for brand in market["brand_sales"].head(15).index:
        m_units = market["brand_sales"].loc[brand, "units"]
        mer_units = res["by_brand"]["units"].get(brand, 0)
        brand_share.append({
            "Brand": brand,
            "market_units": m_units,
            "mercur_units": mer_units,
            "mercur_share_in_brand_pct": mer_units / m_units * 100 if m_units else 0,
        })
    res["brand_comparison"] = pd.DataFrame(brand_share)

    # Месячная динамика Mercur
    mv = mercur[mercur["SaleDate"].notna()].copy()
    mv["Month"] = mv["SaleDate"].dt.month
    res["monthly"] = mv.groupby("Month")["Quantity"].sum()

    return res


def save_report(market: dict, mercur: dict, path: str = "eda_results.txt"):
    lines = []
    lines.append("EDA RESULTS\n" + "=" * 60 + "\n")

    lines.append("1. РЫНОК ПО БРЕНДАМ (топ-15)\n")
    lines.append(market["brand_sales"].head(15).to_string() + "\n\n")

    lines.append("1b. РЫНОК ПО МОДЕЛЯМ (топ-15)\n")
    lines.append(market["model_sales"].head(15).to_string() + "\n\n")

    lines.append("1c. РЫНОК ПО ГОДУ ВЫПУСКА (ProductionYear)\n")
    lines.append(market["production_year"].to_string() + "\n\n")

    lines.append("2. РЫНОК ПО МЕСЯЦАМ\n")
    lines.append(market["monthly_sales"].to_string() + "\n\n")

    lines.append("3. РЫНОК ПО СТРАНАМ\n")
    lines.append(market["country_sales"].to_string() + "\n\n")

    lines.append("4. ТОПЛИВО / ПРИВОД / КПП\n")
    lines.append(market["fuel_sales"].to_string() + "\n")
    lines.append(market["drive_sales"].to_string() + "\n")
    lines.append(market["trans_sales"].to_string() + "\n\n")

    lines.append("5. ТОП-10 РЕГИОНОВ\n")
    lines.append(market["region_sales"].head(10).to_string() + "\n\n")

    lines.append("6. КЛАССЫ 2013\n")
    lines.append(market["class_sales"].to_string() + "\n\n")

    lines.append("7. ЦЕНЫ (describe)\n")
    lines.append(market["price_desc"].to_string() + "\n")
    lines.append(f"Взвешенный средний чек рынка: ${market['market_avg_price_weighted']:,.0f}\n")
    lines.append(f"Простой средний чек рынка: ${market['market_avg_price_simple']:,.0f}\n")
    lines.append(f"Медиана: ${market['market_median_price']:,.0f}\n\n")

    lines.append("8. ОБЪЁМ ДВИГАТЕЛЯ (describe)\n")
    lines.append(market["engine_desc"].to_string() + "\n\n")

    lines.append(f"Возвратов: {market['returns']}\n")
    lines.append(f"Оптовых заказов (>=10 шт): {market['wholesale']}\n\n")

    lines.append("=" * 60 + "\nMERCUR AUTO\n" + "=" * 60 + "\n")
    lines.append(f"Записей: {mercur['records']}\n")
    lines.append(f"Единиц: {mercur['units']:.0f}\n")
    lines.append(f"Выручка: ${mercur['revenue']:,.0f}\n")
    lines.append(f"Доля по объёму: {mercur['share_units']:.2f}%\n")
    lines.append(f"Доля по выручке: {mercur['share_revenue']:.2f}%\n")
    lines.append(f"Взвешенный средний чек Mercur: ${mercur['avg_price_weighted']:,.0f}\n")
    lines.append(f"Простой средний чек Mercur: ${mercur['avg_price_simple']:,.0f}\n")
    lines.append(f"Отличие от рынка (взвеш.): {mercur['avg_price_diff_pct']:+.1f}%\n\n")

    lines.append("Доли привода Mercur (от всех), %:\n" + str(mercur["drive_share_all"]) + "\n")
    lines.append("Доли привода Mercur (без Unknown), %:\n" + str(mercur["drive_share_known"]) + "\n\n")
    lines.append("Доли топлива Mercur (от всех), %:\n" + str(mercur["fuel_share_all"]) + "\n")
    lines.append("Доли топлива Mercur (без NaN), %:\n" + str(mercur["fuel_share_known"]) + "\n\n")

    lines.append("По брендам:\n" + mercur["by_brand"].to_string() + "\n\n")
    lines.append("По моделям:\n" + mercur["by_model"].to_string() + "\n\n")
    lines.append("По регионам:\n" + mercur["by_region"].to_string() + "\n\n")
    lines.append("По классам:\n" + mercur["by_class"].to_string() + "\n\n")
    lines.append("По топливу:\n" + mercur["by_fuel"].to_string() + "\n\n")
    lines.append("По приводу:\n" + mercur["by_drive"].to_string() + "\n\n")
    lines.append("Сравнение по брендам (Mercur vs рынок):\n")
    lines.append(mercur["brand_comparison"].to_string(index=False) + "\n\n")
    lines.append("Месячная динамика Mercur:\n" + mercur["monthly"].to_string() + "\n")

    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(lines))
    print(f"Отчёт сохранён: {path}")


def main():
    df = load_clean()
    market = market_overview(df)
    mercur = mercur_analysis(df, market)

    print("\n=== РЫНОК: ТОП-10 БРЕНДОВ ===")
    print(market["brand_sales"].head(10).to_string())
    print("\n=== РЫНОК: ТОП-10 МОДЕЛЕЙ ===")
    print(market["model_sales"].head(10).to_string())
    print("\n=== РЫНОК: ПО ГОДУ ВЫПУСКА ===")
    print(market["production_year"].to_string())
    print("\n=== MERCUR AUTO ===")
    print(f"Единиц: {mercur['units']:.0f}, выручка: ${mercur['revenue']:,.0f}")
    print(f"Доля: {mercur['share_units']:.2f}% (объём), {mercur['share_revenue']:.2f}% (выручка)")
    print(f"Взвешенный средний чек Mercur: ${mercur['avg_price_weighted']:,.0f} "
          f"(рынок: ${market['market_avg_price_weighted']:,.0f}, "
          f"отличие {mercur['avg_price_diff_pct']:+.1f}%)")
    print(f"Доли привода (все): {mercur['drive_share_all']}")
    print(f"Доли привода (без Unknown): {mercur['drive_share_known']}")
    print(f"Доли топлива (все): {mercur['fuel_share_all']}")
    print(f"Доли топлива (без NaN): {mercur['fuel_share_known']}")
    print("\nMercur по брендам:\n", mercur["by_brand"].to_string())

    save_report(market, mercur)


if __name__ == "__main__":
    main()