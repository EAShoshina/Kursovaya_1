"""
Визуализации для EDA и анализа «Меркур Авто».
11 графиков в одном PNG-файле.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_clean(path: str = "autokz2019_cleaned.csv") -> pd.DataFrame:
    df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
    df["SaleDate"] = pd.to_datetime(df["SaleDate"], errors="coerce")
    return df


def market_figure(df: pd.DataFrame, path: str = "visualizations.png"):
    fig = plt.figure(figsize=(20, 28))

    # 1. Топ-15 брендов
    ax = plt.subplot(4, 3, 1)
    top = df.groupby("Brand", observed=True)["Quantity"].sum().nlargest(15).sort_values()
    ax.barh(top.index, top.values, color=plt.cm.viridis(np.linspace(0.3, 0.9, len(top))))
    ax.set_title("Top 15 Brands by Units", fontweight="bold")

    # 2. Доли рынка
    ax = plt.subplot(4, 3, 2)
    top_pie = df.groupby("Brand", observed=True)["Quantity"].sum().nlargest(8)
    ax.pie(top_pie.values, labels=top_pie.index, autopct="%1.1f%%", startangle=90)
    ax.set_title("Market Share by Brand (Top 8)", fontweight="bold")

    # 3. Месячная динамика
    ax = plt.subplot(4, 3, 3)
    dv = df[df["SaleDate"].notna()].copy()
    dv["Month"] = dv["SaleDate"].dt.month
    m = dv.groupby("Month")["Quantity"].sum()
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep"]
    bars = ax.bar(names[:len(m)], m.values, color=plt.cm.Blues(np.linspace(0.3, 0.8, len(m))))
    ax.set_title("Monthly Sales (Jan–Sep 2019)", fontweight="bold")
    for b, v in zip(bars, m.values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.0f}",
                ha="center", va="bottom", fontsize=8)

    # 4. Топливо
    ax = plt.subplot(4, 3, 4)
    f = df.groupby("FuelType", observed=True)["Quantity"].sum()
    ax.pie(f.values, labels=f.index, autopct="%1.1f%%", startangle=90)
    ax.set_title("Fuel Type", fontweight="bold")

    # 5. Привод
    ax = plt.subplot(4, 3, 5)
    d = df.groupby("DriveType", observed=True)["Quantity"].sum()
    ax.pie(d.values, labels=d.index, autopct="%1.1f%%", startangle=90)
    ax.set_title("Drive Type", fontweight="bold")

    # 6. КПП
    ax = plt.subplot(4, 3, 6)
    t = df.groupby("Transmission", observed=True)["Quantity"].sum()
    bars = ax.bar(t.index.astype(str), t.values, color=["#4CAF50", "#FF9800"])
    ax.set_title("Transmission", fontweight="bold")
    for b, v in zip(bars, t.values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.0f}",
                ha="center", va="bottom", fontsize=10)

    # 7. Топ-10 регионов
    ax = plt.subplot(4, 3, 7)
    r = df.groupby("Region", observed=True)["Quantity"].sum().sort_values().tail(10)
    ax.barh(r.index, r.values, color=plt.cm.Oranges(np.linspace(0.3, 0.8, len(r))))
    ax.set_title("Top 10 Regions", fontweight="bold")

    # 8. Распределение цен
    ax = plt.subplot(4, 3, 8)
    ax.hist(df["Price"].dropna(), bins=50, color="#2196F3", edgecolor="white", alpha=0.7)
    ax.axvline(df["Price"].mean(), color="red", ls="--",
               label=f"Mean ${df['Price'].mean():,.0f}")
    ax.axvline(df["Price"].median(), color="green", ls="--",
               label=f"Median ${df['Price'].median():,.0f}")
    ax.set_title("Price Distribution", fontweight="bold")
    ax.legend(fontsize=8)

    # 9. Mercur vs Рынок по классам
    ax = plt.subplot(4, 3, 9)
    mercur = df[df["Company"] == "Mercur Auto"]
    market_cls = df.groupby("Class2013", observed=True)["Quantity"].sum()
    mercur_cls = mercur.groupby("Class2013", observed=True)["Quantity"].sum()
    cls = market_cls.nlargest(8).index
    x = np.arange(len(cls))
    w = 0.35
    ax.bar(x - w / 2, market_cls.reindex(cls).fillna(0).values, w,
           label="Market", color="#4CAF50")
    ax.bar(x + w / 2, mercur_cls.reindex(cls).fillna(0).values, w,
           label="Mercur", color="#FF9800")
    ax.set_xticks(x)
    ax.set_xticklabels([str(c)[:20] for c in cls], rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("Units sold")
    ax.set_title("Mercur Auto vs Market by Class", fontweight="bold")
    ax.legend(fontsize=9)

    # 10. Продажи по году выпуска (ProductionYear)
    ax = plt.subplot(4, 3, 10)
    py = df.groupby("ProductionYear", observed=True)["Quantity"].sum().sort_index()
    ax.bar(py.index.astype(str), py.values, color="#9C27B0")
    ax.set_title("Sales by Production Year", fontweight="bold")
    ax.tick_params(axis="x", rotation=45)

    # 11. Топ-10 моделей
    ax = plt.subplot(4, 3, 11)
    mod = df.groupby("Model", observed=True)["Quantity"].sum().nlargest(10).sort_values()
    ax.barh(mod.index, mod.values, color=plt.cm.plasma(np.linspace(0.3, 0.9, len(mod))))
    ax.set_title("Top 10 Models by Units", fontweight="bold")

    # 12. Mercur: доля 4WD vs рынок (столбцы)
    ax = plt.subplot(4, 3, 12)
    m_drive = mercur.groupby("DriveType", observed=True)["Quantity"].sum()
    mk_drive = df.groupby("DriveType", observed=True)["Quantity"].sum()
    cats = ["4WD", "FWD", "RWD", "Unknown"]
    m_vals = [m_drive.get(c, 0) / m_drive.sum() * 100 if m_drive.sum() else 0 for c in cats]
    mk_vals = [mk_drive.get(c, 0) / mk_drive.sum() * 100 if mk_drive.sum() else 0 for c in cats]
    x = np.arange(len(cats))
    ax.bar(x - 0.2, mk_vals, 0.4, label="Market", color="#4CAF50")
    ax.bar(x + 0.2, m_vals, 0.4, label="Mercur", color="#FF9800")
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("% of units")
    ax.set_title("Drive Type Share: Mercur vs Market", fontweight="bold")
    ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Визуализации сохранены: {path}")


def main():
    df = load_clean()
    market_figure(df)


if __name__ == "__main__":
    main()