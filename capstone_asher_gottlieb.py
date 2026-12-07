"""Retail capstone starter: inspect and prepare the source CSV."""

from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"

# 1. LOAD
raw = pd.read_csv(DATA / "capstone_retail.csv")
print("Raw shape:", raw.shape)
print(raw.head())
raw.info()
print(raw.isna().sum())
print(raw.describe())

# 2. CLEAN
# Remove exact duplicates before normalizing values so that formatting changes
# don't collapse separate orders. The file has no order ID.
df = raw.drop_duplicates().copy()
print("Exact duplicates removed:", len(raw) - len(df))
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Mixed date formats include ISO and US-style dates. Undated rows cannot be
# assigned to a time period, so keep them with a blank date for other analyses.
df["order_date"] = pd.to_datetime(df["order_date"], format="mixed", errors="coerce")

# Keep the sign of monetary values because a negative price represents a return.
df["unit_price"] = pd.to_numeric(df["unit_price"].str.replace(r"[$,]", "", regex=True))
df["product_category"] = (
    df["product_category"].str.strip().str.title()
    .replace({"Electronix": "Electronics", "Furnitu Re": "Furniture"})
)
# Preserve orders with a missing region and mark their region as unknown.
df["region"] = df["region"].str.strip().replace("", pd.NA).fillna("Unknown")
df["customer_segment"] = df["customer_segment"].str.strip()
# The instructor identifies 9999 as a placeholder. Keep zero quantities
# visible and flag them separately so they can be reviewed before analysis.
placeholder = df["quantity_sold"].eq(9999)
zero_quantity = df["quantity_sold"].eq(0)
df["quantity_status"] = "recorded"
df.loc[df["quantity_sold"].isna(), "quantity_status"] = "missing"
df.loc[placeholder, "quantity_status"] = "placeholder"
df.loc[zero_quantity, "quantity_status"] = "zero"
df["quantity_sold"] = df["quantity_sold"].mask(placeholder)

# 3. DERIVED COLUMNS
df["is_return"] = df["unit_price"].lt(0)
df["month"] = df["order_date"].dt.month.astype("Int64")
df["quarter"] = df["order_date"].dt.quarter.astype("Int64")
# Missing quantities produce blank revenue instead of an invented sale.
df["revenue"] = (df["unit_price"] * df["quantity_sold"]).round(2)

# 4. DESCRIPTIVE SUMMARY
print("Prepared shape:", df.shape)
print(df[["unit_price", "quantity_sold", "revenue"]].describe())
print("Missing or invalid dates:", df["order_date"].isna().sum())
print("Unknown regions:", df["region"].eq("Unknown").sum())
print("Return rows:", df["is_return"].sum())
print(df["quantity_status"].value_counts())

# 5. BUSINESS QUESTION 1
regional = (
    df.loc[df["region"].ne("Unknown")]
    .pivot_table(
        index="region", columns="product_category", values="revenue",
        aggfunc="sum",
    )
)
print(regional.round(2))
print(regional.idxmax(axis=1))

# 6. BUSINESS QUESTION 2
monthly = (
    df.dropna(subset=["order_date", "revenue"])
    .assign(period=lambda rows: rows["order_date"].dt.to_period("M"))
    .groupby(["period", "product_category"], as_index=False)["revenue"]
    .sum()
)
winners = monthly.loc[monthly.groupby("period")["revenue"].idxmax()]
print(winners.to_string(index=False))

# 7. BUSINESS QUESTION 3
def recorded_revenue(rows):
    price = pd.to_numeric(
        rows["Unit Price"].str.replace(r"[$,]", "", regex=True)
    )
    return (price * rows["Quantity Sold"]).round(2).sum()

raw_total = recorded_revenue(raw)
dedup_total = recorded_revenue(raw.drop_duplicates())
clean_total = df["revenue"].sum()

difference = raw_total - clean_total
print(f"Raw estimate: ${raw_total:,.2f}")
print(f"After removing duplicates: ${dedup_total:,.2f}")
print(f"Cleaned estimate: ${clean_total:,.2f}")
print(f"Raw minus cleaned: ${difference:,.2f} ({difference / clean_total:.1%})")


import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter

charts = DATA.parent / "charts"
charts.mkdir(exist_ok=True)

def save_chart(fig, filename):
    fig.tight_layout()
    fig.savefig(charts / filename, dpi=180, bbox_inches="tight")
    plt.close(fig)

# Q1 — Which product category led in each region?
fig, ax = plt.subplots(figsize=(10, 4))
heatmap = ax.imshow(regional.to_numpy(), cmap="Blues", aspect="auto")
ax.set_xticks(range(len(regional.columns)), regional.columns,
              rotation=30, ha="right")
ax.set_yticks(range(len(regional.index)), regional.index)
ax.set(title="Net Revenue by Region and Product Category",
       xlabel="Product category", ylabel="Region")
fig.colorbar(heatmap, ax=ax, label="Net revenue (USD)",
             format=StrMethodFormatter("${x:,.0f}"))
save_chart(fig, "q1_regional_revenue.png")

# Q2 — How did the leading category perform each month?
fig, ax = plt.subplots(figsize=(10, 4))
months = [period.strftime("%b") for period in winners["period"]]
ax.bar(months, winners["revenue"], color="#2878A8")
ax.set(title="Net Revenue of the Leading Category by Month",
       xlabel="Month in 2025", ylabel="Net revenue (USD)")
ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
ax.text(0.02, 0.97, "Electronics led in all 12 months",
        transform=ax.transAxes, va="top")
ax.margins(y=0.22)
save_chart(fig, "q2_monthly_leader.png")

# Q3 — How much did cleaning change the revenue estimate?
fig, ax = plt.subplots(figsize=(8, 4))
totals = [raw_total, dedup_total, clean_total]
bars = ax.bar(["Raw records", "Duplicates removed", "Cleaned estimate"],
              totals, color=["#8498A8", "#8498A8", "#2878A8"])

ax.bar_label(bars, labels=[f"${value:,.0f}" for value in totals], padding=4)
ax.set(title="Estimated Net Revenue Before and After Cleaning",
       xlabel="Cleaning stage", ylabel="Estimated net revenue (USD)")
ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
ax.margins(y=0.18)
save_chart(fig, "q3_cleaning_impact.png")
print(f"Saved three charts to {charts}")

# 8. SAVE CLEAN DATA
df.to_csv(DATA / "clean_data.csv", index=False, date_format="%Y-%m-%d")


