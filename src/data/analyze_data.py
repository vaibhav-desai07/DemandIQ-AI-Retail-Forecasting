import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Locate project directories
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" /
    "sales_long_sample.csv"
)

REPORT_DIR = PROJECT_ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load processed data
df = pd.read_csv(DATA_PATH, parse_dates=["date"])
sns.set_theme(style="whitegrid")

# ----------------------------------
# 1. Basic dataset information
# ----------------------------------

print("\nDATASET INFORMATION")
print("-------------------")

print("Shape:", df.shape)
print("\nData types:")
print(df.dtypes)

print("\nStatistical summary:")
print(df["sales"].describe())

# ----------------------------------
# 2. Daily sales trend
# ----------------------------------

daily_sales = (
    df.groupby("date")["sales"].sum().reset_index()
)

plt.figure(figsize=(14, 5))

sns.lineplot(
    data=daily_sales,
    x="date",
    y="sales"
)

plt.title("Daily Total Sales Trend")
plt.xlabel("Date")
plt.ylabel("Units Sold")

plt.tight_layout()
plt.savefig(REPORT_DIR / "daily_sales_trend.png")
plt.close()

# ----------------------------------
# 3. Top 10 selling products
# ----------------------------------

product_sales = (
    df.groupby("item_id")["sales"]
    .sum().sort_values(ascending=False)
    .head(10).reset_index()
)
plt.figure(figsize=(12, 6))
sns.barplot(
    data=product_sales,
    x="sales",
    y="item_id"
)
plt.title("Top 10 Products by Total Sales")
plt.xlabel("Total Units Sold")
plt.ylabel("Product")

plt.tight_layout()
plt.savefig(REPORT_DIR / "top_products.png")
plt.close()

# ----------------------------------
# 4. Sales by weekday
# ----------------------------------

weekday_sales = (
    df.groupby("weekday")["sales"]
    .mean().reset_index()
)

weekday_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

weekday_sales["weekday"] = pd.Categorical(
    weekday_sales["weekday"],
    categories=weekday_order, ordered=True
)

weekday_sales = weekday_sales.sort_values("weekday")

plt.figure(figsize=(10, 5))

sns.barplot(
    data=weekday_sales,
    x="weekday",
    y="sales"
)

plt.title("Average Sales by Weekday")
plt.xlabel("Weekday")
plt.ylabel("Average Units Sold")
plt.xticks(rotation=30)

plt.tight_layout()
plt.savefig(REPORT_DIR / "weekday_sales.png")
plt.close()

# ----------------------------------
# 5. Zero-sales analysis
# ----------------------------------

zero_sales = (
    df.groupby("item_id")
    .apply(
        lambda x: (x["sales"] == 0).mean() * 100,
        include_groups=False
    )
    .sort_values(ascending=False)
    .head(10).reset_index(name="zero_sales_percentage")
)

plt.figure(figsize=(12, 6))
sns.barplot(
    data=zero_sales,
    x="zero_sales_percentage",
    y="item_id"
)

plt.title("Products with Highest Zero-Sales Percentage")
plt.xlabel("Zero-Sales Days (%)")
plt.ylabel("Product")

plt.tight_layout()
plt.savefig(REPORT_DIR / "zero_sales_analysis.png")
plt.close()

# ----------------------------------
# 6. Event vs non-event sales
# ----------------------------------

event_days = (
    df["event_name_1"].notna() | df["event_name_2"].notna()
)

df["event_status"] = event_days.map({
    True: "Event Day",
    False: "Normal Day"
})

event_sales = (
    df.groupby("event_status")["sales"]
    .mean().reset_index()
)

plt.figure(figsize=(8, 5))
sns.barplot(
    data = event_sales,
    x="event_status",
    y="sales"
)

plt.title("Average Sales: Event vs Normal Days")
plt.xlabel("Day Type")
plt.ylabel("Average Units Sold")

plt.tight_layout()
plt.savefig(REPORT_DIR / "event_sales.png")
plt.close()

# ----------------------------------
# 7. Print findings
# ----------------------------------

print("\nTOP 10 PRODUCTS")
print(product_sales)

print("\nWEEKDAY SALES")
print(weekday_sales)

print("\nZERO SALES ANALYSIS")
print(zero_sales)

print("\nEVENT SALES")
print(event_sales)

print("\nAll EDA charts saved in reports/")
