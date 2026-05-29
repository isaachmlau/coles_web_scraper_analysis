import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path

base_dir = Path(__file__).parent.parent
input_file = base_dir / "data/processed/matched_dataset_with_nutriscore.csv"

valid_grades = ["a", "b", "c", "d", "e"]


def parse_unit_price(val):
    if pd.isna(val) or val == "":
        return np.nan
    val = str(val).strip()
    if "/" not in val:
        return np.nan
    parts = val.split("/")
    num = ""
    for ch in parts[0]:
        if ch.isdigit() or ch == ".":
            num += ch
    if not num or num == ".":
        return np.nan
    price = float(num)
    unit = parts[1].strip().lower()
    if unit in ["100g", "100ml"]:
        return price
    elif unit in ["1kg", "1l"]:
        return price * 0.1
    elif unit in ["10g", "10ml"]:
        return price * 10
    else:
        return np.nan


df = pd.read_csv(input_file, low_memory=False)
df = df[df["match_confidence"] == "high"].copy()
df["unit_price"] = df["unit_price"].apply(parse_unit_price)
df["energy-kcal_100g"] = pd.to_numeric(df["energy-kcal_100g"], errors="coerce")
df["nova_group"] = pd.to_numeric(df["nova_group"], errors="coerce")

df_ns = df[df["nutriscore_combined"].isin(valid_grades)].copy()
df_ns["price_per_100kcal"] = (
    df_ns["unit_price"] / df_ns["energy-kcal_100g"].replace(0, np.nan)
) * 100
print(f"Missing price_per_100kcal: {df_ns['price_per_100kcal'].isna().sum()}")

print("1. Category composition per grade")
comp = (
    pd.crosstab(
        df_ns["nutriscore_combined"], df_ns["coles_category"], normalize="index"
    )
    * 100
)
comp = comp.reindex(valid_grades).round(1)
print(comp.to_string())

print("2. NutriScore by category")
ns_by_cat = (
    pd.crosstab(
        df_ns["coles_category"], df_ns["nutriscore_combined"], normalize="index"
    )
    * 100
)
ns_by_cat = ns_by_cat.reindex(columns=valid_grades).round(1)
print(ns_by_cat.to_string())

print("3. Mean price within category by grade")
price_within = (
    df_ns.groupby(["coles_category", "nutriscore_combined"])["price_now"]
    .agg(n="count", mean="mean")
    .reset_index()
)
price_within = price_within[price_within["n"] >= 10]
price_within["mean"] = price_within["mean"].round(2)
pivot = price_within.pivot(
    index="coles_category", columns="nutriscore_combined", values="mean"
)
pivot = pivot.reindex(columns=valid_grades)
print(pivot.to_string())

print("4. Price per 100kcal by NutriScore")
kcal_by_ns = (
    df_ns.dropna(subset=["price_per_100kcal"])
    .groupby("nutriscore_combined")["price_per_100kcal"]
    .agg(n="count", mean="mean", median="median")
    .reindex(valid_grades)
    .round(3)
)
print(kcal_by_ns.to_string())

print("5. Price per 100kcal by NOVA group")
valid_nova = [1, 2, 3, 4]
df_nova = df_ns[df_ns["nova_group"].isin(valid_nova)].dropna(
    subset=["price_per_100kcal"]
)
kcal_by_nova = (
    df_nova.groupby("nova_group")["price_per_100kcal"]
    .agg(n="count", mean="mean", median="median")
    .reindex(valid_nova)
    .round(3)
)
print(kcal_by_nova.to_string())

print("6. NOVA distribution")
df_nova_all = df[df["nova_group"].isin(valid_nova)].copy()
nova_dist = df_nova_all["nova_group"].value_counts().reindex(valid_nova).reset_index()
nova_dist.columns = ["nova_group", "count"]
nova_dist["pct"] = (nova_dist["count"] / nova_dist["count"].sum() * 100).round(1)
print(nova_dist.to_string(index=False))

nova_by_ns = (
    df_ns[df_ns["nova_group"].isin(valid_nova)]
    .groupby(["nutriscore_combined", "nova_group"])
    .size()
    .unstack(fill_value=0)
    .reindex(valid_grades)
)
print("NOVA by NutriScore:")
print(nova_by_ns.to_string())

print("7. Kruskal-Wallis tests")
for col in ["price_now", "unit_price", "price_per_100kcal"]:
    groups = [
        df_ns[df_ns["nutriscore_combined"] == g][col].dropna().values
        for g in valid_grades
    ]
    groups = [g for g in groups if len(g) > 0]
    stat, p = stats.kruskal(*groups)
    sig = "significant" if p < 0.05 else "not significant"
    print(f"{col}: H={stat:.4f}, p={p:.6f} ({sig})")
