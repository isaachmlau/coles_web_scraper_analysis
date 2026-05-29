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
    elif unit in ["100mg"]:
        return price * 1000
    else:
        return np.nan


df_all = pd.read_csv(input_file, low_memory=False)

print("RQ2: NUTRITIONAL COMPLETENESS BY CONFIDENCE TIER")
rows = []
for tier in ["high", "medium", "low", "none"]:
    sub = df_all[df_all["match_confidence"] == tier]
    rows.append(
        {
            "tier": tier,
            "n": len(sub),
            "pct_has_energy": round(100 * sub["energy-kj_100g"].notna().mean(), 1),
            "pct_has_nutriscore_off": round(
                100
                * sub["nutriscore_grade"]
                .str.lower()
                .str.strip()
                .isin(valid_grades)
                .mean(),
                1,
            ),
            "pct_has_nutriscore_combined": round(
                100 * sub["nutriscore_combined"].isin(valid_grades).mean(), 1
            ),
            "pct_has_protein": round(100 * sub["proteins_100g"].notna().mean(), 1),
            "pct_has_fiber": round(100 * sub["fiber_100g"].notna().mean(), 1),
        }
    )

rq2 = pd.DataFrame(rows)
print(rq2.to_string(index=False))

df = df_all[df_all["match_confidence"] == "high"].copy()
print(f"High confidence products: {len(df):,}")

df["unit_price"] = df["unit_price"].apply(parse_unit_price)
print(f"Missing unit_price after cleaning: {df['unit_price'].isna().sum()}")

print("NutriScore combined value counts:")
print(
    df["nutriscore_combined"].fillna("(blank)").value_counts(dropna=False).to_string()
)

df_ns = df[df["nutriscore_combined"].isin(valid_grades)].copy()
print(f"Dropped {len(df) - len(df_ns):,} rows with null/unknown NutriScore")
print(f"Remaining for analysis: {len(df_ns):,}")

df_ns["price_was"] = pd.to_numeric(df_ns["price_was"], errors="coerce")
df_discount = df_ns[df_ns["on_special"] == True].dropna(subset=["price_was"]).copy()
df_discount["discount_depth"] = df_discount["price_was"] - df_discount["price_now"]
print(
    f"On special but missing price_was (skipped): {df_ns['on_special'].sum() - len(df_discount)}"
)

p99 = df_ns["unit_price"].quantile(0.99)
df_ns["unit_price"] = df_ns["unit_price"].clip(upper=p99)
print(f"Winsorised unit_price at 99th percentile: ${p99:.2f}/100g")
print(f"Products capped: {(df_ns['unit_price'] >= p99).sum()}")

rows = []
for g in valid_grades:
    grp = df_ns[df_ns["nutriscore_combined"] == g]
    grp_disc = df_discount[df_discount["nutriscore_combined"] == g]
    rows.append(
        {
            "nutriscore": g.upper(),
            "n": len(grp),
            "pct": round(100 * len(grp) / len(df_ns), 1),
            "mean_price": round(grp["price_now"].mean(), 2),
            "median_price": round(grp["price_now"].median(), 2),
            "mean_unit_price": round(grp["unit_price"].mean(), 2),
            "median_unit_price": round(grp["unit_price"].median(), 2),
            "pct_on_special": round(100 * grp["on_special"].sum() / len(grp), 1),
            "mean_discount": (
                round(grp_disc["discount_depth"].mean(), 2)
                if len(grp_disc) > 0
                else None
            ),
            "n_discount": len(grp_disc),
        }
    )

summary = pd.DataFrame(rows)
print("SUMMARY TABLE")
print(summary.to_string(index=False))

cat_ns = (
    df_ns.groupby(["coles_category", "nutriscore_combined"])
    .size()
    .unstack(fill_value=0)
    .reindex(columns=valid_grades)
)

for col in ["price_now", "unit_price"]:
    groups = [
        df_ns[df_ns["nutriscore_combined"] == g][col].dropna().values
        for g in valid_grades
    ]
    groups = [g for g in groups if len(g) > 0]
    stat, p = stats.kruskal(*groups)
    print(f"Kruskal-Wallis ({col}): H={stat:.4f}, p={p:.6f}")
