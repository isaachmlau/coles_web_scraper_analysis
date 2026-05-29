import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path
from itertools import combinations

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


def dunn_test(df, col, grades):
    print(f"Dunn test (Bonferroni): {col}")
    pairs = list(combinations(grades, 2))
    n_comparisons = len(pairs)
    rows = []
    for g1, g2 in pairs:
        x1 = df[df["nutriscore_combined"] == g1][col].dropna().values
        x2 = df[df["nutriscore_combined"] == g2][col].dropna().values
        if len(x1) == 0 or len(x2) == 0:
            continue
        stat, p = stats.mannwhitneyu(x1, x2, alternative="two-sided")
        p_adj = min(p * n_comparisons, 1.0)
        rows.append(
            {
                "pair": f"{g1.upper()} vs {g2.upper()}",
                "p_raw": round(p, 6),
                "p_bonferroni": round(p_adj, 6),
                "significant": p_adj < 0.05,
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))


for col in ["price_now", "unit_price", "price_per_100kcal"]:
    dunn_test(df_ns, col, valid_grades)

print("Effect size (eta-squared)")
print("eta^2 < 0.01 = negligible, 0.01-0.06 = small, 0.06-0.14 = medium, >0.14 = large")
for col in ["price_now", "unit_price", "price_per_100kcal"]:
    groups = [
        df_ns[df_ns["nutriscore_combined"] == g][col].dropna().values
        for g in valid_grades
    ]
    groups = [g for g in groups if len(g) > 0]
    h, p = stats.kruskal(*groups)
    n = sum(len(g) for g in groups)
    k = len(groups)
    eta2 = (h - k + 1) / (n - k)
    print(f"{col}: H={h:.4f}, eta^2 ={eta2:.4f}")

print("Spearman correlation: grade vs price metrics")
grade_map = {"a": 1, "b": 2, "c": 3, "d": 4, "e": 5}
df_ns["grade_numeric"] = df_ns["nutriscore_combined"].map(grade_map)
for col in ["price_now", "unit_price", "price_per_100kcal"]:
    subset = df_ns[["grade_numeric", col]].dropna()
    r, p = stats.spearmanr(subset["grade_numeric"], subset[col])
    sig = "significant" if p < 0.05 else "not significant"
    print(f"{col}: r={r:.4f}, p={p:.6f} ({sig})")
