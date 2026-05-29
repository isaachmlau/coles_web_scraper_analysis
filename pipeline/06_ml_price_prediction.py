import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from xgboost import XGBRegressor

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
df = df.dropna(subset=["unit_price"]).copy()

q99 = df["unit_price"].quantile(0.99)
df = df[df["unit_price"] <= q99].copy()
print(f"Products after cleaning unit_price: {len(df):,}")

NUTRIENT_FEATURES = [
    "energy-kj_100g",
    "fat_100g",
    "saturated-fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "fiber_100g",
    "proteins_100g",
    "sodium_100g",
]

df["nova_group"] = pd.to_numeric(df["nova_group"], errors="coerce")

le_ns = LabelEncoder()
le_cat = LabelEncoder()
df["nutriscore_encoded"] = le_ns.fit_transform(
    df["nutriscore_combined"].fillna("unknown").astype(str)
)
df["category_encoded"] = le_cat.fit_transform(df["coles_category"].astype(str))

FEATURES = NUTRIENT_FEATURES + ["nutriscore_encoded", "nova_group", "category_encoded"]

X = df[FEATURES].copy()
y = df["unit_price"].copy()

imputer = SimpleImputer(strategy="median")
X = pd.DataFrame(imputer.fit_transform(X), columns=FEATURES)

print(f"Sample size: {len(X):,}")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train: {len(X_train):,}  Test: {len(X_test):,}")

models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
    "Ridge Regression": Ridge(alpha=1.0),
    "XGBoost": XGBRegressor(n_estimators=100, random_state=42, verbosity=0),
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    r2 = round(r2_score(y_test, y_pred), 4)
    mae = round(mean_absolute_error(y_test, y_pred), 4)
    results.append({"model": name, "r2": r2, "mae": mae})
    print(f"{name}: R²={r2}, MAE={mae}")

print("Feature importance (Random Forest):")
fi_rf = (
    pd.DataFrame(
        {
            "feature": FEATURES,
            "importance": models["Random Forest"].feature_importances_,
        }
    )
    .sort_values("importance", ascending=False)
    .round(4)
)
print(fi_rf.to_string(index=False))

rf_full = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_full.fit(X, y)
df["unit_price_predicted"] = rf_full.predict(X)
df["residual"] = df["unit_price"] - df["unit_price_predicted"]

df_ns = df[df["nutriscore_combined"].isin(valid_grades)].copy()

print("Residual analysis by NutriScore grade")
print("Positive = more expensive than predicted, Negative = cheaper than predicted")
residuals = (
    df_ns.groupby("nutriscore_combined")["residual"]
    .agg(n="count", mean="mean", median="median", std="std")
    .reindex(valid_grades)
    .round(2)
)
print(residuals.to_string())

print("Residual analysis by category and NutriScore grade")
cat_residuals = (
    df_ns.groupby(["coles_category", "nutriscore_combined"])["residual"]
    .agg(n="count", median="median")
    .reset_index()
)
cat_residuals = cat_residuals[cat_residuals["n"] >= 10]
pivot = (
    cat_residuals.pivot(
        index="coles_category", columns="nutriscore_combined", values="median"
    )
    .reindex(columns=valid_grades)
    .round(2)
)
print(pivot.to_string())
