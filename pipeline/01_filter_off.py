import pandas as pd
from pathlib import Path
from tqdm import tqdm

input_path = Path("data/raw/openfoods/en.openfoodfacts.org.products.csv")
output_path = Path("data/processed/off_with_nutrients.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

cols = [
    "code",
    "product_name",
    "brands",
    "countries_en",
    "quantity",
    "energy-kj_100g",
    "energy-kcal_100g",
    "fat_100g",
    "saturated-fat_100g",
    "carbohydrates_100g",
    "sugars_100g",
    "fiber_100g",
    "proteins_100g",
    "sodium_100g",
    "calcium_100g",
    "iron_100g",
    "nutriscore_grade",
    "nova_group",
    "ingredients_text",
]

chunks = []
chunk_iter = pd.read_csv(
    input_path, sep="\t", usecols=cols, low_memory=False, chunksize=100_000
)
for chunk in tqdm(chunk_iter, desc="Reading OFF", unit="chunk"):
    chunks.append(chunk)

df = pd.concat(chunks, ignore_index=True)
print(f"Total rows loaded: {len(df)}")

# Filter: keep rows that have at least energy and protein values.
mask = df["energy-kj_100g"].notna() & df["proteins_100g"].notna()
df = df[mask].copy()
df = df.dropna(subset=["product_name"])
df = df.drop_duplicates(subset=["code"], keep="first")
print(f"Rows after cleaning: {len(df)}")

coverage_cols = [
    "energy-kj_100g",
    "proteins_100g",
    "fat_100g",
    "sodium_100g",
    "fiber_100g",
    "nutriscore_grade",
    "nova_group",
]
print("Column coverage in filtered dataset:")
for col in coverage_cols:
    percentage = round(100 * df[col].notna().mean(), 1)
    print(f"{col}: {percentage}%")

df.to_csv(output_path, index=False)
size_mb = round(output_path.stat().st_size / 1024 / 1024)
print(f"Saved {len(df)} rows to {output_path} ({size_mb} MB)")
