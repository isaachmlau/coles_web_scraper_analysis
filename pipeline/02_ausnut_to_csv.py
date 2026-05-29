import pandas as pd
from pathlib import Path

raw_dir = Path("data/raw/ausnut")
processed_dir = Path("data/processed")
processed_dir.mkdir(parents=True, exist_ok=True)

ausnut_files = [
    {
        "xlsx": "AUSNUT 2023 - Food details.xlsx",
        "csv": "ausnut_food_details.csv",
        "skiprows": [0, 1, 3],
    },
    {
        "xlsx": "AUSNUT 2023 - Food nutrient profiles.xlsx",
        "csv": "ausnut_nutrient_profiles.csv",
        "skiprows": [0, 1],
    },
]

for f in ausnut_files:
    src = raw_dir / f["xlsx"]
    if not src.exists():
        print(f"MISSING: {f['xlsx']}, skipping")
        continue
    sheet = pd.ExcelFile(src).sheet_names[-1]
    df = pd.read_excel(src, sheet_name=sheet, skiprows=f["skiprows"])
    df = df.dropna(how="all")
    if "Survey ID" in df.columns:
        df = df[df["Survey ID"].notna()]
        df["Survey ID"] = df["Survey ID"].astype(int)
    dest = processed_dir / f["csv"]
    df.to_csv(dest, index=False)
    print(f"Saved {dest}: total {len(df)} rows")
