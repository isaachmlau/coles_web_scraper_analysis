import time
import pandas as pd
import numpy as np
from rapidfuzz import fuzz, process
from tqdm import tqdm
from pathlib import Path

base_dir = Path(__file__).parent.parent

coles_file = base_dir / "data/raw/coles/coles_products_20260523_155346.csv"
off_file = base_dir / "data/processed/off_with_nutrients.csv"
ausnut_details_file = base_dir / "data/processed/ausnut_food_details.csv"
ausnut_nutrients_file = base_dir / "data/processed/ausnut_nutrient_profiles.csv"
output_file = base_dir / "data/processed/matched_dataset.csv"
comparison_file = base_dir / "data/processed/scorer_comparison.csv"
pairs_file = base_dir / "data/processed/benchmark_pairs.csv"

MATCH_THRESHOLD = 60
BENCHMARK_N = 200
RANDOM_SEED = 42

SCORERS = {
    "ratio": fuzz.ratio,
    "token_sort_ratio": fuzz.token_sort_ratio,
    "token_set_ratio": fuzz.token_set_ratio,
    "partial_ratio": fuzz.partial_ratio,
}

PRIMARY_SCORER = "token_sort_ratio"

OFF_NUTRIENT_COLS = [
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

AUSNUT_NUTRIENT_MAP = {
    "Energy with dietary fibre (kJ)": "energy-kj_100g",
    "Protein (g)": "proteins_100g",
    "Total fat (g)": "fat_100g",
    "Total saturated fat (g)": "saturated-fat_100g",
    "Available carbohydrate, without sugar alcohols (g)": "carbohydrates_100g",
    "Total sugars (g)": "sugars_100g",
    "Dietary fibre (g)": "fiber_100g",
    "Sodium (Na) (mg)": "sodium_100g",
    "Calcium (Ca) (mg)": "calcium_100g",
    "Iron (Fe) (mg)": "iron_100g",
}


def normalise(text):
    if pd.isna(text):
        return ""
    return str(text).lower().strip()


def confidence_label(score):
    if score >= 85:
        return "high"
    if score >= 70:
        return "medium"
    if score >= 60:
        return "low"
    return "none"


def fuzzy_match_one(query, choices, scorer):
    if not query:
        return None, 0
    results = process.extract(query, choices, scorer=scorer, limit=5)
    if not results:
        return None, 0
    best = max(results, key=lambda x: x[1])
    return best[2], best[1]


def build_coles_base(row):
    return {
        "coles_id": row["id"],
        "coles_name": row["name"],
        "coles_brand": row["brand"],
        "coles_size": row["size"],
        "coles_category": row["category"],
        "coles_subcategory": row["subcategory"],
        "price_now": row["price_now"],
        "price_was": row["price_was"],
        "unit_price": row["unit_price"],
        "on_special": row["on_special"],
    }


print("Loading Coles...")
coles = pd.read_csv(coles_file)
coles["name_norm"] = coles["name"].apply(normalise)
print(f"{len(coles):,} products")

print("Loading OFF...")
off_raw = pd.read_csv(off_file, low_memory=False)
off_cols = ["product_name", "brands", "quantity"] + OFF_NUTRIENT_COLS
off = off_raw[[c for c in off_cols if c in off_raw.columns]].copy()
off["name_norm"] = off["product_name"].apply(normalise)
off_names = off["name_norm"].tolist()
print(f"{len(off):,} products")

print("Loading AUSNUT...")
ausnut_details = pd.read_csv(ausnut_details_file)
ausnut_nutrients = pd.read_csv(ausnut_nutrients_file)
ausnut_details["name_norm"] = ausnut_details["Food name"].apply(normalise)
ausnut_names = ausnut_details["name_norm"].tolist()
nutrient_lookup = ausnut_nutrients.set_index("Survey ID").to_dict("index")
print(f"{len(ausnut_details):,} foods")

# Join check
details_ids = set(ausnut_details["Survey ID"].dropna().astype(int))
profiles_ids = set(nutrient_lookup.keys())
missing = details_ids - profiles_ids
if missing:
    print(
        f"WARNING: {len(missing):,} Survey IDs in food details missing from nutrient profiles"
    )
else:
    print(f"Join check passed, all {len(details_ids):,} Survey IDs matched")


print(f"Running scorer benchmark ({BENCHMARK_N} pairs)")
sample = coles.sample(
    n=min(BENCHMARK_N, len(coles)), random_state=RANDOM_SEED
).reset_index(drop=True)

comparison_rows = []
pair_rows = []

for label, scorer in SCORERS.items():
    scores = []
    matched_names = []
    matched_brands = []
    t_start = time.perf_counter()

    for _, row in sample.iterrows():
        idx, score = fuzzy_match_one(row["name_norm"], off_names, scorer)
        scores.append(score)
        matched_names.append(off.iloc[idx]["product_name"] if idx is not None else "")
        matched_brands.append(off.iloc[idx]["brands"] if idx is not None else "")

    elapsed = time.perf_counter() - t_start
    scores = np.array(scores)

    n_accepted = int((scores >= MATCH_THRESHOLD).sum())
    n_high = int((scores >= 85).sum())
    precision = round(n_high / n_accepted, 3) if n_accepted > 0 else 0.0

    comparison_rows.append(
        {
            "scorer": label,
            "mean_score": round(float(scores.mean()), 2),
            "median_score": round(float(np.median(scores)), 2),
            "n_accepted": n_accepted,
            "n_high_conf": n_high,
            "precision_proxy": precision,
            "runtime_seconds": round(elapsed, 2),
        }
    )

    print(
        f"{label:<22} mean={scores.mean():.1f}  accepted={n_accepted}/{BENCHMARK_N}  "
        f"precision_proxy={precision:.3f}  time={elapsed:.2f}s"
    )

    # Save matched pairs for the primary scorer only
    if label == PRIMARY_SCORER:
        for i, row in sample.iterrows():
            pair_rows.append(
                {
                    "pair_id": i,
                    "coles_name": row["name"],
                    "coles_brand": row["brand"],
                    "coles_category": row["category"],
                    "matched_name": matched_names[i],
                    "matched_brand": matched_brands[i],
                    "match_score": round(scores[i], 1),
                    "correct": "",  # fill in manually with Y/N
                }
            )

comparison_df = pd.DataFrame(comparison_rows)
comparison_df.to_csv(comparison_file, index=False)
print(f"Scorer comparison saved to {comparison_file}")

pairs_df = pd.DataFrame(pair_rows)
pairs_df.to_csv(pairs_file, index=False)
print(
    f"Benchmark pairs saved to {pairs_file} — open in Excel and fill 'correct' column"
)

print(f"Running full matching with {PRIMARY_SCORER}")
scorer_fn = SCORERS[PRIMARY_SCORER]
results = []

for _, row in tqdm(coles.iterrows(), total=len(coles), desc="Matching", unit="product"):
    base = build_coles_base(row)

    # OFF
    idx, score = fuzzy_match_one(row["name_norm"], off_names, scorer_fn)

    if score >= MATCH_THRESHOLD:
        base.update(
            {
                "match_score": round(score, 1),
                "match_track": "off",
                "match_confidence": confidence_label(score),
                "matched_name": off.iloc[idx]["product_name"],
                "matched_brand": (
                    off.iloc[idx]["brands"] if "brands" in off.columns else ""
                ),
            }
        )
        for col in OFF_NUTRIENT_COLS:
            base[col] = off.iloc[idx].get(col, None)

    else:
        # Fallback to AUSNUT
        ausnut_idx, ausnut_score = fuzzy_match_one(
            row["name_norm"], ausnut_names, scorer_fn
        )

        if ausnut_idx is not None and ausnut_score >= MATCH_THRESHOLD:
            survey_id = ausnut_details.iloc[ausnut_idx].get("Survey ID")
            nutrient_row = nutrient_lookup.get(survey_id, {})

            base.update(
                {
                    "match_score": round(ausnut_score, 1),
                    "match_track": "ausnut",
                    "match_confidence": confidence_label(ausnut_score),
                    "matched_name": ausnut_details.iloc[ausnut_idx]["Food name"],
                    "matched_brand": "",
                }
            )
            for ausnut_col, unified_col in AUSNUT_NUTRIENT_MAP.items():
                base[unified_col] = nutrient_row.get(ausnut_col, None)
            for col in OFF_NUTRIENT_COLS:
                if col not in base:
                    base[col] = None
        else:
            # No match in either database
            base.update(
                {
                    "match_score": round(
                        max(score, ausnut_score if ausnut_idx else 0), 1
                    ),
                    "match_track": "none",
                    "match_confidence": "none",
                    "matched_name": "",
                    "matched_brand": "",
                }
            )
            for col in OFF_NUTRIENT_COLS:
                base[col] = None

    results.append(base)

matched_df = pd.DataFrame(results)
matched_df.to_csv(output_file, index=False)

total = len(matched_df)
n_high = (matched_df["match_confidence"] == "high").sum()
n_medium = (matched_df["match_confidence"] == "medium").sum()
n_low = (matched_df["match_confidence"] == "low").sum()
n_none = (matched_df["match_confidence"] == "none").sum()
n_off = (matched_df["match_track"] == "off").sum()
n_ausnut = (matched_df["match_track"] == "ausnut").sum()

print(f"Matching complete:")
print(f"Total: {total:,}")
print(f"High: {n_high:,} ({100*n_high/total:.1f}%)")
print(f"Medium: {n_medium:,} ({100*n_medium/total:.1f}%)")
print(f"Low: {n_low:,} ({100*n_low/total:.1f}%)")
print(f"No match: {n_none:,} ({100*n_none/total:.1f}%)")
print(f"OFF track: {n_off:,}, AUSNUT track: {n_ausnut:,}")
print(f"Saved to {output_file}")
