import requests
import csv
import re
import time
import random
from datetime import datetime
from pathlib import Path

categories = [
    "dairy-eggs-fridge",
    "bakery",
    "chips-chocolates-snacks",
    "drinks",
    "pantry",
    "dietary-world-foods",
    "frozen",
    "deli",
    "meat-seafood",
    "fruit-vegetables",
]

headers = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/141.0.0.0 Safari/537.36",
    "Accept-Language": "en-AU,en;q=0.9",
    "Accept": "*/*",
}


def get_build_id():
    # grab unique build ID from homepage
    print("Fetching build ID...")
    r = requests.get("https://www.coles.com.au/", headers=headers, timeout=15)
    match = re.search(r'"buildId"\s*:\s*"([^"]+)"', r.text)
    if match:
        build_id = match.group(1)
        print(f"Build ID: {build_id}")
        return build_id
    raise RuntimeError(f"Could not find build ID. Response was:\n{r.text[:500]}")


def name_to_slug(name):
    # "Smith's Chips!" to "smiths-chips"
    name = name.lower()
    clean = ""
    for char in name:
        if char.isalnum() or char == " " or char == "-":
            clean += char
    clean = clean.strip()
    clean = clean.replace(" ", "-")
    return clean


def scrape_category(slug, build_id):
    products = []
    page_num = 1

    while True:
        url = f"https://www.coles.com.au/_next/data/{build_id}/en/browse/{slug}.json?slug={slug}&page={page_num}"
        r = requests.get(url, headers=headers, timeout=15)

        if r.status_code == 404:
            print(f"  404 on '{slug}', skipping")
            break

        # grab new build ID if new session initiated
        if r.status_code == 500:
            print(f"500 on page {page_num}, fetching new build ID")
            build_id = get_build_id()
            time.sleep(2)
            continue

        data = r.json()
        search = data.get("pageProps", {}).get("searchResults", {})
        raw_results = search.get("results", [])

        if page_num == 1:
            print(f"[{slug}] total reported by API: {search.get('noOfResults', '?')}")

        # filter products only
        page_products = []
        for p in raw_results:
            if p.get("_type") != "PRODUCT":
                continue

            pid = p.get("id")
            name = p.get("name")
            if not pid or not name:
                continue

            pricing = p.get("pricing") or {}
            unit = pricing.get("unit") or {}
            heir = (p.get("onlineHeirs") or [{}])[0]

            page_products.append(
                {
                    "id": pid,
                    "name": name,
                    "brand": p.get("brand", ""),
                    "size": p.get("size", ""),
                    "url": f"https://www.coles.com.au/product/{name_to_slug(name)}-{pid}",
                    "category": slug,
                    "subcategory": heir.get("category", ""),
                    "price_now": pricing.get("now") or None,
                    "price_was": pricing.get("was") or None,
                    "unit_price": pricing.get("comparable", ""),
                    "unit_of_measure": unit.get("ofMeasureUnits", ""),
                    "on_special": bool(pricing.get("onlineSpecial")),
                    "scraped_date": datetime.now().strftime("%Y-%m-%d"),
                }
            )

        if not page_products:
            print(f"[{slug}] page {page_num}: no more products, moving on")
            break

        products.extend(page_products)
        print(
            f"[{slug}] page {page_num}: +{len(page_products)} ({len(products)} total)"
        )
        page_num += 1
        time.sleep(random.uniform(0.8, 1.5))

    return products, build_id


def scrape_all(build_id):
    all_products = []

    for slug in categories:
        print(f"Category: {slug}")
        products, build_id = scrape_category(slug, build_id)
        all_products.extend(products)
        print(f"Done: {len(products)} products")
        time.sleep(random.uniform(2, 3))

    # if appear in 1+ category, keep only the first one
    seen_ids = set()
    unique_products = []
    for p in all_products:
        if p["id"] not in seen_ids:
            seen_ids.add(p["id"])
            unique_products.append(p)

    print(f"Total unique products: {len(unique_products)}")
    return unique_products


def save_csv(products, filename):
    fields = [
        "id",
        "name",
        "brand",
        "size",
        "url",
        "category",
        "subcategory",
        "price_now",
        "price_was",
        "unit_price",
        "unit_of_measure",
        "on_special",
    ]
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for p in products:
            writer.writerow({k: p.get(k, "") for k in fields})
    print(f"Saved to {filename}")


def main():
    build_id = get_build_id()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    products = scrape_all(build_id)

    output_path = (
        Path(__file__).parent.parent
        / "data"
        / "raw"
        / "coles"
        / f"coles_products_{timestamp}.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_csv(products, output_path)


if __name__ == "__main__":
    main()
