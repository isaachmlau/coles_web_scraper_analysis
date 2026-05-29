# prerequisite: pip install playwright; playwright install chromium

from playwright.sync_api import sync_playwright
import time
import csv
from datetime import datetime

# Demo category
category_url = "https://www.coles.com.au/browse/chips-chocolates-snacks"


def get_product_urls(page):
    all_urls = set()
    page_num = 1

    while True:
        url = f"{category_url}?page={page_num}"
        print(f"Visiting: {url}")
        page.goto(url, wait_until="domcontentloaded", timeout=30000)
        time.sleep(2)

        # Scroll down once to see if on correct page or not
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        time.sleep(1.5)

        # Grab product links from this page
        links = page.locator("a[href*='/product/']").all()
        new_urls = set()
        for link in links:
            href = link.get_attribute("href")
            if href:
                new_urls.add("https://www.coles.com.au" + href)

        if not new_urls:
            print(f"Blank Page Detected, press enter to continue")
            input()
            print(f"Stopping. No products found on page {page_num}")
            break

        # check if page is new page
        before = len(all_urls)
        all_urls.update(new_urls)
        after = len(all_urls)

        print(f"Page {page_num}: +{after - before} new URLs ({after} total)")
        page_num += 1
        time.sleep(2)

    return list(all_urls)


def extract_product_data(page, url, index):
    print(f"[{index}] Scraping: {url}")
    page.goto(url, wait_until="domcontentloaded", timeout=20000)
    time.sleep(1.5)

    # Scroll down a bit so the nutrition panel loads
    page.evaluate("window.scrollTo(0, 600)")
    time.sleep(1)

    # Product
    try:
        name = page.locator("h1").first.inner_text(timeout=3000).strip()
    except:
        name = ""

    # Price
    try:
        price = page.locator("span.price_value").first.inner_text(timeout=3000).strip()
    except:
        price = ""

    # Nutritional Info
    # Click Nutritional Information button to expand it
    try:
        nutrition_btn = page.get_by_text("Nutritional Information", exact=False)
        nutrition_btn.first.click()
        time.sleep(1.5)  # wait for the panel to expand
        print("Clicked nutrition panel")
    except:
        print("No nutrition button found")
    nutrition = {}
    try:
        rows = page.locator("tr.coles-targeting-TableTableRowRowContainer").all()
        for row in rows:
            nutrient = row.locator("th div").first.inner_text().strip()
            cells = row.locator("td div").all()

            per_serving = cells[0].inner_text().strip() if len(cells) > 0 else ""
            per_100g = cells[1].inner_text().strip() if len(cells) > 1 else ""

            if nutrient:
                nutrition[nutrient] = {"per_serving": per_serving, "per_100g": per_100g}
    except:
        print("Could not extract nutrition data")

    print(
        f"name={name or 'EMPTY'}, price={price or 'EMPTY'}, nutrition_rows={len(nutrition)}"
    )
    return {
        "index": index,
        "url": url,
        "name": name,
        "price": price,
        "nutrition": str(nutrition),
    }


def main():
    results = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        page = browser.new_page()

        # Step 1: collect product URLs from the category page
        urls = get_product_urls(page)

        # Step 2: visit each product page and extract data
        for i, url in enumerate(urls, start=1):
            try:
                result = extract_product_data(page, url, i)
                print(result)
                results.append(result)
            except Exception as e:
                print(f"Error on product {i}: {e}")
                results.append({"index": i, "url": url, "name": "", "price": ""})

            # Small delay between requests
            time.sleep(2)

        browser.close()

    print(f"Scraped {len(results)} products total")


if __name__ == "__main__":
    main()
