Please follow the README to run all the code:
git clone <repo-url>
cd coles-scraper-git
uv sync

Download the Open Food Facts database from https://world.openfoodfacts.org/data
and place `en.openfoodfacts.org.products.csv` in the `data/raw/` folder before running.

Then to run the individual files, run `uv run <file_name>.py`
