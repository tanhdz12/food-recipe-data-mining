"""Phase 0. Download the public datasets (about 235 MB compressed). Existing files are kept."""
import shutil
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")
from src.config import DOWNLOADS, RAW

KAGGLE = "https://www.kaggle.com/api/v1/datasets/download"
FOODCOM = f"{KAGGLE}/shuyangli94/food-com-recipes-and-user-interactions?fileName="
SOURCES = {
    "RAW_recipes.csv.zip": FOODCOM + "RAW_recipes.csv",
    "RAW_interactions.csv.zip": FOODCOM + "RAW_interactions.csv",
    "full_format_recipes.json.zip": f"{KAGGLE}/hugodarwood/epirecipes?fileName=full_format_recipes.json",
    "usda_sr_legacy.zip": "https://fdc.nal.usda.gov/fdc-datasets/"
                          "FoodData_Central_sr_legacy_food_csv_2018-04.zip",
}
# Extract only the files the project uses.
WANTED = {"RAW_recipes.csv", "RAW_interactions.csv", "full_format_recipes.json",
          "food.csv", "food_nutrient.csv", "nutrient.csv"}


def fetch(item):
    name, url = item
    target = DOWNLOADS / name
    if not target.exists():
        part = target.with_suffix(".part")
        req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        part.replace(target)
    with zipfile.ZipFile(target) as z:
        for info in z.infolist():
            base = Path(info.filename).name
            out = RAW / base
            if base in WANTED and not (out.exists() and out.stat().st_size == info.file_size):
                with z.open(info) as src, open(out, "wb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
    return f"{name}: {target.stat().st_size / 1e6:.1f} MB"


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        for line in pool.map(fetch, SOURCES.items()):
            print(line)
    for name in sorted(WANTED):
        print(f"  {name}: {(RAW / name).stat().st_size / 1e6:.1f} MB")
