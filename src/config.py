"""Shared paths and constants. Every threshold of the project lives here."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DOWNLOADS = ROOT / "data" / "downloads"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "reports" / "results"
FIGURES = ROOT / "reports" / "figures"
AUDIT = ROOT / "audit"

SEED = 42

# Phase 2: cleaning
MAX_CALORIES = 5000
MAX_MINUTES = 7 * 24 * 60      # one week
Z_LIMIT = 3.0
K_CORE = 5
AUDIT_SIZE = 80

# Phase 4: ingredient vocabulary
MIN_DF = 5
SVD_COMPONENTS = 100

# Data split
TEST_SIZE = 0.2
N_FOLDS = 5

# Food.com nutrition: calories are in kcal, the other six columns are % Daily Value.
PDV = ["fat_pdv", "sugar_pdv", "sodium_pdv", "protein_pdv", "satfat_pdv", "carbs_pdv"]
# FDA Daily Values used before the 2016 label update (2000 kcal diet), in grams.
DAILY_VALUE = {"fat_pdv": 65.0, "satfat_pdv": 20.0, "carbs_pdv": 300.0,
               "protein_pdv": 50.0, "sodium_pdv": 2.4}

NUMERIC = ["calories", *PDV, "minutes", "n_steps", "n_ingredients"]

for d in (RAW, DOWNLOADS, PROCESSED, RESULTS, FIGURES, AUDIT):
    d.mkdir(parents=True, exist_ok=True)
