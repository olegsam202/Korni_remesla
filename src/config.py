import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
CATALOG_PATH = BASE_DIR / "catalog.json"

with open(CATALOG_PATH, "r", encoding="utf-8") as file:
    catalog = json.load(file)

config = catalog["config"]
materials = config["materials"]
recommender = config["recommender"]

MAX_GROUP_SIZE = materials["max_group_size"]
ROUNDING_PRECISION = materials["rounding_precision"]
NAME_CORRECTIONS = materials["name_corrections"]
AGE_WEIGHT = recommender["age_weight"]
DURATION_WEIGHT = recommender["duration_weight"]
TOOLS_WEIGHT = recommender["tools_weight"]
