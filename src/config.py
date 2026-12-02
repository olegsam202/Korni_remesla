import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
CATALOG_PATH = BASE_DIR / "catalog.json"

with open(CATALOG_PATH, "r", encoding="utf-8") as file:
    catalog = json.load(file)

config = catalog["config"]
materials = config["materials"]
recommender = config["recommender"]
verifier = config["verifier"]

MAX_GROUP_SIZE = materials["max_group_size"]
ROUNDING_PRECISION = materials["rounding_precision"]
NAME_CORRECTIONS = materials["name_corrections"]
AGE_WEIGHT = recommender["age_weight"]
DURATION_WEIGHT = recommender["duration_weight"]
TOOLS_WEIGHT = recommender["tools_weight"]
WORD_ALIASES = verifier["word_aliases"]
STOP_WORDS = set(verifier["stop_words"])
DOMAIN_KEYWORDS = set(verifier["domain_keywords"])
MIN_RELEVANCE = recommender["min_relevance"]
SAFETY_RULES = verifier["safety_rules"]
PROHIBITION_MARKERS = verifier["prohibition_markers"]
KNOWN_TOOLS = verifier["known_tools"]
QUANTITY_MARKERS = verifier["quantity_markers"]
MIN_COVERAGE = materials["min_coverage"]
CONFIDENCE_CONFIG = verifier["confidence"]