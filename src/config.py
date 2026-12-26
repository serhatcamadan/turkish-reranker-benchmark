"""Tek yerden ayarlar. README'deki 'Ölçüm koşulları' tablosuyla aynı kalmalı."""
from pathlib import Path

SEED = 42

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

# Modeller
EMBEDDER = "intfloat/multilingual-e5-base"
RERANKERS = {
    "bge": "BAAI/bge-reranker-v2-m3",
    "bge-tr": "seroe/bge-reranker-v2-m3-turkish-triplet",
    "jina": "jinaai/jina-reranker-v2-base-multilingual",
}

# Model sürümleri (commit sha). jina trust_remote_code çalıştırdığı için sabitlemek şart.
# Faz 3 denemesinde kullanılanlarla aynı; e5 için sha, adaylar üretildiği gün (2026-12-26) deponun başıdır.
REVISIONS = {
    "bge": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
    "bge-tr": "5dbea7efe856e2e48f1bd4b7533d3053cd58d60e",
    "jina": "9cfeff2df7d40d1b78e75e5e9cebec92a99813c9",
    "e5": "d128750597153bb5987e10b1c3493a34e5a4502a",
}

# Veri
MAIN_DATASET = "trmteb/msmarco-tr"  # test split; mini set seed ile kurulur (src/data.py)
MAIN_N_QUESTIONS = 200
MAIN_CORPUS_SIZE = 10_000
CONTROL_DATASET = "trmteb/tquad"

# Ölçüm koşulları (tüm modellerde aynı)
TOP_K = 50
BATCH_SIZE = 50
DTYPE = "float16"
MAX_LENGTH = 512

# Karar kuralı eşikleri (sonuç görüldükten sonra değiştirilmez)
MIN_GAIN = 0.03
MAX_EXTRA_MS = 500
BOOTSTRAP_SAMPLES = 10_000
CI_LEVEL = 0.95
CONTROL_BASELINE_CEILING = 0.95
