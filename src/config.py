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
