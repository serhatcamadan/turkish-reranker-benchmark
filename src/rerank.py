"""Faz 3: üç reranker için ortak arayüz ve deneme hattı.

Ortak arayüz: Reranker.score(query, passages) -> 50 skor.
  - Aynı tokenizer yolu, aynı batch (soru başına 50 çift tek batch), aynı dtype, aynı max_length.
  - dtype: cuda'da fp16 (config.DTYPE); cuda yoksa fp32 (yalnızca duman testi için; süre kararında kullanılmaz).
  - Süre: tokenization + ileri geçiş + (cuda'da) senkronizasyon. Her modelde ilk soruyla ısınma yapılır, sayılmaz.

Kullanım:
  python src/rerank.py --trial                 # 10 soru (msmarco 7 + TQuAD 3), 3 model -> results/trial_*.csv
  python src/rerank.py --trial --n 2 --models bge   # duman testi
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (BATCH_SIZE, DATA_DIR, MAX_LENGTH, RERANKERS, RESULTS_DIR,  # noqa: E402
                    REVISIONS, SEED, TOP_K)
from textutil import passage_text  # noqa: E402

TRIAL_SPLIT = {"msmarco": 7, "tquad": 3}  # 200:100 oranına yakın, toplam 10 soru


def get_device():
    return "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")


class Reranker:
    def __init__(self, key: str):
        self.key = key
        self.device = get_device()
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        name = RERANKERS[key]
        trust = key == "jina"  # jina kendi kodunu çalıştırır
        rev = REVISIONS[key]
        self.tok = AutoTokenizer.from_pretrained(name, trust_remote_code=trust, revision=rev)
        # dtype yükleme argümanı olarak verilmez: jina'nın kendi config kodu torch_dtype'ı metin bekler
        # ve yeni transformers sürümüyle çöker. Üç modelde de aynı yol: yükle, sonra çevir.
        self.model = AutoModelForSequenceClassification.from_pretrained(
            name, trust_remote_code=trust, revision=rev).to(device=self.device, dtype=self.dtype).eval()

    def _sync(self):
        if self.device == "cuda":
            torch.cuda.synchronize()
        elif self.device == "mps":
            torch.mps.synchronize()

    @torch.inference_mode()
    def score(self, query: str, passages: list[str]) -> list[float]:
        assert len(passages) <= BATCH_SIZE
        enc = self.tok([query] * len(passages), passages, padding=True, truncation=True,
                       max_length=MAX_LENGTH, return_tensors="pt").to(self.device)
        logits = self.model(**enc).logits
        return logits.float().view(-1).cpu().tolist()

    def timed_score(self, query, passages):
        self._sync()
        t0 = time.perf_counter()
        s = self.score(query, passages)
        self._sync()
        return s, (time.perf_counter() - t0) * 1000.0

    def close(self):
        del self.model
        gc.collect()
        if self.device == "cuda":
            torch.cuda.empty_cache()


def load_inputs(split_counts: dict[str, int]):
    """Her set için (qid, sorgu, [50 pasaj metni], [pid'ler]) -- Faz 2'deki donmuş adaylardan."""
    cand = pd.read_parquet(DATA_DIR / "candidates.parquet")
    rng = np.random.default_rng(SEED)
    items = []
    for name, n in split_counts.items():
        q = pd.read_parquet(DATA_DIR / name / "queries.parquet").set_index("qid")["text"]
        c = pd.read_parquet(DATA_DIR / name / "corpus.parquet").set_index("pid")
        qids = sorted(q.index)
        chosen = sorted(rng.choice(qids, size=n, replace=False)) if n < len(qids) else qids
        sub = cand[cand["set"] == name]
        for qid in chosen:
            rows = sub[sub["qid"] == qid].sort_values("rank")
            assert len(rows) == TOP_K
            pids = rows["pid"].tolist()
            texts = [passage_text(c.at[p, "title"], c.at[p, "text"]) for p in pids]
            items.append((name, qid, q.at[qid], texts, pids))
    return items


def run(models, split_counts, out_prefix):
    items = load_inputs(split_counts)
    score_rows, time_rows = [], []
    for key in models:
        t_load = time.perf_counter()
        rr = Reranker(key)
        print(f"[{key}] yüklendi ({time.perf_counter() - t_load:.1f} s) | cihaz={rr.device} dtype={rr.dtype}")
        rr.score(items[0][2], items[0][3])  # ısınma, sayılmaz
        for name, qid, qtext, texts, pids in items:
            s, ms = rr.timed_score(qtext, texts)
            time_rows.append((key, name, qid, ms))
            score_rows += [(key, name, qid, p, float(v)) for p, v in zip(pids, s)]
        ms_all = [t[3] for t in time_rows if t[0] == key]
        print(f"[{key}] {len(ms_all)} soru | medyan {np.median(ms_all):.0f} ms | toplam {sum(ms_all)/1000:.1f} s")
        rr.close()
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(score_rows, columns=["model", "set", "qid", "pid", "score"]).to_csv(f"{out_prefix}_scores.csv", index=False)
    t = pd.DataFrame(time_rows, columns=["model", "set", "qid", "ms"])
    t.to_csv(f"{out_prefix}_times.csv", index=False)
    return t


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--models", nargs="+", default=list(RERANKERS))
    a = ap.parse_args()
    assert a.trial, "Tam ölçüm Faz 4'te yazılacak."
    split = TRIAL_SPLIT if a.n == 10 else {"msmarco": a.n}
    t = run(a.models, split, str(RESULTS_DIR / ("trial" if a.n == 10 else "smoke")))
    total = t["ms"].sum() / 1000
    print(json.dumps({"deneme_toplam_sn": round(total, 1), "tam_tahmin_dk (x30)": round(total * 30 / 60, 1)}))
