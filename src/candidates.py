"""Faz 2: multilingual-e5-base ile tam (kosinüs) arama, ilk 50 aday, tavan ve taban.

Çıktı: data/candidates.parquet (set, qid, rank, pid, score) -- bir kez yazılır, SONRA DEĞİŞMEZ.
Dosya varsa script durur, üzerine yazmaz. Faz 3 bu dosyayı herkese aynı aday listesi olarak kullanır.

Kullanım:  python src/candidates.py
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_DIR, EMBEDDER, MAX_LENGTH, RESULTS_DIR, SEED, TOP_K  # noqa: E402
from metrics import ndcg_at_k, oracle_ndcg_at_k, recall_at_k  # noqa: E402

SETS = ["msmarco", "tquad"]
OUT = DATA_DIR / "candidates.parquet"
ENCODE_BATCH = 32


def passage_text(title: str, text: str) -> str:
    """Modellere giden pasaj metni. Başlık varsa öne eklenir. Faz 3 reranker'ları da AYNI metni almalı."""
    title = (title or "").strip()
    return f"{title}. {text}" if title else text


def main():
    if OUT.exists():
        sys.exit(f"{OUT} zaten var ve değişmez. Silmeden yeniden üretme.")
    torch.manual_seed(SEED)
    device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model = SentenceTransformer(EMBEDDER, device=device)
    model.max_seq_length = MAX_LENGTH
    print("cihaz:", device, "| model:", EMBEDDER)

    rows, report = [], {}
    for name in SETS:
        d = DATA_DIR / name
        q = pd.read_parquet(d / "queries.parquet")
        c = pd.read_parquet(d / "corpus.parquet")
        r = pd.read_parquet(d / "qrels.parquet")
        rel = r.groupby("qid")["pid"].apply(set).to_dict()

        q_emb = model.encode(["query: " + t for t in q["text"]], batch_size=ENCODE_BATCH,
                             normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        p_texts = ["passage: " + passage_text(t, x) for t, x in zip(c["title"], c["text"])]
        p_emb = model.encode(p_texts, batch_size=ENCODE_BATCH, normalize_embeddings=True,
                             convert_to_numpy=True, show_progress_bar=True)
        sims = q_emb.astype(np.float32) @ p_emb.astype(np.float32).T  # tam arama, kosinüs (normalize)
        pids = c["pid"].to_numpy()

        nd, rc, orc = [], [], []
        for i, qid in enumerate(q["qid"]):
            order = np.argsort(-sims[i], kind="stable")[:TOP_K]
            ranked = pids[order].tolist()
            for rank, j in enumerate(order, start=1):
                rows.append((name, qid, rank, pids[j], float(sims[i, j])))
            nd.append(ndcg_at_k(ranked, rel[qid], 10))
            rc.append(recall_at_k(ranked, rel[qid], TOP_K))
            orc.append(oracle_ndcg_at_k(ranked, rel[qid], 10))
        per_q = pd.DataFrame({"set": name, "qid": q["qid"], "ndcg10_base": nd, "recall50": rc, "ndcg10_oracle": orc})
        RESULTS_DIR.mkdir(exist_ok=True)
        per_q.to_csv(RESULTS_DIR / f"baseline_{name}.csv", index=False)
        report[name] = {"n_questions": len(q), "recall@50 (tavan)": round(float(np.mean(rc)), 4),
                        "nDCG@10 taban": round(float(np.mean(nd)), 4),
                        "nDCG@10 oracle": round(float(np.mean(orc)), 4),
                        "bosluk (oracle - taban)": round(float(np.mean(orc) - np.mean(nd)), 4)}

    cand = pd.DataFrame(rows, columns=["set", "qid", "rank", "pid", "score"])
    cand.to_parquet(OUT, index=False)
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    meta = {"embedder": EMBEDDER, "device": device, "top_k": TOP_K, "max_length": MAX_LENGTH,
            "sha256": sha, "rows": len(cand), "report": report}
    (RESULTS_DIR / "candidates_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
