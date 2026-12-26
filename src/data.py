"""Faz 1: veri yükleme ve ortak şema.

Ortak şema (her set için data/<set>/ altında 3 parquet):
  queries.parquet : qid, text
  corpus.parquet  : pid, title, text
  qrels.parquet   : qid, pid, score      <- doğru pasaj etiketleri (Faz 4 recall@50'yi buradan hesaplar)
Ek olarak data/<set>/VERSION.json: kaynak depo, commit sha, seçim bilgisi.

Kullanım:  python src/data.py tquad | msmarco
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (CONTROL_DATASET, DATA_DIR, MAIN_CORPUS_SIZE, MAIN_DATASET,  # noqa: E402
                    MAIN_N_QUESTIONS, SEED)

N_QUESTIONS = {"tquad": 100, "msmarco": MAIN_N_QUESTIONS}


def _read(repo: str, path: str) -> pd.DataFrame:
    return pd.read_parquet(hf_hub_download(repo, path, repo_type="dataset"))


def _save(name: str, queries, corpus, qrels, meta: dict) -> None:
    out = DATA_DIR / name
    out.mkdir(parents=True, exist_ok=True)
    queries.to_parquet(out / "queries.parquet", index=False)
    corpus.to_parquet(out / "corpus.parquet", index=False)
    qrels.to_parquet(out / "qrels.parquet", index=False)
    (out / "VERSION.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))


def _normalize(queries, corpus, qrels):
    queries = queries.rename(columns={"_id": "qid"})[["qid", "text"]].astype({"qid": str})
    if "title" not in corpus:
        corpus["title"] = ""
    corpus = corpus.rename(columns={"_id": "pid"})[["pid", "title", "text"]].astype({"pid": str})
    qrels = qrels.rename(columns={"query-id": "qid", "corpus-id": "pid"})[["qid", "pid", "score"]]
    qrels = qrels.astype({"qid": str, "pid": str})
    return queries, corpus, qrels


def load_tquad():
    """trmteb/tquad: 892 soru, 275 pasaj; sabit seed ile 100 soru."""
    repo = CONTROL_DATASET
    q = _read(repo, "queries/queries-00000-of-00001.parquet")
    c = _read(repo, "corpus/corpus-00000-of-00001.parquet")
    r = _read(repo, "data/test-00000-of-00001.parquet")
    q, c, r = _normalize(q, c, r)
    total = len(q)
    rng = np.random.default_rng(SEED)
    chosen = sorted(rng.choice(q["qid"].to_numpy(), size=N_QUESTIONS["tquad"], replace=False))
    q = q[q["qid"].isin(chosen)].reset_index(drop=True)
    r = r[r["qid"].isin(chosen)].reset_index(drop=True)
    meta = {"repo": repo, "sha": HfApi().dataset_info(repo).sha, "seed": SEED,
            "selected": f"{len(q)} of {total} questions", "corpus_size": len(c)}
    return q, c, r, meta


def load_msmarco():
    """trmteb/msmarco-tr test split'inden mini set: 200 soru, 10.000 pasaj (seed 42).

    Havuz = seçilen soruların doğru pasajları + kalan yeri dolduran rastgele dağıtıcılar.
    """
    repo = MAIN_DATASET
    q = _read(repo, "queries/queries-00000-of-00001.parquet")
    c = _read(repo, "corpus/corpus-00000-of-00001.parquet")
    r = _read(repo, "data/test-00000-of-00001.parquet")
    q, c, r = _normalize(q, c, r)
    r = r[r["score"] > 0]
    c = c.drop_duplicates("pid")  # tek yinelenen id var, metinler aynı
    # Depo kusuru: etiketlerin ~%40'ı korpusta olmayan pasajı gösteriyor. Bu soruları ele.
    in_pool = r["pid"].isin(set(c["pid"]))
    unresolvable = set(r.loc[~in_pool, "qid"])
    r = r[~r["qid"].isin(unresolvable)]
    n_dropped = len(unresolvable)
    rng = np.random.default_rng(SEED)
    eligible = sorted(set(r["qid"]) & set(q["qid"]))
    chosen = set(rng.choice(np.array(eligible), size=MAIN_N_QUESTIONS, replace=False))
    q = q[q["qid"].isin(chosen)].reset_index(drop=True)
    r = r[r["qid"].isin(chosen)].reset_index(drop=True)
    gold = set(r["pid"])
    others = np.array(sorted(set(c["pid"]) - gold))
    fill = rng.choice(others, size=MAIN_CORPUS_SIZE - len(gold), replace=False)
    keep = gold | set(fill)
    c = c[c["pid"].isin(keep)].sort_values("pid").reset_index(drop=True)
    meta = {"repo": repo, "sha": HfApi().dataset_info(repo).sha, "seed": SEED, "split": "test",
            "selected": f"{len(q)} of {len(eligible)} eligible questions",
            "corpus_size": len(c), "gold_passages": len(gold), "distractors": len(fill),
            "translation_source": "parsak/msmarco-tr (machine translation)",
            "note": f"{n_dropped} test questions dropped before sampling: a gold passage id is missing "
                    "from the repo's corpus (about 40% of qrels point to absent passages)"}
    return q, c, r, meta


if __name__ == "__main__":
    name = sys.argv[1]
    q, c, r, meta = {"tquad": load_tquad, "msmarco": load_msmarco}[name]()
    _save(name, q, c, r, meta)
    print(name, "queries", len(q), "corpus", len(c), "qrels", len(r))
    print(json.dumps(meta, indent=2, ensure_ascii=False))
