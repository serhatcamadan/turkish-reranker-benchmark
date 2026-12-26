"""Faz 4 (analiz kısmı): puanlardan results.csv üretir ve Kapı 4'ü denetler. CPU'da çalışır.

results.csv: set, qid, model, ndcg10, ek_ms   (model: e5-taban, bge, bge-tr, jina)
  - e5-taban: Faz 2'deki aday sırası, ek_ms = 0.
  - reranker: adaylar skora göre azalan sıralanır; eşitlikte Faz 2 sırası korunur. ek_ms = soru başına süre.

Kullanım:  python src/make_results.py [full|smoke]
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_DIR, RERANKERS, RESULTS_DIR  # noqa: E402
from metrics import ndcg_at_k  # noqa: E402

BASE = "e5-taban"


def main(prefix="full"):
    cand = pd.read_parquet(DATA_DIR / "candidates.parquet")
    scores = pd.read_csv(RESULTS_DIR / f"{prefix}_scores.csv", dtype={"qid": str, "pid": str})
    times = pd.read_csv(RESULTS_DIR / f"{prefix}_times.csv", dtype={"qid": str})
    qrels = {}
    for name in cand["set"].unique():
        r = pd.read_parquet(DATA_DIR / name / "qrels.parquet")
        for qid, g in r.groupby("qid"):
            qrels[(name, qid)] = set(g["pid"])

    questions = scores[["set", "qid"]].drop_duplicates()
    rank = cand.set_index(["set", "qid", "pid"])["rank"]
    rows = []
    for name, qid in questions.itertuples(index=False):
        rel = qrels[(name, qid)]
        c = cand[(cand["set"] == name) & (cand["qid"] == qid)].sort_values("rank")
        rows.append((name, qid, BASE, ndcg_at_k(c["pid"].tolist(), rel, 10), 0.0))
    for (model, name, qid), g in scores.groupby(["model", "set", "qid"]):
        g = g.assign(r0=[rank[(name, qid, p)] for p in g["pid"]]).sort_values(["score", "r0"], ascending=[False, True])
        ms = times[(times["model"] == model) & (times["set"] == name) & (times["qid"] == qid)]["ms"]
        assert len(ms) == 1, (model, name, qid, len(ms))
        rows.append((name, qid, model, ndcg_at_k(g["pid"].tolist(), qrels[(name, qid)], 10), float(ms.iloc[0])))
    res = pd.DataFrame(rows, columns=["set", "qid", "model", "ndcg10", "ek_ms"])
    res = res.sort_values(["set", "qid", "model"]).reset_index(drop=True)
    out = RESULTS_DIR / ("results.csv" if prefix == "full" else f"{prefix}_results.csv")
    res.to_csv(out, index=False)

    n_q = len(questions)
    expected = n_q * (len(RERANKERS) + 1)
    print(f"Kapı 4 | satır: {len(res)} (beklenen {expected}) | boş değer: {int(res.isna().sum().sum())}"
          f" | (set,soru) başına model sayısı: {sorted(res.groupby(['set', 'qid']).size().unique())}")
    ok = len(res) == expected and res.isna().sum().sum() == 0 and set(res.groupby(["set", "qid"]).size()) == {4}
    print("KAPI 4:", "GEÇTİ" if ok else "KALDI")
    print(f"yazıldı: {out}")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1] if len(sys.argv) > 1 else "full") else 1)
