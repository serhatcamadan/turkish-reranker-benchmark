"""Faz 6.1: reranker'ın taban sıralamasına göre en çok bozduğu soruları listeler (okumak için).

    python src/errors.py [set] [N]     varsayılan: msmarco 5

Bir soru için üç reranker'ın en kötü düşüşü ölçü alınır (taban nDCG@10 - reranker nDCG@10).
Çıktı: results/degraded_<set>.md  (soru, doğru pasaj, doğru pasajın taban/reranker sıraları, doğru pasajın önüne geçen ilk pasaj)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_DIR, RESULTS_DIR  # noqa: E402
from textutil import passage_text  # noqa: E402

MODELS = ["bge", "bge-tr", "jina"]


def main(sname="msmarco", n=5):
    res = pd.read_csv(RESULTS_DIR / "results.csv", dtype={"qid": str})
    scores = pd.read_csv(RESULTS_DIR / "full_scores.csv", dtype={"qid": str, "pid": str})
    cand = pd.read_parquet(DATA_DIR / "candidates.parquet")
    cand = cand[cand["set"] == sname]
    q = pd.read_parquet(DATA_DIR / sname / "queries.parquet").set_index("qid")["text"]
    c = pd.read_parquet(DATA_DIR / sname / "corpus.parquet").set_index("pid")
    gold = pd.read_parquet(DATA_DIR / sname / "qrels.parquet").groupby("qid")["pid"].apply(list).to_dict()

    nd = res[res["set"] == sname].pivot(index="qid", columns="model", values="ndcg10")
    drops = pd.DataFrame({m: nd["e5-taban"] - nd[m] for m in MODELS})
    drops["worst"] = drops.max(axis=1)
    drops["n_models_worse"] = (drops[MODELS] > 1e-12).sum(axis=1)
    top = drops[drops["worst"] > 1e-12].sort_values(["worst", "n_models_worse"], ascending=False)
    print(f"{sname}: soruyu bozan en az bir model: {len(top)} | üç modelin de bozduğu: {(top.n_models_worse == 3).sum()}")

    def show(pid):
        r = c.loc[pid]
        return passage_text(r["title"], r["text"])

    lines = [f"# En çok bozulan {n} soru: {sname}\n"]
    for qid in top.index[:n]:
        base_rank = cand[(cand.qid == qid)].set_index("pid")["rank"]
        lines.append(f"## qid {qid}: {q[qid]}\n")
        lines.append(f"nDCG@10 düşüşü: " + ", ".join(f"{m} {drops.at[qid, m]:+.3f}" for m in MODELS) + "\n")
        for g in gold[qid]:
            lines.append(f"**Etiketli doğru pasaj** (pid {g}, e5 sırası {base_rank.get(g, 'adayda yok')}, "
                         f"{len(show(g))} karakter): {show(g)[:700]}\n")
        for m in MODELS:
            s = scores[(scores.model == m) & (scores.qid == qid) & (scores["set"] == sname)].copy()
            s["rank0"] = s["pid"].map(base_rank)
            s = s.sort_values(["score", "rank0"], ascending=[False, True]).reset_index(drop=True)
            gr = [int(s.index[s.pid == g][0]) + 1 for g in gold[qid] if g in set(s.pid)]
            lines.append(f"- **{m}**: doğru pasaj sırası {gr}")
            for k in range(min(2, len(s))):
                p = s.at[k, "pid"]
                tag = "(doğru)" if p in gold[qid] else ""
                lines.append(f"  - {k + 1}. skor {s.at[k, 'score']:.2f} {tag}: {show(p)[:450]}")
        lines.append("")
    out = RESULTS_DIR / f"degraded_{sname}.md"
    out.write_text("\n".join(lines))
    print("yazıldı:", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "msmarco", int(sys.argv[2]) if len(sys.argv) > 2 else 5)
