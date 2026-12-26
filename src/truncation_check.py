"""Faz 6/7: TQuAD'da bozulan soruların etiketli pasajı 512 token sınırına sığıyor mu? (bge tokenizer)

    python src/truncation_check.py     (transformers gerektirir; çıktı results/tquad_degraded_tokens.csv)
"""
import sys
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA_DIR, MAX_LENGTH, RERANKERS, RESULTS_DIR, REVISIONS  # noqa: E402
from textutil import passage_text  # noqa: E402

MODELS = ["bge", "bge-tr", "jina"]


def main(sname="tquad"):
    tok = AutoTokenizer.from_pretrained(RERANKERS["bge"], revision=REVISIONS["bge"])
    res = pd.read_csv(RESULTS_DIR / "results.csv", dtype={"qid": str})
    nd = res[res["set"] == sname].pivot(index="qid", columns="model", values="ndcg10")
    drops = pd.DataFrame({m: nd["e5-taban"] - nd[m] for m in MODELS})
    bad = drops[(drops > 1e-12).any(axis=1)]
    q = pd.read_parquet(DATA_DIR / sname / "queries.parquet").set_index("qid")["text"]
    c = pd.read_parquet(DATA_DIR / sname / "corpus.parquet").set_index("pid")
    gold = pd.read_parquet(DATA_DIR / sname / "qrels.parquet").set_index("qid")["pid"]
    rows = []
    for qid in bad.index:
        pid = gold[qid]
        t = passage_text(c.at[pid, "title"], c.at[pid, "text"])
        n = len(tok(q[qid], t)["input_ids"])
        rows.append({"qid": qid, "worst_drop": bad.loc[qid].max(), "gold_pair_tokens": n,
                     "truncated_at_512": n > MAX_LENGTH, "query": q[qid]})
    out = pd.DataFrame(rows).sort_values("worst_drop", ascending=False)
    out.to_csv(RESULTS_DIR / f"{sname}_degraded_tokens.csv", index=False)
    print(f"{sname}: bozulan {len(out)} soru, etiketli çifti {MAX_LENGTH} token'ı aşan: {int(out.truncated_at_512.sum())}")


def token_summary():
    """Her set için 50'şer adaylı tüm (soru, pasaj) çiftlerinin token uzunluğu özeti -> results/token_lengths_summary.csv"""
    tok = AutoTokenizer.from_pretrained(RERANKERS["bge"], revision=REVISIONS["bge"])
    cand = pd.read_parquet(DATA_DIR / "candidates.parquet")
    rows = []
    for sname in ("msmarco", "tquad"):
        q = pd.read_parquet(DATA_DIR / sname / "queries.parquet").set_index("qid")["text"]
        c = pd.read_parquet(DATA_DIR / sname / "corpus.parquet").set_index("pid")
        txt = {p: passage_text(c.at[p, "title"], c.at[p, "text"]) for p in c.index}
        cs = cand[cand["set"] == sname]
        lens = [len(tok(q[a], txt[b])["input_ids"]) for a, b in zip(cs["qid"], cs["pid"])]
        s = pd.Series(lens)
        rows.append({"set": sname, "n_pairs": len(s), "max_tokens": int(s.max()), "median_tokens": float(s.median()),
                     "n_over_limit": int((s > MAX_LENGTH).sum()), "pct_over_limit": float(100 * (s > MAX_LENGTH).mean())})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "token_lengths_summary.csv", index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
    token_summary()
