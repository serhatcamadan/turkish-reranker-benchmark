"""Metrikler (ikili ilgi). Faz 4 de aynı fonksiyonları kullanır."""
import math


def ndcg_at_k(ranked_pids, relevant, k=10):
    """ranked_pids: sıralı pid listesi; relevant: doğru pid kümesi."""
    dcg = sum(1.0 / math.log2(i + 2) for i, p in enumerate(ranked_pids[:k]) if p in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal > 0 else 0.0


def recall_at_k(ranked_pids, relevant, k=50):
    return len(set(ranked_pids[:k]) & relevant) / len(relevant)


def oracle_ndcg_at_k(ranked_pids, relevant, k=10):
    """Adayları kusursuz sıralayan reranker'ın nDCG@k'si: adaylardaki doğrular başa gelir."""
    hits = [p for p in ranked_pids if p in relevant]
    rest = [p for p in ranked_pids if p not in relevant]
    return ndcg_at_k(hits + rest, relevant, k)
