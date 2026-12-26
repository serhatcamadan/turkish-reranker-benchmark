"""Hafif yardımcılar (ağır kütüphane içe aktarmaz)."""


def passage_text(title: str, text: str) -> str:
    """Modellere giden pasaj metni. Başlık varsa öne eklenir. Embedding ve üç reranker AYNI metni alır."""
    title = (title or "").strip()
    return f"{title}. {text}" if title else text
