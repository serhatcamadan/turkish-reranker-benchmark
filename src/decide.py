"""Faz 6.3: README'deki karar kuralını uygular. Eşikler config.py'den gelir; sonuç görüldükten sonra değiştirilmez.

    python src/decide.py

Kural (karar seti msmarco, her reranker ayrı):
  DEĞER    : fark >= 0,03 ve aralığın alt sınırı > 0 ve ek süre (soru başına medyan) <= 500 ms
  DEĞMEZ   : ek süre > 500 ms veya aralığın üst sınırı < 0,03
  BELİRSİZ : diğer bütün durumlar
Kontrol seti (TQuAD) kararı değiştirmez:
  - taban nDCG@10 >= 0,95 ise "set ayırt etmiyor"
  - değilse ve aralığın tamamı sıfırın altındaysa "özgün Türkçe kontrol setinde doğrulanmadı"
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CONTROL_BASELINE_CEILING, MAX_EXTRA_MS, MIN_GAIN, RESULTS_DIR  # noqa: E402


def verdict(r) -> str:
    if r.gain >= MIN_GAIN and r.ci_low > 0 and r.median_ms <= MAX_EXTRA_MS:
        return "DEĞER"
    if r.median_ms > MAX_EXTRA_MS or r.ci_high < MIN_GAIN:
        return "DEĞMEZ"
    return "BELİRSİZ"


def control_note(r) -> str:
    if r.base_ndcg10 >= CONTROL_BASELINE_CEILING:
        return "set ayırt etmiyor"
    if r.ci_high < 0:
        return "özgün Türkçe kontrol setinde doğrulanmadı"
    return "kontrol seti ters yönde kanıt vermiyor"


def main():
    s = pd.read_csv(RESULTS_DIR / "summary.csv")
    main_set = s[s["set"] == "msmarco"].copy()
    ctrl = s[s["set"] == "tquad"].set_index("model")
    rows = []
    for r in main_set.itertuples():
        c = ctrl.loc[r.model]
        rows.append({
            "model": r.model, "karar": verdict(r),
            "msmarco_fark": r.gain, "msmarco_alt": r.ci_low, "msmarco_ust": r.ci_high, "msmarco_medyan_ms": r.median_ms,
            "kazanc_payi_0.03_uzerinden": r.gain - MIN_GAIN, "alt_sinir_payi_0_uzerinden": r.ci_low,
            "sure_payi_ms": MAX_EXTRA_MS - r.median_ms, "sure_en_kotu_soru_ms": r.max_ms,
            "tquad_taban": c.base_ndcg10, "tquad_fark": c.gain, "tquad_alt": c.ci_low, "tquad_ust": c.ci_high,
            "tquad_medyan_ms": c.median_ms, "tquad_notu": control_note(c),
        })
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS_DIR / "decision.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"Eşikler (config.py): fark >= {MIN_GAIN}, alt sınır > 0, süre <= {MAX_EXTRA_MS} ms\n")
    print(out[["model", "karar", "msmarco_fark", "msmarco_alt", "msmarco_ust", "msmarco_medyan_ms", "sure_en_kotu_soru_ms"]].round(4).to_string(index=False))
    print("\nKontrol (TQuAD):")
    print(out[["model", "tquad_taban", "tquad_fark", "tquad_alt", "tquad_ust", "tquad_medyan_ms", "tquad_notu"]].round(4).to_string(index=False))
    print("\nPaylar (eşiğe uzaklık):")
    print(out[["model", "kazanc_payi_0.03_uzerinden", "alt_sinir_payi_0_uzerinden", "sure_payi_ms"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
