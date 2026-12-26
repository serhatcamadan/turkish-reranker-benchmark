"""Faz 5: eşli fark, eşli bootstrap aralığı, ince ayar etkisi ve tek grafik. Tek komut:

    python src/analyze.py

Girdi : results/results.csv  (set, qid, model, ndcg10, ek_ms)
Çıktı : results/summary.csv          her set x reranker: ortalama fark, %95 aralık, süre, iyileşen/bozulan soru sayısı
        results/finetune_effect.csv  Türkçe BGE - BGE farkı ve aralığı (her set ayrı)
        results/gain_vs_latency.png  yatay: ek gecikme, dikey: nDCG artışı + aralık

Karar kuralı BURADA uygulanmaz (Faz 6). Setler birleştirilmez.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BOOTSTRAP_SAMPLES, CI_LEVEL, MAX_EXTRA_MS, MIN_GAIN, RESULTS_DIR, SEED  # noqa: E402

BASE = "e5-taban"
RERANKERS = ["bge", "bge-tr", "jina"]
LABELS = {"bge": "bge", "bge-tr": "bge-tr", "jina": "jina"}  # kısa etiket; açıklama grafik altında
SETS = {"msmarco": "msmarco (karar seti, 200 soru)", "tquad": "TQuAD (kontrol, 100 soru)"}

# Kategorik palet, ilk üç slot (dataviz referans paleti; üçlü için tüm çiftlerde doğrulanmış)
COLORS = {"bge": "#257de0", "bge-tr": "#f47230", "jina": "#00b894"}
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def boot_ci(per_q: np.ndarray, idx: np.ndarray):
    """per_q: (n,) soru başına fark. idx: (B, n) ortak yeniden örnekleme indeksleri (eşli)."""
    means = per_q[idx].mean(axis=1)
    lo, hi = np.quantile(means, [(1 - CI_LEVEL) / 2, 1 - (1 - CI_LEVEL) / 2])
    return float(lo), float(hi)


def analyze(res: pd.DataFrame):
    rng = np.random.default_rng(SEED)
    summary, finetune = [], []
    for sname in SETS:
        d = res[res["set"] == sname]
        nd = d.pivot(index="qid", columns="model", values="ndcg10").sort_index()
        ms = d.pivot(index="qid", columns="model", values="ek_ms").sort_index()
        n = len(nd)
        idx = rng.integers(0, n, size=(BOOTSTRAP_SAMPLES, n))  # aynı soru örneği tüm modeller için
        for m in RERANKERS:
            diff = (nd[m] - nd[BASE]).to_numpy()
            lo, hi = boot_ci(diff, idx)
            summary.append({
                "set": sname, "model": m, "n": n,
                "base_ndcg10": nd[BASE].mean(), "model_ndcg10": nd[m].mean(),
                "gain": diff.mean(), "ci_low": lo, "ci_high": hi,
                "median_ms": ms[m].median(), "mean_ms": ms[m].mean(), "p95_ms": ms[m].quantile(0.95), "max_ms": ms[m].max(),
                "n_better": int((diff > 1e-12).sum()), "n_worse": int((diff < -1e-12).sum()),
                "n_same": int((np.abs(diff) <= 1e-12).sum()),
            })
        diff = (nd["bge-tr"] - nd["bge"]).to_numpy()
        lo, hi = boot_ci(diff, idx)
        finetune.append({"set": sname, "n": n, "diff_bgetr_minus_bge": diff.mean(), "ci_low": lo, "ci_high": hi,
                         "n_better": int((diff > 1e-12).sum()), "n_worse": int((diff < -1e-12).sum()),
                         "n_same": int((np.abs(diff) <= 1e-12).sum())})
    return pd.DataFrame(summary), pd.DataFrame(finetune)


def plot(summary: pd.DataFrame, out: Path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=200, facecolor=SURFACE)
    ax.set_facecolor(SURFACE)
    ymax = summary["ci_high"].max()
    xmax = max(summary["median_ms"].max() * 1.12, MAX_EXTRA_MS * 1.15)
    ax.set_xlim(0, xmax)
    ax.set_ylim(min(-0.012, summary["ci_low"].min() - 0.008), ymax + 0.03)

    ax.grid(True, color=GRID, linewidth=0.7, linestyle="-")
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)

    # referans çizgileri (karar kuralının eşikleri)
    ax.axhline(0, color="#b8b8b8", linewidth=1.0)
    ax.axhline(MIN_GAIN, color=INK2, linewidth=0.9)
    ax.axvline(MAX_EXTRA_MS, color=INK2, linewidth=0.9)
    ax.text(MAX_EXTRA_MS - xmax * 0.008, MIN_GAIN + 0.0012, f"kazanç eşiği {MIN_GAIN:.2f}".replace(".", ","), ha="right", va="bottom", fontsize=8.5, color=INK2)
    ax.text(MAX_EXTRA_MS + xmax * 0.006, ax.get_ylim()[1] - 0.001, f"{MAX_EXTRA_MS} ms sınırı", ha="left", va="top", fontsize=8.5, color=INK2)

    dodge = {"bge": -0.011, "bge-tr": 0.011, "jina": 0.0}  # üst üste binmeyi önlemek için x'te kaydırma (eksen oranı)
    label_ha = {"bge": "right", "bge-tr": "left", "jina": "center"}  # etiket çubuğun üst ucunun üstünde
    for _, r in summary.iterrows():
        m, filled = r["model"], r["set"] == "msmarco"
        x = r["median_ms"] + dodge[m] * xmax
        c = COLORS[m]
        ax.errorbar(x, r["gain"], yerr=[[r["gain"] - r["ci_low"]], [r["ci_high"] - r["gain"]]], fmt="none",
                    ecolor=c, elinewidth=1.8, capsize=3.5, capthick=1.5, zorder=3)
        ax.scatter([x], [r["gain"]], s=75, marker="o" if filled else "D", facecolor=c if filled else SURFACE,
                   edgecolor=c, linewidth=2.0 if not filled else 1.0, zorder=4)
        ax.annotate(LABELS[m], (x, r["ci_high"]), xytext=(0, 5), textcoords="offset points",
                    ha=label_ha[m], va="bottom", fontsize=9.5, color=INK)

    ax.set_xlabel("Ek gecikme: soru başına 50 adayı sıralama süresi, medyan (ms, Colab T4)", fontsize=10)
    ax.set_ylabel("nDCG@10 artışı (reranker − e5 taban)", fontsize=10)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))

    handles = [
        plt.Line2D([], [], marker="o", color="none", markerfacecolor=INK2, markeredgecolor=INK2, markersize=8, label=SETS["msmarco"]),
        plt.Line2D([], [], marker="D", color="none", markerfacecolor=SURFACE, markeredgecolor=INK2, markeredgewidth=2, markersize=7, label=SETS["tquad"]),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=9, labelcolor=INK)

    fig.text(0.07, 0.965, "Reranker'ın nDCG kazancı ve ek gecikmesi", fontsize=14, fontweight="bold", color=INK, ha="left", va="top")
    n_boot = f"{BOOTSTRAP_SAMPLES:,}".replace(",", ".")
    fig.text(0.07, 0.925, f"Nokta: ortalama fark. Çubuk: %{int(CI_LEVEL * 100)} eşli bootstrap aralığı ({n_boot} örnek, soru düzeyinde).",
             fontsize=9, color=INK2, ha="left", va="top")
    fig.text(0.07, 0.045, "bge = bge-reranker-v2-m3, bge-tr = bge'nin Türkçe ince ayarlısı, jina = jina-reranker-v2. Taban: multilingual-e5-base, reranker'sız.",
             fontsize=8, color=INK2, ha="left", va="bottom")
    fig.text(0.07, 0.015, "Üst üste binen noktalar okunabilirlik için x'te yaklaşık ±%1 kaydırıldı. Setler birleştirilmedi.",
             fontsize=8, color=INK2, ha="left", va="bottom")
    fig.subplots_adjust(left=0.09, right=0.97, top=0.87, bottom=0.16)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def main():
    res = pd.read_csv(RESULTS_DIR / "results.csv", dtype={"qid": str})
    assert len(res) == 1200 and res.isna().sum().sum() == 0, "results.csv Kapı 4'ü geçmiyor"
    summary, finetune = analyze(res)
    summary.to_csv(RESULTS_DIR / "summary.csv", index=False)
    finetune.to_csv(RESULTS_DIR / "finetune_effect.csv", index=False)
    plot(summary, RESULTS_DIR / "gain_vs_latency.png")
    pd.set_option("display.width", 200)
    print(summary.round(4).to_string(index=False))
    print("\nİnce ayar etkisi (bge-tr - bge):")
    print(finetune.round(4).to_string(index=False))
    print("\nyazıldı: summary.csv, finetune_effect.csv, gain_vs_latency.png")


if __name__ == "__main__":
    main()
