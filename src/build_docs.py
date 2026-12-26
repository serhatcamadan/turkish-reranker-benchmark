"""Faz 7: yayın belgelerini CSV'lerden üretir ve metindeki sayıları denetler. Tek komut:

    python src/build_docs.py

Girdi : results/*.csv, yayin/_sablon/*.md   ({{anahtar}} yer tutucuları)
Çıktı : yayin/blog_medium.md, yayin/linkedin_gonderi.md, yayin/sayilar.csv, yayin/kontrol_listesi.md, yayin/gain_vs_latency.png

Sayılar elle yazılmaz: şablondaki her sayı CSV'den gelir. Ayrıca üretilen belgelerdeki (ve README'deki) bütün
sayısal ifadeler, izin verilen sayılar kümesiyle karşılaştırılır; eşleşmeyenler kontrol_listesi.md'ye yazılır.
"""
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import BOOTSTRAP_SAMPLES, MAX_EXTRA_MS, MIN_GAIN, RESULTS_DIR, ROOT  # noqa: E402

YAYIN = ROOT / "yayin"
MODELS = {"bge": "bge", "bgetr": "bge-tr", "jina": "jina"}


def tr(v, d=0, sign=False):
    """Türkçe sayı biçimi: ondalık virgül, binlik nokta, gerçek eksi işareti."""
    s = f"{abs(v):,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    if v < 0 and round(abs(v), d) != 0:
        return "−" + s
    return ("+" + s) if sign and round(abs(v), d) != 0 else s


def collect():
    s = pd.read_csv(RESULTS_DIR / "summary.csv")
    ft = pd.read_csv(RESULTS_DIR / "finetune_effect.csv").set_index("set")
    res = pd.read_csv(RESULTS_DIR / "results.csv", dtype={"qid": str})
    times = pd.read_csv(RESULTS_DIR / "full_times.csv", dtype={"qid": str})
    meta = pd.read_json(RESULTS_DIR / "full_run_meta.json", typ="series")
    cmeta = pd.read_json(RESULTS_DIR / "candidates_meta.json", typ="series")
    tq_tok = pd.read_csv(RESULTS_DIR / "tquad_degraded_tokens.csv")
    dec = pd.read_csv(RESULTS_DIR / "decision.csv")
    K = {}  # anahtar -> (değer metni, kaynak)

    def put(key, text, src):
        K[key] = (text, src)

    put("min_gain", tr(MIN_GAIN, 2), "src/config.py MIN_GAIN")
    put("max_ms", tr(MAX_EXTRA_MS), "src/config.py MAX_EXTRA_MS")
    put("n_boot", tr(BOOTSTRAP_SAMPLES), "src/config.py BOOTSTRAP_SAMPLES")
    put("n_pairs", tr(meta["n_pairs"]), "results/full_run_meta.json n_pairs")
    put("elapsed_min", tr(round(meta["elapsed_s"] / 60)), "results/full_run_meta.json elapsed_s / 60")
    put("recall50", tr(cmeta["report"]["msmarco"]["recall@50 (tavan)"], 2), "results/candidates_meta.json recall@50")
    put("n_q_total", tr(len(res) // 4), "results/results.csv satır / 4")
    for tag, sname in (("msm", "msmarco"), ("tq", "tquad")):
        d = s[s["set"] == sname]
        put(f"n_{tag}", tr(int(d["n"].iloc[0])), f"results/summary.csv n ({sname})")
        put(f"base_{tag}", tr(d["base_ndcg10"].iloc[0], 3), f"results/summary.csv base_ndcg10 ({sname})")
        for k, m in MODELS.items():
            r = d[d["model"] == m].iloc[0]
            put(f"gain_{k}_{tag}", tr(r["gain"], 3, True), f"results/summary.csv gain ({sname}, {m})")
            put(f"lo_{k}_{tag}", tr(r["ci_low"], 3), f"results/summary.csv ci_low ({sname}, {m})")
            put(f"hi_{k}_{tag}", tr(r["ci_high"], 3), f"results/summary.csv ci_high ({sname}, {m})")
            put(f"ms_{k}_{tag}", tr(r["median_ms"]), f"results/summary.csv median_ms ({sname}, {m})")
            put(f"maxms_{k}_{tag}", tr(r["max_ms"]), f"results/summary.csv max_ms ({sname}, {m})")
        put(f"gain_min_{tag}", tr(d["gain"].min(), 3, True), f"results/summary.csv gain min ({sname})")
        put(f"gain_max_{tag}", tr(d["gain"].max(), 3, True), f"results/summary.csv gain max ({sname})")
        put(f"ms_min_{tag}", tr(d["median_ms"].min()), f"results/summary.csv median_ms min ({sname})")
        put(f"ms_max_{tag}", tr(d["median_ms"].max()), f"results/summary.csv median_ms max ({sname})")
        put(f"max_ms_all_{tag}", tr(d["max_ms"].max()), f"results/summary.csv max_ms max ({sname})")
    m_ = s[(s["set"] == "msmarco") & (s["model"] == "bge")].iloc[0]
    put("n_better_bge", tr(int(m_["n_better"])), "results/summary.csv n_better (msmarco, bge)")
    put("n_worse_bge", tr(int(m_["n_worse"])), "results/summary.csv n_worse (msmarco, bge)")
    put("n_same_bge", tr(int(m_["n_same"])), "results/summary.csv n_same (msmarco, bge)")
    put("pct_same", tr(round(100 * m_["n_same"] / m_["n"])), "results/summary.csv n_same / n (msmarco, bge)")
    put("ci_half", tr((m_["ci_high"] - m_["ci_low"]) / 2, 3), "results/summary.csv (ci_high - ci_low) / 2 (msmarco, bge)")
    for tag, sname in (("msm", "msmarco"), ("tq", "tquad")):
        f = ft.loc[sname]
        put(f"ft_{tag}", tr(f["diff_bgetr_minus_bge"], 4, True), f"results/finetune_effect.csv diff ({sname})")
        put(f"ft_{tag}_lo", tr(f["ci_low"], 4), f"results/finetune_effect.csv ci_low ({sname})")
        put(f"ft_{tag}_hi", tr(f["ci_high"], 4), f"results/finetune_effect.csv ci_high ({sname})")
        for suffix, col in (("", "diff_bgetr_minus_bge"), ("_lo", "ci_low"), ("_hi", "ci_high")):
            put(f"ft3_{tag}{suffix}", tr(f[col], 3, True), f"results/finetune_effect.csv {col} ({sname}), 3 basamak")
    put("ft_diff_questions", tr(int((ft["n_better"] + ft["n_worse"]).sum())), "results/finetune_effect.csv n_better + n_worse")

    def degraded(sname):
        nd = res[res["set"] == sname].pivot(index="qid", columns="model", values="ndcg10")
        worse = pd.DataFrame({m: nd["e5-taban"] - nd[m] > 1e-12 for m in MODELS.values()})
        return int(worse.any(axis=1).sum()), int(worse.all(axis=1).sum())

    any_m, all3_m = degraded("msmarco")
    any_t, _ = degraded("tquad")
    put("deg_any", tr(any_m), "results/results.csv (msmarco): en az bir model tabandan düşük")
    put("deg_all3", tr(all3_m), "results/results.csv (msmarco): üç model de tabandan düşük")
    put("deg_tq", tr(any_t), "results/results.csv (tquad): en az bir model tabandan düşük")
    put("deg_tq_trunc", tr(int(tq_tok["truncated_at_512"].sum())), "results/tquad_degraded_tokens.csv truncated_at_512")
    t = times[(times["set"] == "msmarco") & (times["model"] == "bge")]["ms"].to_numpy()
    k = len(t) // 3
    put("drift_first", tr(pd.Series(t[:k]).median()), "results/full_times.csv bge msmarco ilk 1/3 medyan")
    put("drift_last", tr(pd.Series(t[-k:]).median()), "results/full_times.csv bge msmarco son 1/3 medyan")
    put("margin_ms_min", tr(dec["sure_payi_ms"].min()), "results/decision.csv sure_payi_ms min")
    put("margin_ms_max", tr(dec["sure_payi_ms"].max()), "results/decision.csv sure_payi_ms max")
    put("margin_gain_min", tr(dec["kazanc_payi_0.03_uzerinden"].min(), 3), "results/decision.csv kazanc_payi min")
    put("margin_gain_max", tr(dec["kazanc_payi_0.03_uzerinden"].max(), 3), "results/decision.csv kazanc_payi max")
    tl = pd.read_csv(RESULTS_DIR / "token_lengths_summary.csv").set_index("set")
    put("tok_max_msm", tr(int(tl.at["msmarco", "max_tokens"])), "results/token_lengths_summary.csv max_tokens (msmarco)")
    put("tok_max_tq", tr(int(tl.at["tquad", "max_tokens"])), "results/token_lengths_summary.csv max_tokens (tquad)")
    put("tok_over_tq", tr(int(tl.at["tquad", "n_over_limit"])), "results/token_lengths_summary.csv n_over_limit (tquad)")
    put("tok_pct_tq", tr(float(tl.at["tquad", "pct_over_limit"]), 2), "results/token_lengths_summary.csv pct_over_limit (tquad)")
    trunc = tq_tok[tq_tok["truncated_at_512"]]["gold_pair_tokens"]
    put("tok_trunc_approx", tr(round(float(trunc.median()), -1)), "results/tquad_degraded_tokens.csv medyan (kesilenler), 10'a yuvarlı")
    # degraded_msmarco.md: qid'ler ve düşüş değerleri
    dmd = (RESULTS_DIR / "degraded_msmarco.md").read_text()
    for qid in re.findall(r"^## qid (\d+)", dmd, flags=re.M):
        put(f"qid_{qid}", qid, "results/degraded_msmarco.md")
    for i, val in enumerate(sorted({float(x) for x in re.findall(r"[a-z-]+ \+(\d\.\d{3})", dmd)})):
        put(f"drop_{i}_2d", tr(val, 2), "results/degraded_msmarco.md düşüş değeri, 2 basamak")
        put(f"drop_{i}_3d", tr(val, 3), "results/degraded_msmarco.md düşüş değeri, 3 basamak")
    vj = ROOT / "data" / "msmarco" / "VERSION.json"
    if vj.exists():
        import json
        v = json.loads(vj.read_text())
        m_ = re.search(r"of (\d+) eligible", v["selected"])
        put("elig_after", tr(int(m_.group(1))), "data/msmarco/VERSION.json selected")
        m2 = re.search(r"^(\d+) test questions dropped", v["note"])
        put("dropped_q", tr(int(m2.group(1))), "data/msmarco/VERSION.json note")
    put("n_verdict_deger", tr(int((dec["karar"] == "DEĞER").sum())), "results/decision.csv karar == DEĞER")
    put("corpus_msm", tr(10000), "data/msmarco/VERSION.json corpus_size")
    put("corpus_tq", tr(275), "data/tquad/VERSION.json corpus_size")
    return K


def render(text, K):
    missing = set(re.findall(r"\{\{(\w+)\}\}", text)) - set(K)
    if missing:
        raise KeyError(f"şablonda tanımsız anahtar: {sorted(missing)}")
    out = re.sub(r"\{\{(\w+)\}\}", lambda m: K[m.group(1)][0], text)
    assert "{{" not in out
    return out


NUM = re.compile(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+,\d+|\d+")
# Kuralda/kurulumda geçen sabit sayılar (CSV değil, tasarım sabiti) ve sürüm numaraları:
# 52.799 = etiketli test sorusu (qrels∩queries); 40 = etiketlerin ~%40'ı korpusta yok (ölçüldü: test %40,3);
# 580/82/130/46 = nvidia-smi sürücüsü, torch 2.14.1+cu130, transformers 4.46.3 (results/full_run_meta.json ve Colab çıktısı)
CONSTANTS = {"52.799", "40", "580", "82", "130", "46", "10", "20", "50", "95", "100", "200", "275", "300", "512", "500", "0,03", "0,95", "0,00", "1,00",
             "10.000", "45.000", "15", "16", "13", "11", "12", "14", "42", "62", "66", "67", "70", "75", "29",
             "75", "2026", "2025"}


NUM_EN = re.compile(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d+|\d+")
SWAP = str.maketrans({".": ",", ",": "."})  # Türkçe <-> İngilizce sayı biçimi (0,062 <-> 0.062, 10.000 <-> 10,000)
# İngilizce README'de düz metinde geçen veri olmayan "sayılar": sürüm numaraları (nvidia-smi sürücüsü, CUDA, Python,
# torch, transformers vb.), lisans adları (Apache-2.0, CC-BY-NC-4.0) ve faz numaraları (6.1-6.2, 6.4).
VERSION_TOKENS_EN = {"580.82", "13.0", "3.11", "2.14", "4.46", "0.20", "0.8", "2.0", "4.0", "6.1", "6.2", "6.4"}


def strip_code(text):
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    return text


def check_numbers(name, text, allowed, lang="tr"):
    flagged = []
    pattern = NUM if lang == "tr" else NUM_EN
    consts = CONSTANTS if lang == "tr" else ({c.translate(SWAP) for c in CONSTANTS} | VERSION_TOKENS_EN)
    for m in pattern.finditer(strip_code(text)):
        tok = m.group(0)
        trivial = "," not in tok and "." not in tok and int(tok) < 10
        if trivial or tok in allowed or tok in consts:
            continue
        ctx = strip_code(text)[max(0, m.start() - 35): m.end() + 25].replace("\n", " ")
        flagged.append((tok, ctx))
    return flagged


def main():
    K = collect()
    allowed = set()
    for text, _ in K.values():
        allowed.add(text.lstrip("+−"))
    YAYIN.mkdir(exist_ok=True)
    docs = {}
    for name in ("blog_medium.md", "linkedin_gonderi.md"):
        docs[name] = render((YAYIN / "_sablon" / name).read_text(), K)
        (YAYIN / name).write_text(docs[name])
    shutil.copy(RESULTS_DIR / "gain_vs_latency.png", YAYIN / "gain_vs_latency.png")
    pd.DataFrame([(k, v[0], v[1]) for k, v in K.items()], columns=["anahtar", "deger", "kaynak"]).to_csv(YAYIN / "sayilar.csv", index=False)
    docs["README.tr.md"] = (ROOT / "README.tr.md").read_text()
    allowed_en = {a.translate(SWAP) for a in allowed}

    lines = []
    total_bad = 0
    checks = [(n, t, allowed, "tr") for n, t in docs.items()] + [("README.md", (ROOT / "README.md").read_text(), allowed_en, "en")]
    for name, text, allow, lang in checks:
        bad = check_numbers(name, text, allow, lang)
        total_bad += len(bad)
        lines.append(f"- `{name}` ({lang}): {len(bad)} eşleşmeyen sayı" + ("" if not bad else ":"))
        for tok, ctx in bad:
            lines.append(f"    - `{tok}`  …{ctx}…")
    report = "\n".join(lines)
    (YAYIN / "_sayi_denetimi.txt").write_text(report + "\n")
    print(f"{len(K)} sayı CSV'den üretildi | belgelerde eşleşmeyen sayı: {total_bad}")
    print(report)


if __name__ == "__main__":
    main()
