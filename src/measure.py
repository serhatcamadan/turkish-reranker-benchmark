"""Faz 4 (GPU kısmı): 300 soru x 50 aday x 3 reranker puanlama ve süre ölçümü. Colab T4'te TEK oturumda çalışır.

Tasarım:
  - Üç model aynı anda GPU'da (fp16). Her soruda sıra seed ile rastgele karıştırılır; zamana bağlı
    dalgalanma (ısınma, kısılma, komşu yükü) tek bir modele yüklenmez.
  - Isınma: her model 3 soruyla süreye katılmadan ısıtılır.
  - Süre: tokenization + ileri geçiş, GPU işi bitene kadar (cuda.synchronize) -- Reranker.timed_score.
  - Aday listesi Faz 2'den donmuş; embedding süresi ek süreye dahil değil (ortak).

Çıktılar (results/): full_scores.csv, full_times.csv, run_meta.json
Kullanım:  python src/measure.py            (tam)
           python src/measure.py --limit 5  (her setten 5 soru; duman testi, dosyalar results/smoke_* olur)
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RERANKERS, RESULTS_DIR, REVISIONS, SEED  # noqa: E402
from rerank import Reranker, load_inputs  # noqa: E402

WARMUP_QUESTIONS = 3
FULL_SPLIT = {"msmarco": 200, "tquad": 100}


def gpu_state():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,clocks.sm,clocks.max.sm,temperature.gpu,power.draw",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        return out.stdout.strip()
    except Exception:
        return "nvidia-smi yok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    items = load_inputs(FULL_SPLIT)
    if a.limit:
        items = [it for name in FULL_SPLIT for it in [x for x in items if x[0] == name][:a.limit]]
    prefix = "smoke" if a.limit else "full"
    n_pairs = len(items) * 50 * len(RERANKERS)
    print(f"{len(items)} soru, {n_pairs} çift | cihaz: {'cuda' if torch.cuda.is_available() else 'cuda-yok'}")

    meta = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "n_questions": len(items), "n_pairs": n_pairs,
            "torch": torch.__version__, "transformers": transformers.__version__,
            "gpu_state_start": gpu_state(), "revisions": REVISIONS, "load_s": {}}
    models = {}
    for key in RERANKERS:
        t0 = time.perf_counter()
        models[key] = Reranker(key)
        meta["load_s"][key] = round(time.perf_counter() - t0, 1)
    dev = models["bge"].device
    meta["device"] = dev
    meta["dtype"] = str(models["bge"].dtype)
    if dev == "cuda":
        meta["gpu_name"] = torch.cuda.get_device_name(0)

    for key, rr in models.items():  # ısınma, sayılmaz
        for it in items[:WARMUP_QUESTIONS]:
            rr.score(it[2], it[3])
    print("ısınma bitti")

    rng = np.random.default_rng(SEED)
    keys = list(models)
    score_rows, time_rows = [], []
    t_all = time.perf_counter()
    for i, (name, qid, qtext, texts, pids) in enumerate(items):
        for key in rng.permutation(keys):
            s, ms = models[key].timed_score(qtext, texts)
            time_rows.append((key, name, qid, ms))
            score_rows += [(key, name, qid, p, float(v)) for p, v in zip(pids, s)]
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(items)} soru | {time.perf_counter() - t_all:.0f} s")

    meta["elapsed_s"] = round(time.perf_counter() - t_all, 1)
    meta["gpu_state_end"] = gpu_state()
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(score_rows, columns=["model", "set", "qid", "pid", "score"]).to_csv(RESULTS_DIR / f"{prefix}_scores.csv", index=False)
    t = pd.DataFrame(time_rows, columns=["model", "set", "qid", "ms"])
    t.to_csv(RESULTS_DIR / f"{prefix}_times.csv", index=False)
    (RESULTS_DIR / f"{prefix}_run_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(t.groupby(["set", "model"])["ms"].median().round(0).to_string())
    print(json.dumps({k: meta[k] for k in ("elapsed_s", "gpu_state_start", "gpu_state_end")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
