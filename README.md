**English** | [Türkçe](README.tr.md)

# Rerankers in Turkish search: are they worth the added latency?

## Question

Is putting a reranker into a Turkish search pipeline worth the latency it adds?

This is not an application, it is a small experiment. An embedding model retrieves the 50 closest passages for each question once; three rerankers then re-sort the same 50 candidates. Because the candidate list is fixed, any difference in ranking comes from the reranker alone. The project counts as a success even if the answer is "not worth it".

## Scope

| Part | Choice |
|---|---|
| Main set | Mini set built from `trmteb/msmarco-tr` (200 questions, 10,000 passages; test split, seed 42). Machine translation; source `parsak/msmarco-tr`. |
| Control set | `trmteb/tquad` (100 questions, 275 passages, original Turkish) |
| Baseline | `intfloat/multilingual-e5-base`, no reranker |
| Reranker 1 | `BAAI/bge-reranker-v2-m3` |
| Reranker 2 | `seroe/bge-reranker-v2-m3-turkish-triplet` (Apache-2.0, a fine-tune of Reranker 1) |
| Reranker 3 | `jinaai/jina-reranker-v2-base-multilingual` (not licensed for commercial use) |
| Metrics | recall@50 (ceiling), nDCG@10, extra time per question |
| Workload | 300 × 50 × 3 = 45,000 pairs |

Scores for the two sets are reported separately and never averaged together.

Some output strings in the code are in Turkish (the project was written in Turkish first). The ones you will meet: `KAPI 4: GEÇTİ` = "gate 4: passed", and the verdict labels `DEĞER` = worth it, `DEĞMEZ` = not worth it, `BELİRSİZ` = inconclusive.

## Measurement conditions

All models run on the same machine under the same conditions. The measurement was completed in a single Colab session.

| Condition | Value |
|---|---|
| Python | 3.11 |
| Seed | 42 (`src/config.py`) |
| Development | Mac (smoke tests only; never used for timing decisions) |
| Measurement environment | Colab, Tesla T4 (15 GB), driver 580.82.07, CUDA 13.0 |
| Batch | 50 (all 50 pairs of a question in one batch) |
| dtype | fp16 |
| Max tokens | 512 (query + passage, identical for every model) |
| Timing | Reranker time per question; embedding time excluded; warm-up excluded |
| Library versions | Colab: torch 2.14.1+cu130, transformers 4.46.3, tokenizers 0.20.3, einops 0.8.2 (jina uses `trust_remote_code=True` and breaks with transformers 5.x). Model revisions are pinned to commit hashes (`REVISIONS` in `src/config.py`). |

## Decision rule (written before measuring)

> This block is a translation. The Turkish original was written and committed before any measurement (the first commit, `3d5c241`); it is kept in [README.tr.md](README.tr.md) and in the git history. The thresholds below are unchanged.

Decision set: the mini set built from trmteb/msmarco-tr, msmarco (200 questions).
The rule is applied to each reranker separately. Difference = reranker − baseline, in nDCG@10.
Interval: paired bootstrap at question level, 10,000 samples, 95%.
Extra time: per-question median time to rank the 50 candidates, warm-up excluded.
Hardware: Colab, Tesla T4 (15 GB), fp16, batch 50, max 512 tokens

- WORTH IT (`DEĞER`): difference >= 0.03, lower bound of the interval > 0, and extra time <= 500 ms.
- NOT WORTH IT (`DEĞMEZ`): extra time > 500 ms, or upper bound of the interval < 0.03.
- INCONCLUSIVE (`BELİRSİZ`): everything else.

Control set: trmteb/tquad (100 questions, fixed seed, 50 candidates).
TQuAD does not change the decision and is reported separately:
- If the baseline nDCG@10 is >= 0.95, write "the set does not discriminate".
- Otherwise, if the whole interval lies below zero, the msmarco decision is given
  with the note "not confirmed on the original-Turkish control set".

Thresholds are not changed after results are seen.

### Amendment (before measurement, Phase 1)

The first version of the rule named `alibayram/trmteb-retrieval-mini` (msmarco) as the decision set. The access request for that dataset was rejected on Hugging Face. Before any measurement was made, the decision set was changed to a mini set of 200 questions and 10,000 passages built with seed 42 from `trmteb/msmarco-tr` (public, same translation source). The thresholds (0.03; 500 ms; 95% interval; 10,000 samples) and the decision logic did not change.
Consequence: this set is not the `alibayram` mini set and cannot be compared with it one to one.

Construction: in the `trmteb/msmarco-tr` test split about 40% of the labels point to passages that are not in the corpus (a defect in that repository), so questions whose labelled passage is missing were dropped first (31,459 of 52,799 questions remained); 200 questions were then chosen from those with seed 42. Pool = the labelled passages of these questions + random distractors drawn with seed 42 (10,000 in total). Random distractors make retrieval easier than a pool with hard negatives; if the baseline nDCG@10 came out high, it would be reported in Phase 4.

## Flow

| Phase | Work |
|---|---|
| 0 | Decision rule and setup (this file) |
| 1 | Data: `python src/data.py msmarco` and `tquad` |
| 2 | Top-50 candidates, ceiling and baseline: `python src/candidates.py` (`data/candidates.parquet`, frozen) |
| 3 | Rerankers and the 10-question trial: `src/rerank.py` |
| 4 | Full measurement (Colab T4): `src/measure.py`, then `python src/make_results.py` -> `results/results.csv` |
| 5 | Analysis and chart: `python src/analyze.py` |
| 6 | Reading the errors and deciding: `python src/errors.py`, `python src/decide.py` |

Phase 6 reads and applies the decision rule in this file; the rule was not rewritten there. `src/decide.py` reads its thresholds from `src/config.py`; the rule block has not changed since the Phase 0 commit (verified with git).

## Risks

- **Data leakage:** The rerankers may have been trained on MS MARCO, which can inflate the gain on the main set.
- **Translated text:** The main-set result may not transfer one to one to original Turkish.
- **Easy control set:** On TQuAD, 50 candidates are taken from 275 passages, so the ceiling is high. If the baseline is already high, differences between models stay invisible.
- **Time:** If time runs short, drop jina first, then TQuAD.

## Result and decision

**Question:** Is a reranker in Turkish search worth the latency it adds?
**Answer (for this data, this hardware, these thresholds):** All three rerankers met the decision rule: **WORTH IT** (`DEĞER`).

Decision set msmarco (200 questions), baseline multilingual-e5-base nDCG@10 = 0.898. Time: Colab T4, per-question median to rank the 50 candidates.

| Reranker | nDCG@10 difference | 95% interval | Median extra time | Slowest question | Decision |
|---|---|---|---|---|---|
| bge-reranker-v2-m3 | +0.062 | 0.032 … 0.095 | 294 ms | 403 ms | WORTH IT |
| bge Turkish fine-tune | +0.060 | 0.031 … 0.092 | 295 ms | 397 ms | WORTH IT |
| jina-reranker-v2 | +0.056 | 0.026 … 0.088 | 123 ms | 161 ms | WORTH IT |

![Reranker nDCG gain versus added latency: extra latency on the x axis, nDCG gain with 95% interval on the y axis](results/gain_vs_latency.png)

The control set TQuAD (100 questions, baseline 0.859) pointed the same way: differences +0.058 … +0.068, with the lower bounds of the intervals above zero. Because its baseline is below 0.95, the "set does not discriminate" note did not apply; because no interval fell below zero, the "not confirmed on the control set" note was not needed either. On TQuAD the times are above 500 ms (bge 1,170 ms, jina 540 ms) because the passages are long. This time does not drive the decision and is reported separately.

**Effect of the Turkish fine-tune (bge Turkish − bge):** no measurable difference. msmarco: −0.0025 (interval −0.009 … +0.004); TQuAD: +0.0037 (interval 0.000 … +0.011). The two models gave different results on only 7 of 300 questions.

Distance to the thresholds (the rule was applied to exact values, not rounded ones): gain margin +0.026 … +0.032, interval lower-bound margin +0.026 … +0.032 (above zero), time margin 205 … 377 ms. These are in `results/decision.csv`.

## Degraded questions (Phase 6.1-6.2)

On msmarco, 11 questions got worse than the baseline with at least one model; all three models degraded four of them. For about 82% of the 200 questions the ranking did not change at all, and about 29 questions carry the gain. Below are the 5 most degraded questions (full texts: `results/degraded_msmarco.md`). The causes are the interpretation of a single reader, with no second rater. English glosses of the Turkish questions are mine.

| qid | Question | Drop | Cause |
|---|---|---|---|
| 138941 | Dişlenmiş tanımı ("definition of 'toothed'") | jina only (+0.685) | Translation-related ambiguity plus model error: jina ranked a definition of "hen" (female chicken; "diş" ~ "dişi" surface similarity) above the correct passage. The label is correct. |
| 473100 | diem bankacılık tanımı başına ("diem banking definition per", a mangled "per diem banking definition") | 3 models (0.37 … 0.50) | Translation error: "per diem" was split and translated in reverse order ("diem … başına"); the models chose a passage on government travel allowance ("flat rate per diem"). The label is correct (banking interest). |
| 756105 | ne kabuklu çim tohumu nedir ("what is hulled grass seed") | 3 models (0.37 … 0.50) | Translation inconsistency: "hulled" was translated as "kabuklu" in the question but left as English "Hulled" in the correct passage; a hemp-seed passage contains "kabuklu". |
| 217005 | fmla size nasıl uygulanır ("how does FMLA apply to you") | bge and bge-tr (+0.50) | Model error: the bge models ranked a general introduction to FMLA first (full text read; no eligibility criteria in it); the correct passage lists the criteria. jina got it right. The label is correct. |
| 550248 | Tam Sosyal Güvenlik Faydalarını Hangi Yaşta Toplayabilirim? ("At what age can I collect full Social Security benefits?") | 3 models (+0.37) | Probable missing label: the passage the models ranked first states "you must wait until age 67 for full benefits", answering the question directly; the labelled passage gives no age. |

Breakdown: 2 translation errors or inconsistencies, 1 translation-related ambiguity plus model error, 1 model error, 1 probable missing label. **Truncated passages** do not occur on msmarco (the longest pair is 172 tokens). On TQuAD, 9 questions got worse; for 4 of them (all about the same SAGUAR X5 passage) the labelled passage exceeded 512 tokens (about 1,720 tokens), and for the other 5 it fit.

## Limitations (Phase 6.4)

- **Translated text.** The main set is machine translation (`parsak/msmarco-tr`). 3 of the 5 degradations examined came from translation. The result may not transfer one to one to original Turkish; the original-Turkish control set (TQuAD) pointed the same way, but it is easy (ceiling 0.99) and small.
- **Small sample.** 200 questions on msmarco; the ranking did not change for 164 of them. The intervals are wide (about ±0.032). The rule requires the **lower bound to be above zero**, not above 0.03, so "the gain is at least 0.03" cannot be stated with 95% confidence (jina's lower bound is 0.026). There is not enough power to compare the rerankers with each other; only bge and its Turkish fine-tune were compared.
- **One piece of hardware, one session.** Colab T4, fp16, batch 50, 512 tokens. The 500 ms limit only means something for this hardware; on a CPU or another GPU the times would differ a lot. During the run the time on the msmarco part rose by about 20% from the first third to the last third (bge 256 → 308 ms), possibly from thermal or power throttling (not proven). The decision is unaffected because even the slowest question stayed below the threshold. `flash_attn` was not installed for jina.
- **Extra time is reranker time only.** Query embedding, vector search and network latency are not included.
- **Data leakage is possible.** The training mixture of BGE v2-m3 (`bge-m3-data`) contains English MS MARCO; the Turkish fine-tune derives from it; the training data of jina is not documented. The gain on the main set may be inflated; we did not measure it.
- **Pool and labels.** Distractors were chosen at random (no hard negatives) and the baseline is already high (0.898), so there is little room for gain. There is one labelled passage per question; missing labels (the last example above) can affect the ranking difference in either direction. Because 40% of the labels in `trmteb/msmarco-tr` point to passages missing from the corpus, those questions were dropped.
- **License.** jina-reranker-v2 is CC-BY-NC-4.0: not for commercial use.

## How to run

### A. Steps that need no GPU: they reproduce the same numbers

Committed inputs in the repository: `data/candidates.parquet` (the frozen candidate list), `results/full_scores.csv` (45,000 raw reranker scores) and `results/full_times.csv` (per-question timings). Required: Python 3.11.

```bash
git clone GITHUB_REPO_LINKI && cd turkish-reranker-benchmark
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-analysis.txt

python src/data.py msmarco        # 200 questions, 10,000 passages from trmteb/msmarco-tr (seed 42)
python src/data.py tquad          # 100 questions, 275 passages from trmteb/tquad (seed 42)
python src/make_results.py full   # results/results.csv, 1,200 rows; should print "KAPI 4: GEÇTİ" (gate 4: passed)
python src/analyze.py             # summary.csv, finetune_effect.csv, gain_vs_latency.png
python src/decide.py              # decision table: DEĞER (worth it) for all three rerankers
```

Verification: these steps were re-run from scratch in a clean environment using only the inputs in the repository; the data files, `results.csv`, `summary.csv`, `finetune_effect.csv` and `decision.csv` came out identical to the originals. Expected check value: on msmarco, the bge difference is +0.062 (interval 0.032 … 0.095).

### B. Regenerating the candidate list and the reranker scores (optional, heavy)

- `python src/candidates.py` (requires `requirements.txt` and `sentence-transformers`) produces the candidate list. It refuses to run if the file exists, because the candidate list is treated as frozen. On different hardware, small numerical differences can change the ranking; this regeneration was not tested.
- `python src/measure.py` scores 300 questions × 50 candidates × 3 rerankers and measures the time (Colab T4, `requirements.txt`, `transformers==4.46.3`). The nDCG is expected to come out the same (very small differences are possible because of fp16; not tested). **Timings depend on hardware and will not repeat exactly.**

## Licenses

| Component | License |
|---|---|
| `intfloat/multilingual-e5-base` | MIT |
| `BAAI/bge-reranker-v2-m3` | Apache-2.0 |
| `seroe/bge-reranker-v2-m3-turkish-triplet` | Apache-2.0 |
| `jinaai/jina-reranker-v2-base-multilingual` | **CC-BY-NC-4.0: not for commercial use** |
| `trmteb/msmarco-tr` (source of the main set) | MS MARCO license (research use) |
| `trmteb/tquad` (control set) | No license stated on its dataset card |

This experiment is for research purposes only. The jina results alone are not enough to choose a model for a commercial product: its license does not allow that.
