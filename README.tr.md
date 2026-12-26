[English](README.md) | **Türkçe**

# Türkçe aramada reranker: ek gecikmeye değer mi?

## Soru

Türkçe aramada araya reranker koymak, eklediği gecikmeye değer mi?

Bu bir uygulama değil, küçük bir deney. Embedding modeli her soru için en yakın 50 pasajı bir kez getirir; üç reranker da aynı 50 adayı yeniden sıralar. Aday listesi sabit olduğu için sıralama farkı yalnızca reranker'dan gelir. Sonuç "değmez" çıksa da proje başarılıdır.

## Kapsam

| Parça | Seçim |
|---|---|
| Ana set | `trmteb/msmarco-tr`'den kurulan mini set (200 soru, 10.000 pasaj; test split, seed 42). Makine çevirisi; kaynak `parsak/msmarco-tr`. |
| Kontrol seti | `trmteb/tquad` (100 soru, 275 pasaj, özgün Türkçe) |
| Taban | `intfloat/multilingual-e5-base`, reranker'sız |
| Reranker 1 | `BAAI/bge-reranker-v2-m3` |
| Reranker 2 | `seroe/bge-reranker-v2-m3-turkish-triplet` (Apache-2.0, Reranker 1'in ince ayarlısı) |
| Reranker 3 | `jinaai/jina-reranker-v2-base-multilingual` (ticari kullanıma kapalı) |
| Ölçümler | recall@50 (tavan), nDCG@10, soru başına ek süre |
| İş yükü | 300 × 50 × 3 = 45.000 çift |

İki setin puanları ayrı raporlanır, tek ortalamada birleştirilmez.

## Ölçüm koşulları

Bütün modeller aynı makinede, aynı koşullarda çalışır. Ölçüm tek Colab oturumunda biter.

| Koşul | Değer |
|---|---|
| Python | 3.11 |
| Seed | 42 (`src/config.py`) |
| Geliştirme | Mac (yalnızca duman testi; süre kararında kullanılmaz) |
| Ölçüm ortamı | Colab, Tesla T4 (15 GB), sürücü 580.82.07, CUDA 13.0 |
| Batch | 50 (soru başına 50 çift tek batch) |
| dtype | fp16 |
| Maks. token | 512 (sorgu + pasaj, her modelde aynı) |
| Süre | Soru başına reranker süresi; embedding süresi dahil değil; ısınma sayılmaz |
| Kütüphane sürümleri | Colab: torch 2.14.1+cu130, transformers 4.46.3, tokenizers 0.20.3, einops 0.8.2 (jina `trust_remote_code=True` kullanır, transformers 5.x ile çöker). Model sürümleri commit sha'sına sabit (`src/config.py`, `REVISIONS`). |

## Karar kuralı (ölçümden önce yazıldı)

Karar seti: trmteb/msmarco-tr'den kurulan mini set, msmarco (200 soru).
Kural her reranker'a ayrı uygulanır. Fark = reranker - taban, nDCG@10.
Aralık: soru düzeyinde eşli bootstrap, 10.000 örnek, %95.
Ek süre: 50 adayı sıralamanın soru başına medyanı, ısınma hariç.
Donanım: Colab, Tesla T4 (15 GB), fp16, batch 50, maks. 512 token

- DEĞER: fark >= 0,03, aralığın alt sınırı > 0 ve ek süre <= 500 ms.
- DEĞMEZ: ek süre > 500 ms veya aralığın üst sınırı < 0,03.
- BELİRSİZ: diğer bütün durumlar.

Kontrol seti: trmteb/tquad (100 soru, sabit seed, 50 aday).
TQuAD kararı değiştirmez, ayrı raporlanır:
- Tabanın nDCG@10'u >= 0,95 ise "set ayırt etmiyor" yazılır.
- Değilse ve aralığın tamamı sıfırın altındaysa msmarco kararı,
  "özgün Türkçe kontrol setinde doğrulanmadı" notuyla verilir.

Eşikler sonuç görüldükten sonra değiştirilmez.

### Düzeltme (ölçümden önce, Faz 1)

Kuralın ilk sürümü karar seti olarak `alibayram/trmteb-retrieval-mini` (msmarco) diyordu. Bu sete erişim isteği Hugging Face'te reddedildi. Hiçbir ölçüm yapılmadan, karar seti `trmteb/msmarco-tr` (herkese açık, aynı çeviri kaynağı) üzerinden seed 42 ile kurulan 200 soru / 10.000 pasajlık mini set olarak değiştirildi. Eşikler (0,03; 500 ms; %95 aralık; 10.000 örnek) ve karar mantığı değişmedi.
Sonuç: Bu set `alibayram` mini setinin kendisi değildir; onunla birebir karşılaştırılamaz.

Kurulum: `trmteb/msmarco-tr` test split'inde etiketlerin yaklaşık %40'ı korpusta olmayan pasajı gösterdiği için (depo kusuru), önce doğru pasajı eksik olan sorular elendi (52.799 sorudan 31.459'u kaldı); 200 soru bunlardan seed 42 ile seçildi. Havuz = bu soruların doğru pasajları + seed 42 ile seçilmiş rastgele dağıtıcılar (toplam 10.000). Dağıtıcıların rastgele olması, zor negatifli bir havuza göre aramayı kolaylaştırır; taban nDCG@10 yüksek çıkarsa Faz 4'te raporlanacak.

## Akış

| Faz | İş |
|---|---|
| 0 | Karar kuralı ve kurulum (bu dosya) |
| 1 | Veri: `python src/data.py msmarco` ve `tquad` |
| 2 | İlk 50 aday, tavan ve taban: `python src/candidates.py` (`data/candidates.parquet`, değişmez) |
| 3 | Reranker'lar ve 10 soruluk deneme: `src/rerank.py` |
| 4 | Tam ölçüm (Colab T4): `src/measure.py`, sonra `python src/make_results.py` -> `results/results.csv` |
| 5 | Analiz ve grafik: `python src/analyze.py` |
| 6 | Hata okuma ve karar: `python src/errors.py`, `python src/decide.py` |

Faz 6 bu dosyadaki karar kuralını okuyup uygular; kural orada yeniden yazılmadı. `src/decide.py` eşikleri `src/config.py`'den okur; kural bloğu Faz 0 commit'inden beri değişmedi (git ile doğrulandı).

## Riskler

- **Veri sızıntısı:** Reranker'lar MS MARCO ile eğitilmiş olabilir; ana setteki kazancı şişirebilir.
- **Çeviri metin:** Ana setin sonucu özgün Türkçeye birebir taşınmayabilir.
- **Kolay kontrol seti:** TQuAD'da 275 pasajdan 50 aday alınır; tavan yüksektir. Taban zaten yüksekse modeller arasındaki fark görünmez.
- **Süre:** Yetmezse önce jina, sonra TQuAD çıkar.

## Sonuç ve karar

**Soru:** Türkçe aramada reranker, eklediği gecikmeye değer mi?
**Cevap (bu veri, bu donanım, bu eşikler altında):** Üç reranker da karar kuralını sağladı: **DEĞER**.

Karar seti msmarco (200 soru), taban multilingual-e5-base nDCG@10 = 0,898. Süre: Colab T4, 50 adayı sıralamanın soru başına medyanı.

| Reranker | nDCG@10 farkı | %95 aralık | Medyan ek süre | En yavaş soru | Karar |
|---|---|---|---|---|---|
| bge-reranker-v2-m3 | +0,062 | 0,032 … 0,095 | 294 ms | 403 ms | DEĞER |
| bge Türkçe ince ayar | +0,060 | 0,031 … 0,092 | 295 ms | 397 ms | DEĞER |
| jina-reranker-v2 | +0,056 | 0,026 … 0,088 | 123 ms | 161 ms | DEĞER |

![Reranker'ın nDCG kazancı ve ek gecikmesi: yatay ek gecikme, dikey nDCG artışı ve %95 aralık](results/gain_vs_latency.png)

Kontrol seti TQuAD (100 soru, taban 0,859) aynı yönü gösterdi: farklar +0,058 … +0,068, aralıkların alt sınırları sıfırın üstünde. Tabanı 0,95'in altında olduğu için "set ayırt etmiyor" notu düşmedi; aralıklar sıfırın altına inmediği için "kontrol setinde doğrulanmadı" notu da gerekmedi. TQuAD'da süreler 500 ms'nin üstünde (bge 1.170 ms, jina 540 ms): pasajlar uzun olduğu için. Bu süre karar vermiyor, ayrı raporlanıyor.

**Türkçe ince ayarın etkisi (bge Türkçe − bge):** ölçülebilir bir fark yok. msmarco: −0,0025 (aralık −0,009 … +0,004); TQuAD: +0,0037 (aralık 0,000 … +0,011). 300 sorunun yalnızca 7'sinde iki model farklı sonuç verdi.

Eşiklere uzaklık (kural kesin sayıyla uygulandı, yuvarlamayla değil): kazanç payı +0,026 … +0,032, aralık alt sınırı payı +0,026 … +0,032 (sıfırın üstünde), süre payı 205 … 377 ms. Bunlar `results/decision.csv` içinde.

## Bozulan sorular (Faz 6.1-6.2)

msmarco'da en az bir modelin tabana göre kötüleştirdiği 11 soru var; dördünü üç model de bozdu. 200 sorunun yaklaşık %82'sinde sıralama hiç değişmedi, kazancı yaklaşık 29 soru taşıyor. En çok bozulan 5 soru (tam metinler: `results/degraded_msmarco.md`), nedenleri tek okuyucunun (ikinci bir değerlendirici olmadan) yorumudur:

| qid | Soru | Düşüş | Neden |
|---|---|---|---|
| 138941 | Dişlenmiş tanımı | yalnızca jina (+0,685) | Çeviri kaynaklı belirsizlik ve model hatası: jina, "dişi tavuk" tanımını ("diş" ~ "dişi" yüzey benzerliği) doğru pasajın önüne koydu. Etiket doğru. |
| 473100 | diem bankacılık tanımı başına | 3 model (0,37 … 0,50) | Çeviri hatası: "per diem" parçalanıp ters sırayla çevrilmiş ("diem … başına"); modeller devlet seyahat harcırahı pasajını ("diem başına düz oran") seçti. Etiket doğru (bankacılık faizi). |
| 756105 | ne kabuklu çim tohumu nedir | 3 model (0,37 … 0,50) | Çeviri tutarsızlığı: "hulled", soruda "kabuklu" diye çevrilmiş, doğru pasajda çevrilmeden "Hulled" kalmış; kenevir tohumu pasajında "kabuklu" geçiyor. |
| 217005 | fmla size nasıl uygulanır | bge ve bge-tr (+0,50) | Model hatası: bge'ler FMLA'ya genel giriş pasajını öne aldı (tam metni okundu, uygunluk koşulu yok); doğru pasaj koşulları listeliyor. jina doğru buldu. Etiket doğru. |
| 550248 | Tam Sosyal Güvenlik Faydalarını Hangi Yaşta Toplayabilirim? | 3 model (+0,37) | Muhtemel eksik etiket: modellerin öne aldığı pasaj "tam fayda için 67 yaşına kadar beklemek zorundadır" diyerek soruyu doğrudan yanıtlıyor; etiketli pasaj bir yaş vermiyor. |

Dağılım: 2 çeviri hatası/tutarsızlığı, 1 çeviri kaynaklı belirsizlik + model hatası, 1 model hatası, 1 muhtemel eksik etiket. **Kesilen pasaj** msmarco'da yok (en uzun çift 172 token). TQuAD'da 9 soru bozuldu; bunlardan 4'ünde (hepsi SAGUAR X5 pasajı) etiketli pasaj 512 token'ı aştı (~1.720 token), kalan 5'inde sığdı.

## Sınırlar (Faz 6.4)

- **Çeviri metin.** Ana set makine çevirisi (`parsak/msmarco-tr`). İncelenen 5 bozulmanın 3'ü çeviri kaynaklı. Sonuç özgün Türkçeye birebir taşınmayabilir; özgün Türkçe kontrol seti (TQuAD) aynı yönü gösterdi ama o set kolay (tavan 0,99) ve küçük.
- **Küçük örneklem.** msmarco'da 200 soru; 164'ünde sıralama değişmedi. Aralıklar geniş (yaklaşık ±0,032). Kural aralığın alt sınırının **sıfırın** üstünde olmasını ister, 0,03'ün üstünde değil: yani "kazanç en az 0,03" %95 güvenle söylenemez (jina'nın alt sınırı 0,026). Reranker'ları birbiriyle karşılaştırmak için yeterli güç yok; yalnızca bge ve Türkçe ince ayarı karşılaştırıldı.
- **Tek donanım, tek oturum.** Colab T4, fp16, batch 50, 512 token. 500 ms sınırı bu donanıma göre anlam taşır; CPU veya başka GPU'da süreler çok farklı olur. Ölçüm sırasında süre msmarco bölümünde ilk üçte birden son üçte bire ~%20 arttı (bge 256 → 308 ms), olası bir termal/güç kısıtlaması (kanıtlanmadı). En yavaş soru bile eşiğin altında kaldığı için karar etkilenmedi. Jina'da `flash_attn` kurulu değildi.
- **Ek süre yalnızca reranker süresi.** Sorgu embedding'i, vektör araması ve ağ gecikmesi dahil değil.
- **Veri sızıntısı olabilir.** BGE v2-m3'ün eğitim karışımı (`bge-m3-data`) İngilizce MS MARCO'yu içeriyor; Türkçe ince ayar ondan türüyor; jina'nın eğitim verisi belgelenmemiş. Ana setteki kazanç şişmiş olabilir; ölçmedik.
- **Havuz ve etiket.** Dağıtıcılar rastgele seçildi (zor negatif yok), taban zaten yüksek (0,898); kazanç alanı dar. Soru başına tek etiketli pasaj var; eksik etiketler (yukarıdaki son örnek) sıralama farkını her iki yönde etkileyebilir. `trmteb/msmarco-tr` etiketlerinin %40'ı korpusta olmayan pasajı gösterdiği için bu sorular elendi.
- **Lisans.** jina-reranker-v2 CC-BY-NC-4.0: ticari kullanıma kapalı.

## Çalıştırma adımları

### A. GPU gerektirmeyen adımlar: aynı rakamları üretir

Repoda commit'li girdiler: `data/candidates.parquet` (donmuş aday listesi), `results/full_scores.csv` (45.000 ham reranker skoru), `results/full_times.csv` (soru başına süreler). Gerekli: Python 3.11.

```bash
git clone GITHUB_REPO_LINKI && cd turkish-reranker-benchmark
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements-analysis.txt

python src/data.py msmarco        # trmteb/msmarco-tr'den 200 soru, 10.000 pasaj (seed 42)
python src/data.py tquad          # trmteb/tquad'den 100 soru, 275 pasaj (seed 42)
python src/make_results.py full   # results/results.csv, 1.200 satır; "KAPI 4: GEÇTİ" yazmalı
python src/analyze.py             # summary.csv, finetune_effect.csv, gain_vs_latency.png
python src/decide.py              # karar tablosu: üç reranker için DEĞER
```

Doğrulama: bu adımlar sıfırdan kurulmuş temiz bir ortamda, yalnızca repodaki girdilerle yeniden çalıştırıldı; veri dosyaları, `results.csv`, `summary.csv`, `finetune_effect.csv` ve `decision.csv` orijinalleriyle birebir aynı çıktı. Beklenen kontrol değerleri: msmarco'da bge farkı +0,062 (aralık 0,032 … 0,095).

### B. Aday listesini ve reranker puanlarını yeniden üretmek (isteğe bağlı, ağır)

- `python src/candidates.py` (gerekli: `requirements.txt` ve `sentence-transformers`) aday listesini üretir. Dosya varsa durur, çünkü aday listesi donmuş kabul edilir. Farklı donanımda küçük sayısal farklar sıralamayı değiştirebilir; bu yeniden üretim test edilmedi.
- `python src/measure.py` 300 soru × 50 aday × 3 reranker'ı puanlar ve süreyi ölçer (Colab T4, `requirements.txt`, `transformers==4.46.3`). nDCG'nin aynı çıkması beklenir (fp16 nedeniyle çok küçük farklar olabilir; test edilmedi). **Süreler donanıma bağlıdır ve birebir tekrarlanmaz.**

## Lisanslar

| Bileşen | Lisans |
|---|---|
| `intfloat/multilingual-e5-base` | MIT |
| `BAAI/bge-reranker-v2-m3` | Apache-2.0 |
| `seroe/bge-reranker-v2-m3-turkish-triplet` | Apache-2.0 |
| `jinaai/jina-reranker-v2-base-multilingual` | **CC-BY-NC-4.0: ticari kullanıma kapalı** |
| `trmteb/msmarco-tr` (ana set kaynağı) | MS MARCO lisansı (araştırma amaçlı) |
| `trmteb/tquad` (kontrol seti) | Kartta lisans belirtilmemiş |

Bu deney yalnızca araştırma amaçlıdır. jina sonuçları ticari bir üründe kullanılacak modeli seçmek için tek başına yeterli değildir: lisans buna izin vermiyor.
