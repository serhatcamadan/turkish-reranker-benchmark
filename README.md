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
| Ölçüm ortamı | Colab, GPU: [ölçümden önce doldur] |
| Batch | 50 (soru başına 50 çift tek batch) |
| dtype | fp16 |
| Maks. token | 512 (sorgu + pasaj, her modelde aynı) |
| Süre | Soru başına reranker süresi; embedding süresi dahil değil; ısınma sayılmaz |
| Kütüphane sürümleri | Kurulumdan sonra `pip freeze` ile `requirements.lock` olarak sabitlenir (jina `trust_remote_code=True` kullanır) |

## Karar kuralı (ölçümden önce yazıldı)

Karar seti: trmteb/msmarco-tr'den kurulan mini set, msmarco (200 soru).
Kural her reranker'a ayrı uygulanır. Fark = reranker - taban, nDCG@10.
Aralık: soru düzeyinde eşli bootstrap, 10.000 örnek, %95.
Ek süre: 50 adayı sıralamanın soru başına medyanı, ısınma hariç.
Donanım: [ölçümden önce doldur]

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
| 1–7 | Fazlar geldikçe eklenecek |

Faz 6 (Karar) bu dosyadaki karar kuralını okuyup uygular; kural orada yeniden yazılmaz.

## Riskler

- **Veri sızıntısı:** Reranker'lar MS MARCO ile eğitilmiş olabilir; ana setteki kazancı şişirebilir.
- **Çeviri metin:** Ana setin sonucu özgün Türkçeye birebir taşınmayabilir.
- **Kolay kontrol seti:** TQuAD'da 275 pasajdan 50 aday alınır; tavan yüksektir. Taban zaten yüksekse modeller arasındaki fark görünmez.
- **Süre:** Yetmezse önce jina, sonra TQuAD çıkar.
