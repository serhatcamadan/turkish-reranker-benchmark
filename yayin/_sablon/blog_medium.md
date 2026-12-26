# Türkçe RAG'de reranker gerçekten işe yarıyor mu?

*45.000 soru-pasaj çiftiyle yapılmış küçük, tekrar üretilebilir bir deney*

RAG hatlarında sık duyulan bir tavsiye var: önce bir embedding modeliyle çok sayıda aday pasaj getir, sonra bir reranker ile bu adayları yeniden sırala. Reranker her sorguya milisaniyeler ekliyor. Peki Türkçede bu bedel, getirdiği kazanca değiyor mu?

Cevabı tahmin etmek yerine ölçmek istedim. Bu bir ürün değil, küçük bir deney. Üstelik sonuç "değmez" çıksaydı da deneyi başarılı sayacaktım. Bunu baştan söylüyorum, çünkü deneyin asıl kuralı bu.

## Deney nasıl kuruldu

**Aynı 50 aday, üç reranker.** `multilingual-e5-base` embedding modeli her soru için en yakın 50 pasajı bir kez getirdi. Üç reranker da bu aynı 50 adayı yeniden sıraladı. Aday listesi sabit olduğu için sıralamadaki fark yalnızca reranker'dan geliyor.

**Üç reranker:**
- `bge-reranker-v2-m3` (yaygın çok dilli seçenek)
- Onun Türkçe ince ayarlısı
- `jina-reranker-v2` (farklı bir model ailesi)

**İki veri seti, ayrı raporlandı:**
- Ana set: MS MARCO'nun makine çevirisinden kurduğum {{n_msm}} soru ve {{corpus_msm}} pasaj.
- Kontrol seti: özgün Türkçe TQuAD'dan {{n_tq}} soru ve {{corpus_tq}} pasaj.

**Karar kuralı sonuçtan önce yazıldı.** Ölçüme başlamadan kuralı README'ye yazıp commit'ledim. Karar yalnızca ana sette verilir ve bir reranker "değer" sayılması için üç koşulun hepsi gerekir: nDCG@10 artışı en az {{min_gain}}, bu artışın %95 güven aralığının alt sınırı sıfırın üstünde ve soru başına ek süre (medyan) en çok {{max_ms}} ms. Eşikleri sonuç görüldükten sonra değiştirmedim.

**Ölçüm koşulları:** Colab Tesla T4, fp16, 50 çiftlik tek batch, en çok 512 token. Toplam {{n_pairs}} çift tek oturumda yaklaşık {{elapsed_min}} dakikada puanlandı. Güven aralıkları, soruları {{n_boot}} kez yeniden örnekleyen eşli bootstrap ile hesaplandı.

Bir de itiraf: ana set olarak planladığım hazır mini veri setine erişim isteğim reddedildi. Ölçümden önce, aynı çeviri kaynağından kendi mini setimi kurdum ve bunu README'de "düzeltme" olarak açıkça yazdım.

## Sonuç

Reranker'sız tabanın ana setteki nDCG@10 değeri {{base_msm}}. Üç reranker da bunu artırdı:

- **bge-reranker-v2-m3:** {{gain_bge_msm}} (%95 aralık {{lo_bge_msm}} … {{hi_bge_msm}}), soru başına medyan {{ms_bge_msm}} ms
- **bge Türkçe ince ayar:** {{gain_bgetr_msm}} (aralık {{lo_bgetr_msm}} … {{hi_bgetr_msm}}), {{ms_bgetr_msm}} ms
- **jina-reranker-v2:** {{gain_jina_msm}} (aralık {{lo_jina_msm}} … {{hi_jina_msm}}), {{ms_jina_msm}} ms

Üçü de üç koşulu sağladı ve kuralım gereği **DEĞER** sayıldı. Özgün Türkçe kontrol seti aynı yönü gösterdi: artışlar {{gain_min_tq}} ile {{gain_max_tq}} arasında ve aralıkların alt sınırları sıfırın üstünde.

![Reranker'ın nDCG kazancı ve ek gecikmesi](gain_vs_latency.png)

Bu sonucu abartmamak için iki ayrıntı:

**Kazancı az sayıda soru taşıyor.** Ana setteki {{n_msm}} sorunun {{n_same_bge}} tanesinde (yaklaşık %{{pct_same}}) reranker sıralamayı hiç değiştirmedi. {{n_better_bge}} soruda iyileşme, {{n_worse_bge}} soruda kötüleşme oldu. Taban zaten güçlü: ilk 50'de doğru pasajı bulma oranı (recall@50) {{recall50}}.

**Aralıklar geniş.** {{n_msm}} soruyla güven aralığı yaklaşık ±{{ci_half}} genişliğinde. Kuralım alt sınırın *sıfırın* üstünde olmasını istiyordu, {{min_gain}}'ün değil. Yani "kazanç en az {{min_gain}}" demek %95 güvenle mümkün değil. En düşük alt sınır jina'da: {{lo_jina_msm}}.

## Sürpriz: Türkçe ince ayar fark yaratmadı

Beklentim, Türkçe ince ayarlı modelin orijinalinden belirgin biçimde iyi olacağıydı. Ölçemedim. Ana sette fark {{ft_msm}} (aralık {{ft_msm_lo}} … {{ft_msm_hi}}), TQuAD'da {{ft_tq}} (aralık {{ft_tq_lo}} … {{ft_tq_hi}}). İki aralık da sıfırı kapsıyor ya da sıfıra dayanıyor. {{n_q_total}} sorunun yalnızca {{ft_diff_questions}} tanesinde iki model farklı sonuç verdi.

Bunun nedenini bilmiyorum. İnce ayar verisi (kartında adı geçen veri setine erişemedim) bu soru türünü kapsamıyor olabilir, ya da orijinal model zaten yeterince iyi olabilir. Bu veriyle ayırt edemem.

## Bozulan soruları okudum

Sayılar yalnızca ortalamayı anlatır. Ana sette en az bir reranker'ın tabana göre kötüleştirdiği {{deg_any}} soru vardı, {{deg_all3}} tanesini üç model birden bozdu. En çok bozulan beşini tek tek okudum (bunlar benim yorumum, ikinci bir değerlendirici yok):

- **"diem bankacılık tanımı başına":** Çeviri hatası. "Per diem" ters sırayla parçalanıp çevrilmiş. Modeller devlet seyahat harcırahıyla ilgili pasajı seçti.
- **"ne kabuklu çim tohumu nedir":** Çeviri tutarsızlığı. "Hulled" kelimesi soruda "kabuklu" diye çevrilmiş, doğru pasajda ise İngilizce kalmış.
- **"Dişlenmiş tanımı":** Çeviri kaynaklı belirsizlik ve model hatası karışımı. Yalnızca jina bozdu. "Dişi tavuk" tanımını öne aldı; "diş" ile "dişi" arasındaki yüzey benzerliğine kanmış gibi görünüyor.
- **"fmla size nasıl uygulanır":** Gerçek bir model hatası. BGE'ler genel bir giriş pasajını seçti. İlk bakışta "eksik etiket" sanmıştım, pasajın tamamını okuyunca uygunluk koşullarının orada olmadığını gördüm.
- **"Tam Sosyal Güvenlik Faydalarını Hangi Yaşta Toplayabilirim?":** Muhtemel eksik etiket. Modellerin öne aldığı pasaj "tam fayda için 67 yaşına kadar beklemek zorundadır" diyerek soruyu doğrudan yanıtlıyor, etiketli pasaj yaş vermiyor.

Beşte üçü çeviri kaynaklı. Kesilen pasaj ise ana sette hiç yoktu. Kontrol setinde bozulan {{deg_tq}} sorunun {{deg_tq_trunc}} tanesinde etiketli pasaj 512 token'ı aştı.

## Süre hakkında

Soru başına, 50 adayı sıralamanın medyan süresi ana sette: bge {{ms_bge_msm}} ms, Türkçe ince ayar {{ms_bgetr_msm}} ms, jina {{ms_jina_msm}} ms. En yavaş tek soru bile {{max_ms_all_msm}} ms'yi geçmedi, yani 500 ms sınırının altında kaldı.

Kontrol setinde süreler daha uzun: bge {{ms_bge_tq}} ms, jina {{ms_jina_tq}} ms. Pasajlar çok daha uzun ve batch en uzun çifte göre dolduruluyor. Kural gereği bu süre karar vermiyor, ama bir uyarı: pasaj uzunluğu süreyi doğrudan belirliyor.

İki not daha: Ana set ölçümünün ilk üçte biri ile son üçte biri arasında süre yaklaşık %20 arttı (bge {{drift_first}} ms'den {{drift_last}} ms'ye). GPU'nun ısınması ya da güç kısıtlaması olabilir, kanıtlayamadım. Ayrıca bu süre yalnızca reranker süresi; sorgu embedding'i, vektör araması ve ağ dahil değil.

## Bu deney neyi kanıtlamıyor

- **Makine çevirisi.** Ana set çeviri. Bozulan beş sorunun üçünde sorun çeviriydi. Sonuç özgün Türkçeye birebir taşınmayabilir.
- **Küçük örneklem.** {{n_msm}} ve {{n_tq}} soru. Reranker'ları birbiriyle karşılaştıracak gücüm yok; yalnızca her birini tabanla (ve BGE ile ince ayarını) karşılaştırdım.
- **Tek donanım.** Tek GPU, tek oturum. 500 ms sınırı bu donanıma göre anlamlı.
- **Olası veri sızıntısı.** BGE v2-m3'ün eğitim karışımı İngilizce MS MARCO'yu içeriyor, Türkçe ince ayar ondan türüyor, jina'nın eğitim verisi belgelenmemiş. Ana setteki kazanç şişmiş olabilir. Bunu ölçmedim.
- **Kolay havuz.** Dağıtıcı pasajları rastgele seçtim, zor negatif yok. Taban zaten yüksek ({{base_msm}}), kazanç alanı dar.

## Ne çıkarıyorum

Bu veri, bu donanım ve bu eşiklerle cevap: **evet, üç reranker da kuralımı sağladı**, ama kazanç küçük ve sağlam bir "kesin kazanç" iddiası için örneklem yetersiz. Daha önemlisi, kendi RAG hattınız için aynı yolu izleyebilirsiniz: aday listesini sabitleyin, 10 soruluk bir denemeyle toplam süreyi tahmin edin, karar eşiklerini sonuçtan önce yazın ve bozulan soruları tek tek okuyun. Bu deneyde en öğretici kısım, ortalamanın arkasındaki o beş soruydu.

## Kendiniz çalıştırın

Kodun tamamı, donmuş aday listesi, ham reranker skorları ve tüm tablolar repoda: **GITHUB_REPO_LINKI**

GPU gerektirmeyen adımlarla (veri üretimi, nDCG, bootstrap, grafik, karar) aynı rakamlara ulaşabilirsiniz. Ben bunu sıfırdan kurulmuş temiz bir ortamda, yalnızca repodaki girdilerle yeniden çalıştırıp doğruladım: veri, `results.csv`, özet tablo ve karar dosyalarının hepsi birebir aynı çıktı. Reranker puanlarını yeniden üretmek için GPU gerekir; süreler donanıma göre değişir.

**Lisans notları:** `bge-reranker-v2-m3` ve Türkçe ince ayarlısı Apache-2.0, `multilingual-e5-base` MIT. `jina-reranker-v2` **CC-BY-NC-4.0**: ticari kullanıma kapalı. Ana set MS MARCO lisansına tabi (araştırma amaçlı); `trmteb/tquad` kartında lisans belirtilmemiş.
