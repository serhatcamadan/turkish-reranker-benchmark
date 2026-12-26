# Yayın öncesi kontrol listesi

Bu klasör, Medium yazısı ve LinkedIn gönderisi için hazır belgeleri içerir. Metinlerdeki sayılar elle yazılmadı: `src/build_docs.py` şablonlardaki (`_sablon/`) yer tutucuları `results/` altındaki CSV'lerden doldurur.

| Dosya | Ne |
|---|---|
| `blog_medium.md` | Medium yazısı (Türkçe). Tablo içermez, çünkü Medium markdown tablosu göstermez. |
| `linkedin_gonderi.md` | LinkedIn gönderi metni (düz metin). Yanına `gain_vs_latency.png` eklenecek. |
| `gain_vs_latency.png` | Tek grafik (`results/` altındakinin kopyası). |
| `sayilar.csv` | Belgelerde kullanılan her sayı: anahtar, değer, kaynak dosya. |
| `_sayi_denetimi.txt` | Otomatik sayı denetiminin son çıktısı. |
| `_sablon/` | Üretim şablonları. Metni değiştirmek için bunları düzenle, sonra `python src/build_docs.py` çalıştır. |

## 7.3 Kontrol sonuçları

**Sayılar CSV ile aynı mı?** Evet, iki katmanlı denetim:
1. Blog ve LinkedIn metnindeki her sayı şablonda yer tutucudur ve CSV'den gelir (`sayilar.csv`).
2. `python src/build_docs.py` ayrıca blog, LinkedIn ve iki README'deki (Türkçe ve İngilizce sayı biçimiyle) **bütün** sayısal ifadeleri izin verilen sayılar kümesiyle karşılaştırır. Son çalıştırmada eşleşmeyen sayı: 0 (`_sayi_denetimi.txt`). Denetleyicinin gerçekten hata yakaladığı, kasıtlı bozulmuş üç sayıyla (+0,063, 301 ms, %85) sınandı: üçü de işaretlendi.

Denetleyicinin göremediği, **elle doğrulanan** sayılar (CSV'de yok, kaynak notları `src/build_docs.py` içinde):
- 52.799 etiketli test sorusu, 21.408 çözülemeyen soru, 31.459 kalan aday: `trmteb/msmarco-tr` test split'inden yeniden sayılarak doğrulandı.
- "Etiketlerin yaklaşık %40'ı korpusta yok": train, dev, test için ölçülen oran %40,3 ile %40,6 arası.
- Sürüm numaraları (sürücü, torch, transformers): `results/full_run_meta.json` ve Colab çıktısı.

**Lisans notları var mı?** Evet. README'de tablo, blogda "Lisans notları" paragrafı, LinkedIn'de jina uyarısı. Eksik/belirsiz olan: `trmteb/tquad` kartında lisans yazmıyor, bu da belgelerde olduğu gibi belirtildi.

**"Başkası repoyla aynı nDCG'yi alabiliyor mu?" (BİTTİ koşulu)** Evet, GPU gerektirmeyen yol için. Temiz bir klasöre yalnızca repodaki girdiler (kod, `candidates.parquet`, `full_scores.csv`, `full_times.csv`) kopyalandı; yeni bir Python 3.11 ortamına `requirements-analysis.txt` kuruldu; veri sıfırdan indirilip üretildi. Veri dosyaları, `results.csv`, `summary.csv`, `finetune_effect.csv` ve `decision.csv` orijinallerle birebir aynı çıktı. **Test edilmeyenler:** aday listesini başka donanımda yeniden üretmek ve reranker skorlarını başka bir GPU'da yeniden hesaplamak. Belgeler bunu açıkça söylüyor.

## Yayınlamadan önce SENİN yapacakların

1. **Yer tutucuları doldur.** Belgelerde iki yer tutucu var:
   - `GITHUB_REPO_LINKI`: `README.md` (İngilizce) ve `README.tr.md` (Türkçe) içindeki çalıştırma adımlarında, blogda ve LinkedIn'de.
   - `MEDIUM_YAZI_LINKI`: yalnızca LinkedIn'de (yazıyı yayınladıktan sonra).
   Bu yer tutucuları şablonlarda (`_sablon/`) değiştirip `build_docs.py`'yi çalıştırabilir, ya da üretilen dosyalarda doğrudan değiştirebilirsin. README'lerdekini (ikisinde de) elle değiştir.
2. **Repoyu hazırla.** Commit'lerin hepsi atıldı mı (`git status` temiz olmalı)? Repo herkese açık mı? `data/` klasörü bilerek commit dışı (herkes `data.py` ile üretir), ama `data/candidates.parquet` commit'li olmalı.
3. **Medium:** Yazıyı yapıştırdıktan sonra `gain_vs_latency.png`'yi bu klasörden elle yükle (görsel yolu Medium'da çalışmaz). Başlık ve alt başlık biçimlerini kontrol et. Yazıda geri tırnaklı (`böyle`) model adları var; Medium'da satır içi kod biçimi yoksa bunları düz metne çevir.
4. **LinkedIn:** Gönderiye `gain_vs_latency.png`'yi ekle. Metin yaklaşık 860 karakter. Bağlantıyı yorumlara taşımak erişimi artırabilir, ama bu bir tercih.
5. **Yapay zekâ yardımı notu (tercihe bağlı).** Kod ve metnin hazırlanmasında yapay zekâ asistanı kullandıysan, yazıya bir cümleyle belirtmek şeffaflık açısından iyi olur. Belgelerde bu cümle yok; metin birinci tekil şahıs ("ben") ile yazıldı, bunu kendi anlatımına göre düzenle.

## Yayın sırası (önerim)

1. GitHub: tüm commit'leri push et, README'deki bağlantıyı ve grafiği kontrol et.
2. Medium: yazıyı yayınla, bağlantısını al.
3. LinkedIn: `MEDIUM_YAZI_LINKI`'ni doldurup gönderiyi paylaş.

## Yorumlarda gelebilecek itirazlar (hazırlıklı ol)

- *"Makine çevirisiyle ölçmek geçerli mi?"* Belgelerde açıkça yazıyor: 5 hatanın 3'ü çeviri kaynaklı. Kontrol seti (özgün Türkçe) aynı yönü gösterdi ama o set kolay ve küçük.
- *"Sızıntı yok mu?"* BGE v2-m3'ün eğitim verisinde MS MARCO var. Bunu ölçmedim, belgelerde "şişmiş olabilir" olarak yazıldı.
- *"Neden jina BGE'den hızlı?"* Karşılaştırma yapılmadı. Jina daha küçük bir model ve bu deney reranker'ları birbirleriyle istatistiksel olarak karşılaştıracak güçte değil. "Jina daha iyi/kötü" iddiasında bulunma.
- *"Eşikleri neden sen seçtin?"* Eşikler sonuçtan önce yazıldı ve commit'lendi; commit geçmişi bunu gösteriyor (`git log`, Faz 0).
