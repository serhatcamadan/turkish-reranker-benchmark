Türkçe aramada reranker, eklediği gecikmeye değer mi? Tahmin etmek yerine ölçtüm.

Sonuç: Üç reranker da (bge-reranker-v2-m3, Türkçe ince ayarlısı, jina-reranker-v2) nDCG@10'u +0,056 ile +0,062 arasında artırdı ve Colab T4'te soru başına 123–295 ms ekledi.

Kararı sonuçtan ÖNCE yazdığım kurala göre verdim: kazanç en az 0,03, güven aralığının alt sınırı sıfırın üstünde, ek süre en çok 500 ms. Üçü de geçti.

Beni şaşırtan: Türkçe ince ayar ölçülebilir bir fark yaratmadı (−0,0025, aralık sıfırı kapsıyor).

Dürüst notlar:
• Ana set makine çevirisi, bozulan 5 sorunun 3'ü çeviri kaynaklı
• Yalnızca 200 soru, tek GPU
• Modellerin eğitiminde MS MARCO olabilir
• jina ticari kullanıma kapalı (CC-BY-NC-4.0)

Kod, veri üretimi ve tüm tablolar tekrar üretilebilir: GITHUB_REPO_LINKI
Ayrıntılı yazı: MEDIUM_YAZI_LINKI

#RAG #Türkçe #NLP #YapayZeka #Reranker
