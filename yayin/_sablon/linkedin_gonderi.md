Türkçe aramada reranker, eklediği gecikmeye değer mi? Tahmin etmek yerine ölçtüm.

Sonuç: Üç reranker da (bge-reranker-v2-m3, Türkçe ince ayarlısı, jina-reranker-v2) nDCG@10'u {{gain_min_msm}} ile {{gain_max_msm}} arasında artırdı ve Colab T4'te soru başına {{ms_min_msm}}–{{ms_max_msm}} ms ekledi.

Kararı sonuçtan ÖNCE yazdığım kurala göre verdim: kazanç en az {{min_gain}}, güven aralığının alt sınırı sıfırın üstünde, ek süre en çok {{max_ms}} ms. Üçü de geçti.

Beni şaşırtan: Türkçe ince ayar ölçülebilir bir fark yaratmadı ({{ft_msm}}, aralık sıfırı kapsıyor).

Dürüst notlar:
• Ana set makine çevirisi, bozulan 5 sorunun 3'ü çeviri kaynaklı
• Yalnızca {{n_msm}} soru, tek GPU
• Modellerin eğitiminde MS MARCO olabilir
• jina ticari kullanıma kapalı (CC-BY-NC-4.0)

Kod, veri üretimi ve tüm tablolar tekrar üretilebilir: GITHUB_REPO_LINKI
Ayrıntılı yazı: MEDIUM_YAZI_LINKI

#RAG #Türkçe #NLP #YapayZeka #Reranker
