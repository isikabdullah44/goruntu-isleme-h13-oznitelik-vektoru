# Öznitelik vektörleri: program çıktısı

5 görüntüden 40 ROI: 20 bıçak, 20 bıçak içermeyen bölge. ROI'lerin yeri `roi_*.png` dosyalarında (kırmızı bıçak, mavi diğer).

## Vektör boyutları

| Öznitelik | Boyut | İçerik |
|---|---|---|
| Renk histogramı | 48 | B, G, R kanallarının her biri 16 kutu |
| LBP histogramı | 59 | uniform LBP (58 uniform desen + 1 diğer) |
| HOG | 1764 | 64×64, 8×8 hücre, 2×2 hücrelik blok, 9 yön |
| Diğer | 12 | ortalama, std, çarpıklık, entropi, kenar yoğunluğu, Hu1, Hu2, Hu3, Hu4, Hu5, Hu6, Hu7 |
| Birleşik | 1883 | dördü, her biri L2 normalize |

ROI 0'ın diğer öznitelikleri: ortalama = 166.318, std = 80.996, çarpıklık = -0.226, entropi = 6.263, kenar yoğunluğu = 0.068, Hu1 = 2.377, Hu2 = 4.784, Hu3 = 10.116, Hu4 = 10.250, Hu5 = 20.437, Hu6 = 12.656, Hu7 = 21.279

ROI 0'ın görüntüsü, LBP kod görüntüsü, renk ve LBP histogramları: `ornek_roi.png`

## Ölçütlerin kontrolü

ROI 0 ile ROI 1'in renk histogramları: kesişim bizim 0.548575, OpenCV 0.548575; ki-kare bizim 0.298774, OpenCV (HISTCMP_CHISQR_ALT / 4) 0.298774.

## Yakınlık ölçütünün sınanması: değiştirilmiş ROI aslını buluyor mu?

Her ROI değiştirilip (karartma, gürültü, döndürme, küçültme) vektörü yeniden çıkarıldı. Bu vektöre 40 asıl ROI içinde en yakın olan kendi aslıysa doğru sayıldı. Hücrelerde 40 ROI'den kaçının aslını bulduğu yüzde olarak yazıyor; rastgele seçim %2 verir.

| Öznitelik | Ölçüt | Karartma (0,7·I) | Gürültü (σ = 10) | Döndürme 15° | Döndürme 90° | Ölçek ½ |
|---|---|---|---|---|---|---|
| Renk histogramı | Öklid | %12 | %95 | %98 | %100 | %100 |
| Renk histogramı | Kosinüs (1 - benzerlik) | %12 | %92 | %95 | %100 | %100 |
| Renk histogramı | Ki-kare | %15 | %100 | %98 | %100 | %100 |
| Renk histogramı | Kesişim (1 - kesişim) | %12 | %98 | %98 | %100 | %100 |
| LBP histogramı | Öklid | %88 | %10 | %42 | %30 | %68 |
| LBP histogramı | Kosinüs (1 - benzerlik) | %90 | %2 | %42 | %20 | %75 |
| LBP histogramı | Ki-kare | %100 | %10 | %48 | %18 | %98 |
| LBP histogramı | Kesişim (1 - kesişim) | %100 | %10 | %48 | %30 | %92 |
| HOG | Öklid | %100 | %95 | %52 | %0 | %100 |
| HOG | Kosinüs (1 - benzerlik) | %100 | %95 | %52 | %0 | %100 |
| HOG | Ki-kare | %100 | %90 | %58 | %0 | %100 |
| HOG | Kesişim (1 - kesişim) | %100 | %88 | %58 | %0 | %100 |
| Diğer (standart) | Öklid | %80 | %95 | %62 | %100 | %98 |
| Diğer (standart) | Kosinüs (1 - benzerlik) | %72 | %95 | %60 | %100 | %95 |
| Birleşik | Öklid | %100 | %100 | %78 | %82 | %100 |
| Birleşik | Kosinüs (1 - benzerlik) | %100 | %100 | %78 | %82 | %100 |

## Hangi öznitelik + ölçüt bıçakları ayırıyor?

- **1-NN doğruluğu:** her ROI'ye kendisi hariç en yakın ROI bulunur; sınıfı aynıysa doğru. İki sınıf eşit büyüklükte olduğu için rastgele tahmin yaklaşık %50 verir.
- **İç / arası oranı:** aynı sınıftaki ROI'ler arası ortalama uzaklık ÷ farklı sınıflar arası ortalama uzaklık. 1'den ne kadar küçükse sınıflar o kadar iyi ayrışıyor.

| Öznitelik | Ölçüt | 1-NN doğruluğu | İç / arası oranı |
|---|---|---|---|
| Renk histogramı | Öklid | %70.0 | 1.000 |
| Renk histogramı | Kosinüs (1 - benzerlik) | %60.0 | 0.996 |
| Renk histogramı | Ki-kare | %65.0 | 0.999 |
| Renk histogramı | Kesişim (1 - kesişim) | %70.0 | 0.992 |
| LBP histogramı | Öklid | %65.0 | 0.973 |
| LBP histogramı | Kosinüs (1 - benzerlik) | %60.0 | 1.008 |
| LBP histogramı | Ki-kare | %52.5 | 0.990 |
| LBP histogramı | Kesişim (1 - kesişim) | %65.0 | 0.978 |
| HOG | Öklid | %77.5 | 0.978 |
| HOG | Kosinüs (1 - benzerlik) | %77.5 | 0.962 |
| HOG | Ki-kare | %72.5 | 0.962 |
| HOG | Kesişim (1 - kesişim) | %77.5 | 0.969 |
| Diğer (standart) | Öklid | %45.0 | 1.000 |
| Diğer (standart) | Kosinüs (1 - benzerlik) | %50.0 | 1.020 |
| Birleşik | Öklid | %65.0 | 0.998 |
| Birleşik | Kosinüs (1 - benzerlik) | %65.0 | 0.999 |

En iyi sonuç: **HOG + Kosinüs (1 - benzerlik)** (1-NN %77.5, oran 0.962).

`uzaklik_matrisi_birlesik_kosinus.png`: birleşik vektörün kosinüs uzaklık matrisi. Önce bıçaklar, sonra diğer bölgeler sıralı; beyaz çizgiler iki grubu ayırıyor. Açık (sarı) hücre = yakın, koyu = uzak.
