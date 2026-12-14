# Görüntü İşleme H13: Öznitelik Vektörü Oluşturma

Python 3, OpenCV ve NumPy.

## Ödev maddeleri

1. Resmin belli bir bölgesinde (ROI, Region of Interest) elde edilen renk histogramını bir öznitelik vektörü haline getirmek.
2. ROI'de elde edilen LBP histogramını, HOG'u ve diğer öznitelikleri birer öznitelik vektörü haline getirmek.
3. İki öznitelik vektörünün birbirine yakınlığını ölçecek bir ölçütü yazıp gerçeklemek.

## Çalıştırma

```
pip install -r requirements.txt
python oznitelik_vektoru.py                            # veri setindeki bütün ROI'ler
python oznitelik_vektoru.py --roi resim.jpg x y w h    # tek bir ROI
```

İlk komut bütün ROI'lerin vektörlerini çıkarır, ölçütleri karşılaştırır ve sonuçları `sonuclar/rapor.md` dosyasına yazar. Görseller de `sonuclar/` klasörüne kaydedilir. İkinci komut verilen ROI'nin dört vektörünü yazdırır ve veri setinde ona en yakın ROI'yi bulur.

## Veri ve ROI'ler

`veri/` klasöründe HUMS X-ray veri setinin (H5 ödevinde de kullanılan) `ThreatsRGB` klasöründen 5 görüntü ve her birinin etiket dosyası (`.xml`, Pascal VOC) var. Etiket dosyaları bıçakların kutularını veriyor. Toplam 20 bıçak kutusu var.

Bu veri seti seçildi, çünkü ROI'ler hazır ve etiketli. Böylece "iki vektör birbirine yakın mı" sorusunun doğru cevabını biliyoruz: iki bıçak birbirine, bir bıçak ile bıçak olmayan bir bölgeden daha yakın olmalı.

- **Bıçak ROI'leri:** Etiket dosyalarındaki kutular.
- **Diğer ROI'ler:** Her bıçak kutusu için aynı boyutta, hiçbir bıçakla çakışmayan ve boş (beyaz) olmayan bir bölge. Aday bölgeler 8 piksellik ızgarada taranıyor, aralarından biri sabit tohumlu rastgele sayıyla seçiliyor, yani her çalıştırmada aynı bölgeler seçiliyor.

ROI'lerin yeri `sonuclar/roi_*.png` dosyalarında: kırmızı bıçak, mavi diğer.

## 1. Renk histogramı

B, G ve R kanallarının her biri için 16 kutulu histogram. Her kutu 16 parlaklık değerini kapsıyor (256 / 16). Her kanal kendi içinde normalize ediliyor, üç kanal arka arkaya ekleniyor: **48 boyutlu vektör**, toplamı 1.

256 yerine 16 kutu seçildi, çünkü komşu parlaklık değerleri (örneğin 120 ve 121) neredeyse aynı rengi gösteriyor. 256 kutuda, ışıktaki küçük bir değişiklik bile pikselleri komşu kutulara kaydırıp iki benzer bölgeyi farklı gösterir. Normalizasyon ise farklı büyüklükteki ROI'leri karşılaştırılabilir yapıyor: büyük ROI'de sayılar büyük, ama oranlar aynı.

Bu veri setinde renk anlamlı: X-ray tarayıcı malzemeyi renkle kodluyor (turuncu organik, yeşil karışık, mavi metal). Bıçak ROI'lerinde mavi ağırlıkta olması bekleniyor.

## 2. LBP, HOG ve diğer öznitelikler

**LBP histogramı (59 boyut).** Her piksel 8 komşusuyla karşılaştırılıyor. Komşu merkezden büyük ya da eşitse o bit 1 oluyor, 8 bit bir kod veriyor (0–255). Kod pikselin çevresindeki yerel deseni anlatıyor: düz bölge, kenar, köşe, çizgi ucu. "Uniform" eşlemede çember boyunca en fazla iki kez 0↔1 değişen 58 desen kendi kutusunu alıyor, geri kalan bütün kodlar tek bir kutuda toplanıyor. Doğal görüntülerdeki desenlerin büyük çoğunluğu uniform olduğu için bilgi kaybı az, boyut 256'dan 59'a iniyor. LBP yalnızca büyüklük karşılaştırmasına dayandığı için parlaklığın tümden artması ya da azalması kodu değiştirmiyor. LBP kod görüntüsü ve histogramı `ornek_roi.png`'de.

**HOG (1764 boyut).** ROI 64 × 64'e ölçekleniyor ve 8 × 8 piksellik hücrelere bölünüyor. Her hücrede gradyan yönlerinin 9 kutulu histogramı çıkarılıyor; her piksel oyunu gradyan büyüklüğü kadar veriyor. 2 × 2 hücrelik bloklarda histogramlar normalize ediliyor, böylece ışık ve kontrast farkı azalıyor. 7 × 7 blok × 4 hücre × 9 yön = 1764 boyut. HOG nesnenin kenar yapısını, yani şeklini anlatıyor. Bıçak gibi uzun ve düz kenarlı bir cisim belirli yönlerde güçlü gradyan verir. Hesap OpenCV'nin `HOGDescriptor` sınıfıyla yapılıyor.

**Diğer öznitelikler (12 boyut).**

| Öznitelik | Ne anlatıyor |
|---|---|
| Ortalama, standart sapma | Bölgenin parlaklığı ve kontrastı |
| Çarpıklık | Parlaklık dağılımı koyu mu açık tarafa mı yığılmış |
| Entropi | Gri seviye histogramının çeşitliliği: düz bölgede düşük, karmaşık bölgede yüksek |
| Kenar yoğunluğu | Canny kenar piksellerinin oranı |
| 7 Hu momenti | Parlaklık dağılımının şekli; öteleme, ölçek ve dönmeden bağımsız. Değerleri çok farklı büyüklükte olduğu için −işaret · log₁₀\|h\| ile ölçekleniyor. |

Bu 12 değer farklı birimlerde: ortalama 0–255 arasında, kenar yoğunluğu 0–1 arasında. Doğrudan uzaklık hesaplansa büyük birimli olanlar sonucu belirler. Bu yüzden her biri veri setindeki ortalaması çıkarılıp standart sapmasına bölünerek standartlaştırılıyor.

**Birleşik vektör.** Dört vektör ayrı ayrı L2 normalize edilip arka arkaya ekleniyor. Normalizasyon olmasa 1764 boyutlu HOG diğerlerini bastırırdı. Böylece her öznitelik türü uzaklığa eşit katkı veriyor.

## 3. Yakınlık ölçütleri

Dört ölçüt kendi kodumuzla yazıldı:

| Ölçüt | Formül | Ne zaman uygun |
|---|---|---|
| Öklid uzaklığı | √Σ (aᵢ − bᵢ)² | Genel; vektörün boyuna duyarlı |
| Kosinüs benzerliği | Σ aᵢbᵢ / (‖a‖ ‖b‖) | Yalnız yöne bakar, boyu önemsemez. Farklı ölçekli birleşik vektör için uygun. |
| Ki-kare uzaklığı | ½ Σ (aᵢ − bᵢ)² / (aᵢ + bᵢ) | Histogramlar için. Farkı kutunun büyüklüğüne bölerek az dolu kutulardaki farkları da görünür kılar. |
| Histogram kesişimi | Σ min(aᵢ, bᵢ) | Histogramlar için; ortak alan, 1 = aynı |

Ki-kare ve kesişim yalnızca negatif olmayan histogram vektörlerinde (renk, LBP, HOG) kullanılıyor. Diğer ve birleşik vektörler standartlaştırma yüzünden negatif değer içeriyor. Değerlendirmede bütün ölçütler uzaklığa çevriliyor: kosinüs ve kesişim için 1 − değer. Kesişim ve ki-kare ayrıca OpenCV'nin `compareHist` sonucuyla (`HISTCMP_INTERSECT` ve `HISTCMP_CHISQR_ALT / 4`) karşılaştırılarak kontrol ediliyor. Sonuç `rapor.md`'de.

**Hangi ölçüt?** Histogram vektörleri (renk, LBP) için ki-kare, birleşik vektör için kosinüs benzerliği önerilir:

- **Ki-kare:** Histogramda birkaç büyük kutu toplamın çoğunu oluşturur. Öklid uzaklığında küçük kutulardaki anlamlı farklar bu büyük kutuların yanında kaybolur. Ki-kare her farkı kutunun büyüklüğüne bölerek bunu dengeler.
- **Kosinüs:** Birleşik vektör farklı türde parçalardan oluşuyor. Kosinüs vektörün boyunu değil yönünü karşılaştırdığı için parçaların ölçek farkından etkilenmiyor.

**Ölçütlerin ne kadar iyi ayırdığı.** Her öznitelik ve ölçüt çifti için iki sayı hesaplanıyor:

- **1-NN doğruluğu:** Her ROI'ye kendisi hariç en yakın ROI bulunuyor; ikisi aynı sınıftansa (bıçak/diğer) doğru sayılıyor. Rastgele tahmin %50 civarında olur.
- **İç / arası oranı:** Aynı sınıftaki ROI'ler arası ortalama uzaklığın farklı sınıflar arası ortalama uzaklığa oranı. 1'den ne kadar küçükse sınıflar o kadar ayrışık.

Tablo ve en iyi öznitelik–ölçüt çifti `rapor.md`'de.

Bazı öznitelikler bu veri setinde dezavantajlı olabilir. Bıçaklar farklı açılarda durduğu için HOG gibi yöne duyarlı bir öznitelik, aynı türden iki nesneyi bile farklı gösterebilir. Renk ve LBP histogramları ise dönmeden etkilenmiyor. Birleşik vektörün kosinüs uzaklık matrisi `uzaklik_matrisi_birlesik_kosinus.png`'de: bıçaklar ve diğer bölgeler ayrı gruplanmış, koyu hücre yakın demek. Sol üst ve sağ alt bloklar köşegen dışındaki bloklardan koyuysa vektör iki sınıfı ayırıyor demektir.
