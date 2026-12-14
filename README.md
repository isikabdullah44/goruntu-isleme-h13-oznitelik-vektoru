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

İlk komut bütün ROI'lerin vektörlerini çıkarır, ölçütleri sınar ve sonuçları `sonuclar/rapor.md` dosyasına yazar. Görseller de `sonuclar/` klasörüne kaydedilir. İkinci komut verilen ROI'nin dört vektörünü yazdırır ve veri setinde ona en yakın ROI'yi bulur. Aşağıdaki sayılar rapordan alındı (OpenCV 5.1, NumPy 2.5).

LBP, HOG, diğer öznitelikler ve bütün yakınlık ölçütleri NumPy ile yazıldı. OpenCV yalnızca görüntü okuma, ölçekleme, Canny kenarları ve Hu momentleri için kullanılıyor. Böylece program OpenCV sürümüne bağlı bir sınıfa dayanmıyor; örneğin `HOGDescriptor` OpenCV 5'te ana modülden kaldırıldı.

## Veri ve ROI'ler

`veri/` klasöründe HUMS X-ray veri setinin (H5 ödevinde de kullanılan) `ThreatsRGB` klasöründen 5 görüntü ve her birinin etiket dosyası (`.xml`, Pascal VOC) var. Etiket dosyaları bıçakların kutularını veriyor.

- **20 bıçak ROI'si:** Etiket dosyalarındaki kutular.
- **20 bıçaksız ROI:** Her bıçak kutusu için hiçbir bıçakla çakışmayan, boş (beyaz) olmayan bir bölge. Önce aynı boyut deneniyor. Büyük bıçak kutularına yer kalmadıysa kutu aynı en-boy oranında küçültülüyor; vektörler normalize olduğu için boyut sonucu etkilemiyor. Aday bölgeler 8 piksellik ızgarada taranıyor, aralarından biri sabit tohumlu rastgele sayıyla seçiliyor, yani her çalıştırmada aynı bölgeler seçiliyor.

ROI'lerin yeri `sonuclar/roi_*.png` dosyalarında: kırmızı bıçak, mavi diğer.

## 1. Renk histogramı (48 boyut)

B, G ve R kanallarının her biri için 16 kutulu histogram; her kutu 16 parlaklık değerini kapsıyor. Her kanal kendi içinde normalize ediliyor, üç kanal arka arkaya ekleniyor: **48 boyutlu vektör**, toplamı 1.

- **Neden 256 yerine 16 kutu?** Komşu parlaklık değerleri (örneğin 120 ve 121) neredeyse aynı rengi gösteriyor. 256 kutuda ışıktaki küçük bir değişiklik bile pikselleri komşu kutulara kaydırıp iki benzer bölgeyi farklı gösterir.
- **Neden normalize?** Normalizasyon farklı büyüklükteki ROI'leri karşılaştırılabilir yapıyor: büyük ROI'de sayılar büyük, ama oranlar aynı.

Bu veri setinde renk anlamlı: X-ray tarayıcı malzemeyi renkle kodluyor (turuncu organik, yeşil karışık, mavi metal). `sonuclar/ornek_roi.png` bir bıçak ROI'sinin renk histogramını gösteriyor. B kanalı yüksek değerlerde toplanmış (mavi metal); G ve R kanallarının en üst kutusundaki tepe ise arka plandaki açık sarı zemin.

## 2. LBP, HOG ve diğer öznitelikler

**LBP histogramı (59 boyut).**
- Her piksel 8 komşusuyla karşılaştırılıyor. Komşu merkezden büyük ya da eşitse o bit 1 oluyor, 8 bit bir kod veriyor (0–255). Kod, pikselin çevresindeki yerel deseni anlatıyor: düz bölge, kenar, köşe, çizgi ucu.
- "Uniform" eşlemede çember boyunca en fazla iki kez 0↔1 değişen 58 desen kendi kutusunu alıyor, geri kalan bütün kodlar tek bir kutuda toplanıyor. Doğal görüntülerdeki desenlerin çoğu uniform olduğu için bilgi kaybı az, boyut 256'dan 59'a iniyor.
- LBP yalnızca büyüklük karşılaştırmasına dayanıyor, bu yüzden parlaklığın tümden artması ya da azalması kodu değiştirmiyor.

LBP kod görüntüsü ve histogramı `ornek_roi.png`'de.

**HOG (1764 boyut).**
1. ROI 64 × 64'e ölçekleniyor ve [−1, 0, 1] türev filtresiyle her pikselde yatay ve dikey gradyan hesaplanıyor.
2. Gradyan yönü 0–180° aralığında (işaretsiz) 9 kutuya bölünüyor. Her piksel, gradyan büyüklüğü kadar oyu en yakın iki yön kutusu arasında uzaklığa göre paylaştırıyor.
3. 8 × 8 piksellik her hücrede 9 kutulu bir histogram çıkıyor: 8 × 8 hücre.
4. 2 × 2 hücrelik bloklar birer hücre kaydırılarak geziliyor. Her blok L2-Hys ile normalize ediliyor: L2 normalize, 0,2'de kırp, tekrar normalize. Böylece ışık ve kontrast farkı azalıyor.
5. Boyut: 7 × 7 blok × 4 hücre × 9 yön = 1764.

HOG nesnenin kenar yapısını, yani şeklini anlatıyor. Bıçak gibi uzun ve düz kenarlı bir cisim belirli yönlerde güçlü gradyan verir.

**Diğer öznitelikler (12 boyut).**

| Öznitelik | Ne anlatıyor |
|---|---|
| Ortalama, standart sapma | Bölgenin parlaklığı ve kontrastı |
| Çarpıklık | Parlaklık dağılımı koyu tarafa mı açık tarafa mı yığılmış |
| Entropi | Gri seviye histogramının çeşitliliği: düz bölgede düşük, karmaşık bölgede yüksek |
| Kenar yoğunluğu | Canny kenar piksellerinin oranı |
| 7 Hu momenti | Parlaklık dağılımının şekli; öteleme, ölçek ve dönmeden bağımsız. Değerleri çok farklı büyüklükte olduğu için −işaret · log₁₀\|h\| ile ölçekleniyor |

Bu 12 değer farklı birimlerde: ortalama 0–255 arasında, kenar yoğunluğu 0–1 arasında. Doğrudan uzaklık hesaplansa büyük birimli olanlar sonucu belirlerdi. Bu yüzden her biri veri setindeki ortalaması çıkarılıp standart sapmasına bölünerek standartlaştırılıyor.

**Birleşik vektör (1883 boyut).** Dört vektör ayrı ayrı L2 normalize edilip arka arkaya ekleniyor. Normalizasyon olmasa 1764 boyutlu HOG diğerlerini bastırırdı; böylece her öznitelik türü uzaklığa eşit katkı veriyor.

## 3. Yakınlık ölçütleri

Dört ölçüt kendi kodumuzla yazıldı:

| Ölçüt | Formül | Ne zaman uygun |
|---|---|---|
| Öklid uzaklığı | √Σ (aᵢ − bᵢ)² | Genel; vektörün boyuna duyarlı |
| Kosinüs benzerliği | Σ aᵢbᵢ / (‖a‖ ‖b‖) | Yalnızca yöne bakıyor, boyu önemsemiyor |
| Ki-kare uzaklığı | ½ Σ (aᵢ − bᵢ)² / (aᵢ + bᵢ) | Histogramlar için. Farkı kutunun büyüklüğüne bölerek az dolu kutulardaki farkları da görünür kılıyor |
| Histogram kesişimi | Σ min(aᵢ, bᵢ) | Histogramlar için; ortak alan, 1 = aynı |

Ki-kare ve kesişim yalnızca negatif olmayan vektörlerde (renk, LBP, HOG) kullanılıyor; diğer ve birleşik vektörler standartlaştırma yüzünden negatif değer içeriyor. Değerlendirmede bütün ölçütler uzaklığa çevriliyor: kosinüs ve kesişim için 1 − değer.

**Doğruluk kontrolü.** Kendi kesişim ve ki-kare fonksiyonlarımız OpenCV'nin `compareHist` sonucuyla (`HISTCMP_INTERSECT` ve `HISTCMP_CHISQR_ALT / 4`) karşılaştırıldı. İki ROI'nin renk histogramlarında altı basamağa kadar aynı değeri veriyorlar: kesişim 0,548575, ki-kare 0,298774.

### Deney 1: Değiştirilmiş ROI aslını buluyor mu?

Bir yakınlık ölçütünden beklenen, aynı içeriğe sahip iki görüntüyü çekim koşulu değişse de yakın bulmasıdır. Bunu sınamak için her ROI beş biçimde değiştirilip vektörü yeniden çıkarıldı. Bu vektöre 40 asıl ROI içinde en yakın olan kendi aslıysa sonuç doğru sayıldı. Rastgele seçim %2–3 verir. Tablonun tamamı (16 satır) `rapor.md`'de; aşağıda her öznitelikten bir satır var:

| Öznitelik, ölçüt | Karartma (0,7·I) | Gürültü (σ = 10) | Döndürme 15° | Döndürme 90° | Ölçek ½ |
|---|---|---|---|---|---|
| Renk histogramı, ki-kare | %15 | %100 | %98 | %100 | %100 |
| LBP histogramı, ki-kare | %100 | %10 | %48 | %18 | %98 |
| HOG, ki-kare | %100 | %90 | %58 | **%0** | %100 |
| Diğer, Öklid | %80 | %95 | %62 | %100 | %98 |
| Birleşik, kosinüs | %100 | %100 | %78 | %82 | %100 |

Her öznitelik farklı bir değişikliğe dayanıklı, ve sonuçlar nasıl hesaplandıklarıyla açıklanıyor:

- **Renk histogramı karartmada çöküyor (%12–15).** Bütün pikseller daha düşük kutulara kayıyor, histogram baştan değişiyor. Buna karşılık döndürme ve küçültmeden hiç etkilenmiyor, çünkü histogram pikselin nerede olduğuna bakmıyor.
- **LBP karartmaya tam dayanıklı (%100), gürültüde çöküyor (%2–10).** Karartma piksellerin sırasını değiştirmiyor, yani komşu ile merkez arasındaki "büyük mü" karşılaştırmaları aynı kalıyor. X-ray görüntülerindeki geniş düz bölgelerde ise komşu pikseller neredeyse eşit. Küçük bir gürültü bile bu karşılaştırmaların yarısını değiştiriyor. Döndürmede de bozuluyor: 90° döndürünce her desenin bitleri kayıyor ve desen başka bir kutuya düşüyor. Döndürmeden bağımsız LBP varyantı ("rotation invariant uniform") bunu çözer.
- **HOG 90° döndürmede hiçbir ROI'yi bulamıyor (%0).** Gradyan yönleri 90° kayıyor, hücreler de başka konumlara taşınıyor; HOG tamamen konuma ve yöne bağlı bir öznitelik. Bu yüzden 15°'de bile yarı yarıya başarısız. Karartma ve küçültmeden ise blok normalizasyonu sayesinde etkilenmiyor.
- **Diğer öznitelikler 90° döndürmede %100.** Hu momentleri dönmeden bağımsız olacak şekilde tanımlı. Karartmada düşüyor, çünkü ortalama ve sapma da bu vektörün parçası.
- **Birleşik vektör en dengeli.** Hiçbir değişiklikte %78'in altına düşmüyor. Bir özniteliğin bozulduğu yerde diğerleri onu taşıyor.

**Hangi ölçüt?** Histogram vektörlerinde ki-kare ve kesişim, Öklid ve kosinüsten belirgin biçimde daha iyi. Örneğin LBP'de küçültme sonrası ki-kare %98 bulurken Öklid %68 buluyor. Histogramda birkaç büyük kutu toplamın çoğunu oluşturur. Öklid'de küçük kutulardaki anlamlı farklar bu büyük kutuların yanında kaybolur; ki-kare her farkı kutunun büyüklüğüne bölerek bunu dengeliyor. Birleşik vektörde Öklid ile kosinüs tamamen aynı sonucu veriyor. Bu tesadüf değil: dört parça ayrı ayrı normalize edildiği için her birleşik vektörün boyu 2, ve boyu sabit vektörlerde Öklid uzaklığı kosinüs benzerliğinden doğrudan hesaplanabiliyor (‖a − b‖² = 8 − 2 a·b).

**Önerilen ölçüt: histogramlar için ki-kare uzaklığı, birleşik vektör için kosinüs benzerliği.**

### Deney 2: Bıçak ve bıçaksız bölgeler ayrışıyor mu?

Her ROI'ye kendisi hariç en yakın ROI bulunuyor; ikisi aynı sınıftansa (bıçak/diğer) doğru sayılıyor (1-NN). Sınıflar eşit büyüklükte (20 ve 20), yani rastgele tahmin yaklaşık %50 verir. İkinci ölçü, aynı sınıftaki ROI'ler arası ortalama uzaklığın farklı sınıflar arası ortalama uzaklığa oranı: 1'den ne kadar küçükse sınıflar o kadar ayrışık.

| Öznitelik | En iyi ölçüt | 1-NN doğruluğu | İç / arası oranı |
|---|---|---|---|
| HOG | kosinüs | %77,5 | 0,962 |
| Renk histogramı | Öklid / kesişim | %70 | 0,99–1,00 |
| LBP histogramı | Öklid / kesişim | %65 | 0,97–0,98 |
| Birleşik | Öklid / kosinüs | %65 | 1,00 |
| Diğer | kosinüs | %50 | 1,02 |

Ayrım zayıf. En iyisi HOG: bıçak şekli kenar yönleriyle tanımlandığı için anlaşılır. Diğer öznitelikler rastgele düzeyde. Oranların hepsi 1'e çok yakın, yani bir bıçak öteki bıçaklara, bıçaksız bölgelere olduğundan pek de yakın değil. Bunun nedeni ROI'lerde görülüyor (`roi_image_0_236.png`, `roi_image_0_240.png`):

- **Bıçaksız bölgeler de metal dolu.** Bavul kolları, çubuklar ve vidalar X-ray'de bıçaklar gibi mavi görünüyor.
- **Bıçak ROI'leri bıçaktan çok arka plan içeriyor.** Bıçaklar farklı açılarda duruyor; çapraz duran ince bir bıçağın kutusunun büyük kısmı bavulun içi. Birçok bıçak kutusu da birbirinin üstüne biniyor.
- **ROI'nin tamamına bakan bir histogram bu durumda nesneyi değil sahneyi anlatıyor.**

Bu deney, öznitelik vektörünün tek başına bir sınıflandırıcı olmadığını gösteriyor: bıçak tespiti için ROI'nin nesneye sıkı oturması (ya da segmentasyon), dönmeden bağımsız öznitelikler ve eğitilmiş bir sınıflandırıcı gerekir.

`uzaklik_matrisi_birlesik_kosinus.png` birleşik vektörün kosinüs uzaklık matrisi: önce bıçaklar, sonra diğer bölgeler sıralı, beyaz çizgiler iki grubu ayırıyor. Açık (sarı) hücre yakın, koyu hücre uzak demek. Sol üst ve sağ alt bloklar köşegen dışındaki bloklardan belirgin biçimde açık değil; yukarıdaki sonuç bu görselde de görülüyor.
