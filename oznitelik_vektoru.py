"""
Goruntu Isleme - Hafta 13: Oznitelik Vektoru Olusturma

Kurulum:     pip install -r requirements.txt
Calistirma:
  python oznitelik_vektoru.py                          veri setindeki butun ROI'ler, rapor sonuclar/rapor.md
  python oznitelik_vektoru.py --roi resim.jpg x y w h  tek bir ROI'nin vektorleri ve veri setinde ona en yakin ROI

Veri: HUMS X-ray veri setinin ThreatsRGB klasorunden 5 goruntu ve bicak kutularini veren etiket dosyalari (veri/).
Bicak kutulari ve ayni boyutta bicak icermeyen bolgeler ROI olarak alinir. Her ROI icin
1) renk histogrami, 2) LBP histogrami, HOG ve diger oznitelikler vektor haline getirilir,
3) kendi yazdigimiz yakinlik olcutleriyle vektorlerin bicaklari digerlerinden ne kadar iyi ayirdigi olculur.
"""

import glob
import os
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np

VERI = "veri"
SONUC = "sonuclar"

rapor = []


def yaz(satir=""):
    print(satir)
    rapor.append(satir)


# ---------------------------------------------------------------- 1) renk histogrami


def renk_histogrami(roi, kutu=16):
    """B, G, R kanallarinin her biri icin 'kutu' araliklik histogram (256 / 16 = 16 deger bir kutuda).
    Her kanal kendi icinde normalize edilir, uc kanal arka arkaya eklenir: 3 x 16 = 48 boyutlu vektor."""
    adim = 256 // kutu
    parcalar = []
    for c in range(3):
        h = np.bincount((roi[:, :, c] // adim).ravel(), minlength=kutu).astype(np.float64)
        parcalar.append(h / h.sum())
    return np.concatenate(parcalar) / 3  # toplam 1


# ---------------------------------------------------------------- 2) LBP, HOG ve diger oznitelikler


def lbp_kodlari(gri):
    """3x3 LBP: her pikselin 8 komsusu saat yonunde dolasilir, komsu >= merkez ise o bit 1 olur."""
    g = gri.astype(np.int16)
    m = g[1:-1, 1:-1]
    komsular = [g[:-2, :-2], g[:-2, 1:-1], g[:-2, 2:], g[1:-1, 2:], g[2:, 2:], g[2:, 1:-1], g[2:, :-2], g[1:-1, :-2]]
    kod = np.zeros(m.shape, np.int32)
    for i, k in enumerate(komsular):
        kod |= (k >= m).astype(np.int32) << i
    return kod


def _uniform_tablosu():
    """8 bitlik kodu 'uniform' LBP kutusuna esler. Cember boyunca en fazla 2 kez 0-1 degisimi olan
    58 desen (duz bolge, kenar, kose, cizgi ucu) kendi kutusunu alir, geri kalanlar tek bir kutuda toplanir."""
    tablo = np.full(256, 58, np.int32)
    sira = 0
    for kod in range(256):
        bitler = [(kod >> i) & 1 for i in range(8)]
        gecis = sum(bitler[i] != bitler[(i + 1) % 8] for i in range(8))
        if gecis <= 2:
            tablo[kod] = sira
            sira += 1
    return tablo


UNIFORM = _uniform_tablosu()


def lbp_histogrami(gri):
    """uniform LBP histogrami: 59 boyutlu, toplami 1"""
    h = np.bincount(UNIFORM[lbp_kodlari(gri)].ravel(), minlength=59).astype(np.float64)
    return h / h.sum()


def hog_vektoru(gri, boyut=64, hucre=8, blok=2, yon=9):
    """HOG (Dalal & Triggs), NumPy ile:
    1) ROI 64x64'e olceklenir, [-1, 0, 1] turev filtresiyle gx ve gy hesaplanir.
    2) Her pikselin gradyan yonu 0-180 derece (isaretsiz) araliginda; 9 yon kutusuna, buyuklugu kadar oy verir.
       Oy, komsu iki kutu arasinda uzakliga gore bolunur (dogrusal interpolasyon).
    3) 8x8 hucrelerin her birinde 9 kutulu histogram: 8 x 8 hucre.
    4) 2x2 hucrelik bloklar birer hucre kaydirilarak gezilir; her blok L2-Hys ile normalize edilir
       (L2 normalize, 0.2'de kirp, tekrar normalize). Boylece isik ve kontrast farki azalir.
    Boyut: 7 x 7 blok x 4 hucre x 9 yon = 1764"""
    g = cv2.resize(gri, (boyut, boyut), interpolation=cv2.INTER_AREA).astype(np.float64)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    buyukluk = np.hypot(gx, gy)
    aci = np.rad2deg(np.arctan2(gy, gx)) % 180

    genislik = 180 / yon
    konum = aci / genislik - 0.5          # kutu merkezleri 10, 30, ..., 170 derece
    alt = np.floor(konum).astype(int)
    oran = konum - alt
    alt_kutu, ust_kutu = alt % yon, (alt + 1) % yon

    n = boyut // hucre
    hist = np.zeros((n, n, yon))
    hy, hx = np.indices(g.shape) // hucre
    np.add.at(hist, (hy, hx, alt_kutu), buyukluk * (1 - oran))
    np.add.at(hist, (hy, hx, ust_kutu), buyukluk * oran)

    bloklar = []
    for i in range(n - blok + 1):
        for j in range(n - blok + 1):
            v = hist[i: i + blok, j: j + blok].ravel()
            v = v / np.sqrt((v * v).sum() + 1e-6)
            v = np.minimum(v, 0.2)
            bloklar.append(v / np.sqrt((v * v).sum() + 1e-6))
    return np.concatenate(bloklar)


DIGER_ADLARI = ["ortalama", "std", "çarpıklık", "entropi", "kenar yoğunluğu"] + [f"Hu{i + 1}" for i in range(7)]


def diger_oznitelikler(gri):
    """parlaklik istatistikleri, kenar yogunlugu ve 7 Hu momenti: 12 boyut"""
    g = gri.astype(np.float64)
    ort, std = g.mean(), g.std()
    carpiklik = ((g - ort) ** 3).mean() / (std ** 3 + 1e-9)
    p = np.bincount(gri.ravel(), minlength=256) / gri.size
    p = p[p > 0]
    entropi = -(p * np.log2(p)).sum()
    kenar = (cv2.Canny(gri, 50, 150) > 0).mean()
    hu = cv2.HuMoments(cv2.moments(gri)).flatten()
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)  # Hu momentleri cok farkli buyuklukte, log olcegine alinir
    return np.concatenate([[ort, std, carpiklik, entropi, kenar], hu])


def vektorler(img, kutu):
    x, y, w, h = kutu
    return vektorler_roi(img[y: y + h, x: x + w])


def vektorler_roi(roi):
    """bir ROI'nin (renkli, BGR) dort oznitelik vektoru"""
    gri = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    return {
        "renk": renk_histogrami(roi),
        "lbp": lbp_histogrami(gri),
        "hog": hog_vektoru(gri),
        "diger": diger_oznitelikler(gri),
    }


# ---------------------------------------------------------------- 3) yakinlik olcutleri


def l1(v):
    return v / (v.sum() + 1e-12)


def l2(v):
    return v / (np.linalg.norm(v) + 1e-12)


def oklid(a, b):
    """Oklid uzakligi: sqrt(toplam (a - b)^2). 0 = ayni."""
    return float(np.sqrt(((a - b) ** 2).sum()))


def kosinus_benzerligi(a, b):
    """iki vektor arasindaki acinin kosinusu: a.b / (|a| |b|). 1 = ayni yon. Vektorun boyundan bagimsiz."""
    return float((a * b).sum() / (np.sqrt((a * a).sum()) * np.sqrt((b * b).sum()) + 1e-12))


def ki_kare(a, b):
    """simetrik ki-kare uzakligi (histogramlar icin): 0.5 * toplam (a - b)^2 / (a + b). 0 = ayni.
    Kucuk degerli kutulardaki farklara daha fazla agirlik verir."""
    a, b = l1(a), l1(b)
    pay = (a - b) ** 2
    payda = a + b
    return float(0.5 * (pay[payda > 0] / payda[payda > 0]).sum())


def kesisim(a, b):
    """histogram kesisimi: toplam min(a, b). 1 = ayni (L1 normalize histogramda)."""
    return float(np.minimum(l1(a), l1(b)).sum())


# her olcut uzakliga cevrilir (kucuk = yakin), boylece hepsi ayni sekilde degerlendirilir
OLCUTLER = {
    "Öklid": oklid,
    "Kosinüs (1 - benzerlik)": lambda a, b: 1 - kosinus_benzerligi(a, b),
    "Ki-kare": ki_kare,
    "Kesişim (1 - kesişim)": lambda a, b: 1 - kesisim(a, b),
}
HISTOGRAM_OLCUTLERI = {"Ki-kare", "Kesişim (1 - kesişim)"}  # yalnizca negatif olmayan vektorlerde anlamli


# ---------------------------------------------------------------- veri: ROI'ler


def bicak_kutulari(xml_yolu):
    kok = ET.parse(xml_yolu).getroot()
    kutular = []
    for nesne in kok.iter("object"):
        b = nesne.find("bndbox")
        x0, y0 = int(float(b.find("xmin").text)), int(float(b.find("ymin").text))
        x1, y1 = int(float(b.find("xmax").text)), int(float(b.find("ymax").text))
        kutular.append((x0, y0, x1 - x0, y1 - y0))
    return kutular


def ortusuyor(a, b):
    return not (a[0] + a[2] <= b[0] or b[0] + b[2] <= a[0] or a[1] + a[3] <= b[1] or b[1] + b[3] <= a[1])


def diger_kutu_bul(integral, kutu, yasak, rng):
    """bicak kutusuyla ayni en-boy oraninda, hicbir bicakla ve secilmis diger kutularla cakismayan,
    bos (beyaz) olmayan bir bolge. Once ayni boyut denenir; buyuk bicak kutularina yer kalmadiysa
    kutu 0.75, 0.5, 0.35 oraninda kucultulur (oznitelikler normalize oldugu icin boyut onemli degil).
    Adaylar 8 piksellik izgarada, aralarindan rastgele (sabit tohum) biri secilir.
    Pencere ortalamasi integral goruntuden 4 islemle bulunur."""
    H, W = integral.shape[0] - 1, integral.shape[1] - 1
    for olcek in (1.0, 0.75, 0.5, 0.35):
        w, h = max(int(kutu[2] * olcek), 16), max(int(kutu[3] * olcek), 16)
        adaylar = []
        for y in range(0, H - h + 1, 8):
            for x in range(0, W - w + 1, 8):
                aday = (x, y, w, h)
                if any(ortusuyor(aday, k) for k in yasak):
                    continue
                toplam = integral[y + h, x + w] - integral[y, x + w] - integral[y + h, x] + integral[y, x]
                if toplam / (w * h) < 220:  # ortalamasi beyaza yakinsa bos alan
                    adaylar.append(aday)
        if adaylar:
            return adaylar[int(rng.integers(len(adaylar)))]
    return None


def roileri_hazirla():
    rng = np.random.default_rng(0)
    rois = []
    for yol in sorted(glob.glob(os.path.join(VERI, "*.jpg"))):
        ad = os.path.splitext(os.path.basename(yol))[0]
        img = cv2.imread(yol)
        integral = cv2.integral(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)).astype(np.int64)
        bicaklar = bicak_kutulari(os.path.join(VERI, ad + ".xml"))
        yasak = list(bicaklar)
        for k in bicaklar:
            rois.append({"resim": ad, "sinif": "bıçak", "kutu": k})
        for k in bicaklar:
            d = diger_kutu_bul(integral, k, yasak, rng)
            if d is not None:
                yasak.append(d)
                rois.append({"resim": ad, "sinif": "diğer", "kutu": d})
    return rois


# ---------------------------------------------------------------- degerlendirme


def degerlendir(V, siniflar, olcut):
    """V: her satiri bir ROI'nin vektoru. Donus: (1-NN dogrulugu, sinif ici / siniflar arasi ortalama uzaklik orani)
    1-NN: her ROI icin kendisi haric en yakin ROI bulunur; sinifi aynıysa dogru sayilir."""
    n = len(V)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = olcut(V[i], V[j])
    dogru = 0
    ic, arasi = [], []
    for i in range(n):
        d = D[i].copy()
        d[i] = np.inf
        dogru += siniflar[int(np.argmin(d))] == siniflar[i]
        for j in range(n):
            if j != i:
                (ic if siniflar[j] == siniflar[i] else arasi).append(D[i, j])
    return dogru / n, float(np.mean(ic)) / (float(np.mean(arasi)) + 1e-12), D


def cubuk_grafik(v, baslik, renk=(80, 80, 80), W=480, H=140):
    out = np.full((H, W, 3), 255, np.uint8)
    n = len(v)
    mx = float(v.max()) or 1.0
    gen = W / n
    for i, d in enumerate(v):
        y = int(d / mx * (H - 30))
        cv2.rectangle(out, (int(i * gen), H - 1 - y), (int((i + 1) * gen) - 1, H - 1), renk, -1)
    cv2.putText(out, baslik, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def etiketle(img, yazi):
    bant = np.full((20, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bant, yazi, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bant, img])


def ornek_gorsel(img, kutu, v, dosya):
    """bir ROI'nin kendisi, LBP kod goruntusu ve histogramlari tek gorselde"""
    x, y, w, h = kutu
    roi = img[y: y + h, x: x + w]
    gri = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    olcek = min(460 / max(w, 1), 270 / max(h, 1))  # ROI ve LBP kod goruntusu ust uste, 460x270'lik kutuya sigdirilir
    boyut = (max(int(w * olcek), 1), max(int(h * olcek), 1))
    lbp_img = cv2.cvtColor(cv2.resize(np.uint8(lbp_kodlari(gri)), boyut, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    sol = np.vstack([etiketle(cv2.resize(roi, boyut), "ROI"), etiketle(lbp_img, "LBP kod goruntusu")])
    renk = np.vstack([
        cubuk_grafik(v["renk"][0:16], "renk hist. B", (200, 60, 0)),
        cubuk_grafik(v["renk"][16:32], "renk hist. G", (0, 150, 0)),
        cubuk_grafik(v["renk"][32:48], "renk hist. R", (0, 0, 210)),
    ])
    sag = np.vstack([renk, cubuk_grafik(v["lbp"], "uniform LBP hist. (59)")])
    H = max(sol.shape[0], sag.shape[0])
    sol = cv2.copyMakeBorder(sol, 0, H - sol.shape[0], 0, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    sag = cv2.copyMakeBorder(sag, 0, H - sag.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.imwrite(dosya, np.hstack([sol, sag]))


def matris_gorseli(D, siniflar, dosya, hucre=12):
    """uzaklik matrisi; ROI'ler once bicaklar sonra digerleri olacak sekilde sirali. Acik (sari) = yakin, koyu = uzak."""
    sira = [i for i, s in enumerate(siniflar) if s == "bıçak"] + [i for i, s in enumerate(siniflar) if s != "bıçak"]
    M = D[np.ix_(sira, sira)]
    g = np.uint8(255 * (M - M.min()) / (M.max() - M.min() + 1e-12))
    g = cv2.resize(g, (len(sira) * hucre, len(sira) * hucre), interpolation=cv2.INTER_NEAREST)
    renkli = cv2.applyColorMap(255 - g, cv2.COLORMAP_VIRIDIS)
    nb = sum(s == "bıçak" for s in siniflar) * hucre
    cv2.line(renkli, (nb, 0), (nb, renkli.shape[0]), (255, 255, 255), 1)
    cv2.line(renkli, (0, nb), (renkli.shape[1], nb), (255, 255, 255), 1)
    cv2.imwrite(dosya, renkli)


def tamamla(v, ort, std):
    """'diger' vektorunu veri setinin ortalama ve sapmasiyla standartlastirir, birlesik vektoru olusturur.
    Birlesikte her parca L2 normalize edilip eklenir, boylece uzun HOG vektoru digerlerini bastirmaz."""
    v["diger_z"] = (v["diger"] - ort) / std
    v["birlesik"] = np.concatenate([l2(v[k]) for k in ("renk", "lbp", "hog", "diger_z")])
    return v


def donusumler(roi, rng):
    """ROI'nin degistirilmis kopyalari: ayni icerik, farkli cekim kosulu"""
    h, w = roi.shape[:2]
    M = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), 15, 1.0)
    gurultu = roi.astype(np.float64) + rng.normal(0, 10, roi.shape)
    return {
        "Karartma (0,7·I)": cv2.convertScaleAbs(roi, alpha=0.7),
        "Gürültü (σ = 10)": np.uint8(np.clip(gurultu, 0, 255)),
        "Döndürme 15°": cv2.warpAffine(roi, M, (w, h), borderMode=cv2.BORDER_REPLICATE),
        "Döndürme 90°": cv2.rotate(roi, cv2.ROTATE_90_CLOCKWISE),
        "Ölçek ½": cv2.resize(roi, (max(w // 2, 8), max(h // 2, 8)), interpolation=cv2.INTER_AREA),
    }


OZNITELIKLER = (("renk", "Renk histogramı"), ("lbp", "LBP histogramı"), ("hog", "HOG"),
                ("diger_z", "Diğer (standart)"), ("birlesik", "Birleşik"))


def olcut_uygun(anahtar, olcut_adi):
    return not (olcut_adi in HISTOGRAM_OLCUTLERI and anahtar in ("diger_z", "birlesik"))  # negatif deger var


def calistir():
    os.makedirs(SONUC, exist_ok=True)
    rois = roileri_hazirla()
    resimler = {r["resim"]: cv2.imread(os.path.join(VERI, r["resim"] + ".jpg")) for r in rois}
    for r in rois:
        r["v"] = vektorler(resimler[r["resim"]], r["kutu"])
    siniflar = [r["sinif"] for r in rois]

    # ROI'lerin yeri
    for ad, img in resimler.items():
        cizim = img.copy()
        for i, r in enumerate(rois):
            if r["resim"] != ad:
                continue
            x, y, w, h = r["kutu"]
            renk = (0, 0, 255) if r["sinif"] == "bıçak" else (255, 120, 0)
            cv2.rectangle(cizim, (x, y), (x + w, y + h), renk, 2)
            cv2.putText(cizim, str(i), (x + 3, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, renk, 2)
        cv2.imwrite(os.path.join(SONUC, f"roi_{ad}.png"), cizim)

    # 'diger' oznitelikleri farkli olceklerde (ortalama 0-255, kenar yogunlugu 0-1): veri seti uzerinde standartlastirilir
    diger = np.array([r["v"]["diger"] for r in rois])
    ort, std = diger.mean(0), diger.std(0) + 1e-9
    for r in rois:
        tamamla(r["v"], ort, std)

    n_bicak = siniflar.count("bıçak")
    yaz("# Öznitelik vektörleri: program çıktısı")
    yaz()
    yaz(f"{len(resimler)} görüntüden {len(rois)} ROI: {n_bicak} bıçak, {len(rois) - n_bicak} bıçak içermeyen bölge. "
        "ROI'lerin yeri `roi_*.png` dosyalarında (kırmızı bıçak, mavi diğer).")
    yaz()

    # vektor boyutlari ve ornek
    v0 = rois[0]["v"]
    yaz("## Vektör boyutları")
    yaz()
    yaz("| Öznitelik | Boyut | İçerik |")
    yaz("|---|---|---|")
    yaz(f"| Renk histogramı | {len(v0['renk'])} | B, G, R kanallarının her biri 16 kutu |")
    yaz(f"| LBP histogramı | {len(v0['lbp'])} | uniform LBP (58 uniform desen + 1 diğer) |")
    yaz(f"| HOG | {len(v0['hog'])} | 64×64, 8×8 hücre, 2×2 hücrelik blok, 9 yön |")
    yaz(f"| Diğer | {len(v0['diger'])} | {', '.join(DIGER_ADLARI)} |")
    yaz(f"| Birleşik | {len(v0['birlesik'])} | dördü, her biri L2 normalize |")
    yaz()
    ornek_gorsel(resimler[rois[0]["resim"]], rois[0]["kutu"], v0, os.path.join(SONUC, "ornek_roi.png"))
    yaz("ROI 0'ın diğer öznitelikleri: " + ", ".join(f"{a} = {d:.3f}" for a, d in zip(DIGER_ADLARI, v0["diger"])))
    yaz()
    yaz("ROI 0'ın görüntüsü, LBP kod görüntüsü, renk ve LBP histogramları: `ornek_roi.png`")
    yaz()

    # kendi olcutlerimizi OpenCV ile kontrol
    a, b = l1(rois[0]["v"]["renk"]).astype(np.float32), l1(rois[1]["v"]["renk"]).astype(np.float32)
    cv_kesisim = cv2.compareHist(a, b, cv2.HISTCMP_INTERSECT)
    cv_kikare = cv2.compareHist(a, b, cv2.HISTCMP_CHISQR_ALT) / 4  # OpenCV: 2 * toplam (a-b)^2/(a+b), bizimki bunun 1/4'u
    yaz("## Ölçütlerin kontrolü")
    yaz()
    yaz(f"ROI 0 ile ROI 1'in renk histogramları: kesişim bizim {kesisim(a, b):.6f}, OpenCV {cv_kesisim:.6f}; "
        f"ki-kare bizim {ki_kare(a, b):.6f}, OpenCV (HISTCMP_CHISQR_ALT / 4) {cv_kikare:.6f}.")
    yaz()

    # dayaniklilik: degistirilmis ROI, 32 ROI arasinda kendi aslini en yakin olarak buluyor mu
    rng = np.random.default_rng(1)
    sorgular = {}
    for i, r in enumerate(rois):
        x, y, w, h = r["kutu"]
        for d_ad, d_roi in donusumler(resimler[r["resim"]][y: y + h, x: x + w], rng).items():
            sorgular.setdefault(d_ad, []).append(tamamla(vektorler_roi(d_roi), ort, std))
    d_adlari = list(sorgular)
    yaz("## Yakınlık ölçütünün sınanması: değiştirilmiş ROI aslını buluyor mu?")
    yaz()
    yaz(f"Her ROI değiştirilip (karartma, gürültü, döndürme, küçültme) vektörü yeniden çıkarıldı. Bu vektöre "
        f"{len(rois)} asıl ROI içinde en yakın olan kendi aslıysa doğru sayıldı. Hücrelerde {len(rois)} ROI'den "
        f"kaçının aslını bulduğu yüzde olarak yazıyor; rastgele seçim %{100 / len(rois):.0f} verir.")
    yaz()
    yaz("| Öznitelik | Ölçüt | " + " | ".join(d_adlari) + " |")
    yaz("|---|---|" + "---|" * len(d_adlari))
    for anahtar, ad in OZNITELIKLER:
        for olcut_adi, olcut in OLCUTLER.items():
            if not olcut_uygun(anahtar, olcut_adi):
                continue
            hucreler = []
            for d_ad in d_adlari:
                dogru = 0
                for i, q in enumerate(sorgular[d_ad]):
                    uzak = [olcut(q[anahtar], r["v"][anahtar]) for r in rois]
                    dogru += int(np.argmin(uzak)) == i
                hucreler.append(f"%{100 * dogru / len(rois):.0f}")
            yaz(f"| {ad} | {olcut_adi} | " + " | ".join(hucreler) + " |")
    yaz()

    # her oznitelik ve olcut icin ayirma basarisi
    yaz("## Hangi öznitelik + ölçüt bıçakları ayırıyor?")
    yaz()
    yaz("- **1-NN doğruluğu:** her ROI'ye kendisi hariç en yakın ROI bulunur; sınıfı aynıysa doğru. "
        "İki sınıf eşit büyüklükte olduğu için rastgele tahmin yaklaşık %50 verir.")
    yaz("- **İç / arası oranı:** aynı sınıftaki ROI'ler arası ortalama uzaklık ÷ farklı sınıflar arası ortalama uzaklık. "
        "1'den ne kadar küçükse sınıflar o kadar iyi ayrışıyor.")
    yaz()
    yaz("| Öznitelik | Ölçüt | 1-NN doğruluğu | İç / arası oranı |")
    yaz("|---|---|---|---|")
    en_iyi = None
    for anahtar, ad in OZNITELIKLER:
        V = [r["v"][anahtar] for r in rois]
        for olcut_adi, olcut in OLCUTLER.items():
            if not olcut_uygun(anahtar, olcut_adi):
                continue
            dogruluk, oran, D = degerlendir(V, siniflar, olcut)
            yaz(f"| {ad} | {olcut_adi} | %{100 * dogruluk:.1f} | {oran:.3f} |")
            if en_iyi is None or (dogruluk, -oran) > (en_iyi[0], -en_iyi[1]):
                en_iyi = (dogruluk, oran, ad, olcut_adi, D)
            if anahtar == "birlesik" and olcut_adi.startswith("Kosinüs"):
                matris_gorseli(D, siniflar, os.path.join(SONUC, "uzaklik_matrisi_birlesik_kosinus.png"))
    yaz()
    yaz(f"En iyi sonuç: **{en_iyi[2]} + {en_iyi[3]}** (1-NN %{100 * en_iyi[0]:.1f}, oran {en_iyi[1]:.3f}).")
    yaz()
    yaz("`uzaklik_matrisi_birlesik_kosinus.png`: birleşik vektörün kosinüs uzaklık matrisi. Önce bıçaklar, sonra diğer "
        "bölgeler sıralı; beyaz çizgiler iki grubu ayırıyor. Açık (sarı) hücre = yakın, koyu = uzak.")

    with open(os.path.join(SONUC, "rapor.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rapor) + "\n")
    print(f"\nrapor: {os.path.join(SONUC, 'rapor.md')}")


def tek_roi(yol, x, y, w, h):
    """komut satirindan verilen ROI'nin vektorlerini yazar, veri setinde birlesik vektore gore en yakin ROI'yi bulur"""
    img = cv2.imread(yol)
    if img is None:
        sys.exit(f"resim acilamadi: {yol}")
    v = vektorler(img, (x, y, w, h))
    for k in ("renk", "lbp", "hog", "diger"):
        print(f"{k:6s} ({len(v[k])} boyut): {np.array2string(v[k][:8], precision=4)} ...")
    rois = roileri_hazirla()
    resimler = {r["resim"]: cv2.imread(os.path.join(VERI, r["resim"] + ".jpg")) for r in rois}
    for r in rois:
        r["v"] = vektorler(resimler[r["resim"]], r["kutu"])
    diger = np.array([r["v"]["diger"] for r in rois] + [v["diger"]])
    ort, std = diger.mean(0), diger.std(0) + 1e-9

    def birlesik(u):
        return np.concatenate([l2(u["renk"]), l2(u["lbp"]), l2(u["hog"]), l2((u["diger"] - ort) / std)])

    hedef = birlesik(v)
    uzakliklar = [(1 - kosinus_benzerligi(hedef, birlesik(r["v"])), r) for r in rois]
    d, r = min(uzakliklar, key=lambda t: t[0])
    print(f"en yakin ROI: {r['resim']} {r['kutu']} ({r['sinif']}), kosinus uzakligi {d:.4f}")


if __name__ == "__main__":
    if len(sys.argv) == 7 and sys.argv[1] == "--roi":
        tek_roi(sys.argv[2], *map(int, sys.argv[3:7]))
    else:
        calistir()
