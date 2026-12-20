import cv2
import numpy as np
import os

girdi_klasoru = "videolar"
cikti_klasoru = "ciktilar"
os.makedirs(girdi_klasoru, exist_ok=True)
os.makedirs(cikti_klasoru, exist_ok=True)

videolar = sorted([f for f in os.listdir(girdi_klasoru) if f.endswith(".mp4")])
if not videolar:
    print(f"'{girdi_klasoru}' klasörüne .mp4 videosu ekleyin.")
    exit()

secilen_video = videolar[0]
video_yolu = os.path.join(girdi_klasoru, secilen_video)
dosya_koku = os.path.splitext(secilen_video)[0]

# Morfolojik gürültü temizleme çekirdekleri
kernel_temiz = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
kernel_dikey = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 11))

def govde_pikselleri_hsv(x, y, w, h, kare, maske):
    """Oyuncunun göğüs merkezindeki hareketli HSV piksellerini döndürür."""
    govde = kare[y + int(h * 0.18) : y + int(h * 0.48), x + int(w * 0.25) : x + int(w * 0.75)]
    govde_maske = maske[y + int(h * 0.18) : y + int(h * 0.48), x + int(w * 0.25) : x + int(w * 0.75)]
    if govde.size == 0:
        return None
    pikseller = cv2.cvtColor(govde, cv2.COLOR_BGR2HSV)[govde_maske > 0]
    return pikseller if len(pikseller) >= 10 else None

def yelek_rengini_kmeans_ile_bul(video_yolu, genislik, yukseklik, ust_sinir):
    """İlk karelerden parlak renk tonlarını (H) toplar ve K-Means ile baskın yelek rengini öğrenir."""
    cap = cv2.VideoCapture(video_yolu)
    arkaplan = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=30, detectShadows=True)
    h_listesi = []

    for i in range(120):
        ret, kare = cap.read()
        if not ret:
            break
        kare = cv2.resize(kare, (genislik, yukseklik))
        maske = arkaplan.apply(kare)
        if i < 20:
            continue

        _, maske = cv2.threshold(maske, 200, 255, cv2.THRESH_BINARY)
        maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, kernel_temiz)
        maske[:ust_sinir, :] = 0
        konturlar, _ = cv2.findContours(cv2.dilate(maske, kernel_dikey), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for k in konturlar:
            if cv2.contourArea(k) < 80:
                continue
            pikseller = govde_pikselleri_hsv(*cv2.boundingRect(k), kare, maske)
            if pikseller is not None:
                parlak = pikseller[(pikseller[:, 1] > 110) & (pikseller[:, 2] > 110)]
                if len(parlak) > 5:
                    h_listesi.append([np.median(parlak[:, 0])])

    cap.release()
    if len(h_listesi) < 10:
        return None

    veri = np.array(h_listesi, dtype=np.float32)
    kriter = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, etiketler, merkezler = cv2.kmeans(veri, 2, None, kriter, 10, cv2.KMEANS_PP_CENTERS)

    etiket_sayilari = np.bincount(etiketler.flatten())
    baskin_kume = np.argmax(etiket_sayilari)
    return float(merkezler[baskin_kume][0])

def isi_haritasi_olustur(matris, arka_plan):
    yumusak = cv2.GaussianBlur(matris, (125, 125), 0)
    pozitifler = yumusak[yumusak > 0]
    if len(pozitifler) > 0:
        yumusak = np.clip(yumusak, 0, np.percentile(pozitifler, 92))
    norm = cv2.normalize(yumusak, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    renkli = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    alfa = np.clip((norm / 255.0) * 2.6, 0, 0.80)[:, :, np.newaxis]
    return (arka_plan * (1 - alfa) + renkli * alfa).astype(np.uint8)

# Boyut optimizasyonu ve öğrenme aşaması
cap = cv2.VideoCapture(video_yolu)
ret, ilk_kare = cap.read()
if not ret:
    print("Video okunamadı!")
    exit()

hedef_genislik = 960
hedef_yukseklik = int(ilk_kare.shape[0] * (hedef_genislik / ilk_kare.shape[1]))
ilk_kare = cv2.resize(ilk_kare, (hedef_genislik, hedef_yukseklik))
ust_sinir = int(hedef_yukseklik * 0.10)

yelek_h = yelek_rengini_kmeans_ile_bul(video_yolu, hedef_genislik, hedef_yukseklik, ust_sinir)
if yelek_h is None:
    print("Yelek rengi tespit edilemedi!")
    exit()
print(f"K-Means ile Bulunan Yelek Renk Tonu (H): {yelek_h:.1f}")

isi_yelekli = np.zeros((hedef_yukseklik, hedef_genislik), dtype=np.float32)
isi_yeleksiz = np.zeros((hedef_yukseklik, hedef_genislik), dtype=np.float32)
arkaplan = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=30, detectShadows=True)

while True:
    ret, kare = cap.read()
    if not ret:
        break
    kare = cv2.resize(kare, (hedef_genislik, hedef_yukseklik))

    _, maske = cv2.threshold(arkaplan.apply(kare), 200, 255, cv2.THRESH_BINARY)
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, kernel_temiz)
    maske[:ust_sinir, :] = 0
    konturlar, _ = cv2.findContours(cv2.dilate(maske, kernel_dikey), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for k in konturlar:
        if cv2.contourArea(k) < 80:
            continue
        x, y, w, h = cv2.boundingRect(k)
        pikseller = govde_pikselleri_hsv(x, y, w, h, kare, maske)
        if pikseller is None:
            continue

        h_fark = np.abs(pikseller[:, 0].astype(np.float32) - yelek_h)
        h_fark = np.minimum(h_fark, 180.0 - h_fark)
        yelek_orani = np.sum((h_fark <= 14) & (pikseller[:, 1] > 95) & (pikseller[:, 2] > 95)) / len(pikseller)

        ayak_x = min(max(x + w // 2, 0), kare.shape[1] - 1)
        ayak_y = min(max(y + h, 0), kare.shape[0] - 1)

        if yelek_orani >= 0.18:
            isi_yelekli[ayak_y, ayak_x] += 1.0
            cv2.rectangle(kare, (x, y), (x + w, y + h), (0, 255, 255), 2)
        else:
            isi_yeleksiz[ayak_y, ayak_x] += 1.0
            cv2.rectangle(kare, (x, y), (x + w, y + h), (255, 100, 0), 2)

    cv2.imshow(f"K-Means Yelek Takip: {secilen_video}", kare)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

cv2.imwrite(os.path.join(cikti_klasoru, f"{dosya_koku}_takim_1_yelekli.jpg"), isi_haritasi_olustur(isi_yelekli, ilk_kare))
cv2.imwrite(os.path.join(cikti_klasoru, f"{dosya_koku}_takim_2_yeleksiz.jpg"), isi_haritasi_olustur(isi_yeleksiz, ilk_kare))
print("İşlem tamamlandı.")