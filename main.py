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

video_yolu = os.path.join(girdi_klasoru, videolar[0])
cap = cv2.VideoCapture(video_yolu)
ret, ilk_kare = cap.read()
if not ret:
    print("Video okunamadı!")
    exit()

yukseklik, genislik = ilk_kare.shape[:2]
isi_haritasi = np.zeros((yukseklik, genislik), dtype=np.float32)
arkaplan = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=30, detectShadows=True)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

while True:
    ret, kare = cap.read()
    if not ret:
        break
    _, maske = cv2.threshold(arkaplan.apply(kare), 200, 255, cv2.THRESH_BINARY)
    maske = cv2.morphologyEx(maske, cv2.MORPH_OPEN, kernel)
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for k in konturlar:
        if cv2.contourArea(k) < 100:
            continue
        x, y, w, h = cv2.boundingRect(k)
        ayak_x, ayak_y = min(x + w // 2, genislik - 1), min(y + h, yukseklik - 1)
        isi_haritasi[ayak_y, ayak_x] += 1.0
        cv2.rectangle(kare, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("Temel Takip", kare)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

yumusak = cv2.GaussianBlur(isi_haritasi, (81, 81), 0)
norm = cv2.normalize(yumusak, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
renkli = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
sonuc = cv2.addWeighted(ilk_kare, 0.5, renkli, 0.5, 0)
cv2.imwrite(os.path.join(cikti_klasoru, "temel_isi_haritasi.jpg"), sonuc)
print("Temel ısı haritası kaydedildi.")