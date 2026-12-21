import cv2
import numpy as np
import os

GIRDI, CIKTI = "videolar", "ciktilar"
TAKIM_SAYISI = 7
GENISLIK, ISI_GENISLIK, ISI_BLUR = 960, 760, 95
os.makedirs(GIRDI, exist_ok=True)
os.makedirs(CIKTI, exist_ok=True)

videolar = sorted(f for f in os.listdir(GIRDI) if f.lower().endswith(".mp4"))
if not videolar:
    raise SystemExit(f"'{GIRDI}' klasörüne .mp4 videosu ekleyin.")
for i, v in enumerate(videolar, 1):
    print(f"{i}. {v}")
try:
    secim = int(input("\nAnaliz edilecek video numarası: ")) - 1
    if not 0 <= secim < len(videolar): raise ValueError
except ValueError:
    raise SystemExit("Geçersiz seçim!")

secilen = videolar[secim]
video_yolu = os.path.join(GIRDI, secilen)
dosya_koku = os.path.splitext(secilen)[0]
k_temiz = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
k_dikey = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 11))

def cim_modelleri_bul(kare, y0):
    bolge = kare[y0:]
    hsv = cv2.cvtColor(bolge, cv2.COLOR_BGR2HSV)
    yesil = (hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] > 45) & (hsv[:, :, 2] > 40)
    lab = cv2.cvtColor(bolge, cv2.COLOR_BGR2LAB)[yesil]
    if len(lab) < 200:
        return np.array([[110.0, 100.0, 150.0]], dtype=np.float32)
    ornek = lab[::max(1, len(lab) // 4000)].astype(np.float32)
    kr = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    return cv2.kmeans(ornek, 2, None, kr, 8, cv2.KMEANS_PP_CENTERS)[2]

def cim_filtrele_lab(p, cim_m):
    cim_mi = np.zeros(len(p), dtype=bool)
    for c in cim_m:
        ab_d = np.hypot(p[:, 1] - c[1], p[:, 2] - c[2])
        cim_mi |= (ab_d <= 11.5) & (p[:, 0] <= c[0] + 12.0)
    return p[~cim_mi]

def lab_ab_to_hue(ab):
    px = np.uint8([[[180, int(np.clip(ab[0], 0, 255)), int(np.clip(ab[1], 0, 255))]]])
    return float(cv2.cvtColor(cv2.cvtColor(px, cv2.COLOR_LAB2BGR), cv2.COLOR_BGR2HSV)[0, 0, 0])

def gecerli_kutu(w, h, alan, gw, gh):
    return alan >= 200 and h >= 26 and w >= 10 and h <= gh * 0.55 and w <= gw * 0.28 and w <= h * 2.2

def govde_lab(x, y, w, h, kare, maske):
    y1, y2 = max(0, y + int(h * 0.16)), min(kare.shape[0], y + int(h * 0.48))
    x1, x2 = max(0, x + int(w * 0.22)), min(kare.shape[1], x + int(w * 0.78))
    g, gm = kare[y1:y2, x1:x2], maske[y1:y2, x1:x2]
    if g.size == 0 or gm.size == 0: return None
    p = cv2.cvtColor(g, cv2.COLOR_BGR2LAB)[gm > 0].astype(np.float32)
    return p if len(p) >= 10 else None

def yelek_rengi_bul(yol, gw, gh, ust, cim_m):
    cap = cv2.VideoCapture(yol)
    if not cap.isOpened(): return None
    bg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=35, detectShadows=True)
    ab_list, ust_ogr = [], max(ust, int(gh * 0.28))
    for i in range(200):
        ret, kare = cap.read()
        if not ret: break
        kare = cv2.resize(kare, (gw, gh))
        m = bg.apply(kare)
        if i < 25 or i % 2: continue
        m = cv2.morphologyEx(cv2.threshold(m, 200, 255, cv2.THRESH_BINARY)[1], cv2.MORPH_OPEN, k_temiz)
        m[:ust_ogr, :] = 0
        kont, _ = cv2.findContours(cv2.dilate(m, k_dikey), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for k in kont:
            x, y, w, h = cv2.boundingRect(k)
            if not gecerli_kutu(w, h, cv2.contourArea(k), gw, gh): continue
            p = govde_lab(x, y, w, h, kare, m)
            if p is None: continue
            cd = cim_filtrele_lab(p, cim_m)
            kr = np.hypot(cd[:, 1] - 128.0, cd[:, 2] - 128.0)
            pl = cd[(kr >= 36.0) & (cd[:, 0] >= 100.0)]
            if len(pl) >= 8 and np.hypot(np.std(pl[:, 1]), np.std(pl[:, 2])) < 20.0:
                ab_list.append([float(np.median(pl[:, 1])), float(np.median(pl[:, 2]))])
    cap.release()
    if len(ab_list) < 5: return None
    veri = np.array(ab_list, dtype=np.float32)
    kr_t = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.2)
    _, et, mr = cv2.kmeans(veri, 2 if len(veri) >= 10 else 1, None, kr_t, 15, cv2.KMEANS_PP_CENTERS)
    return mr[np.argmax(np.bincount(et.flatten()))]

def yinelenen_ele(adaylar, dx=12, dy=16):
    sec = []
    for a in sorted(adaylar, key=lambda t: t[0], reverse=True):
        if all(abs(a[5] - s[5]) >= dx or abs(a[6] - s[6]) >= dy for s in sec):
            sec.append(a)
    return sec

def kutu_bol(x, y, w, h):
    n = 3 if (w > h * 1.45 and w > 65) else 2 if (w > h * 0.65 and w > 42) else 1
    pw = w // n
    return [(x + i * pw, y, w - i * pw if i == n - 1 else pw, h) for i in range(n)]

def isi_kaydet(matris, arka, yol):
    if np.max(matris) > 0:
        yum = cv2.GaussianBlur(matris, (ISI_BLUR, ISI_BLUR), 0)
        poz = yum[yum > 0]
        if len(poz): yum = np.clip(yum, 0, np.percentile(poz, 92))
        norm = cv2.normalize(yum, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        renkli = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
        alfa = np.clip((norm / 255.0) * 2.6, 0, 0.80)[:, :, np.newaxis]
        cikti = (arka * (1 - alfa) + renkli * alfa).astype(np.uint8)
    else:
        cikti = arka.copy()
    ih = int(cikti.shape[0] * (ISI_GENISLIK / cikti.shape[1]))
    cv2.imwrite(yol, cv2.resize(cikti, (ISI_GENISLIK, ih), interpolation=cv2.INTER_AREA))

cap = cv2.VideoCapture(video_yolu)
ret, ilk = cap.read()
if not cap.isOpened() or not ret:
    cap.release()
    raise SystemExit("Video okunamadı!")
gh = int(ilk.shape[0] * (GENISLIK / ilk.shape[1]))
ilk = cv2.resize(ilk, (GENISLIK, gh))
ust = int(gh * 0.16)
cim_m = cim_modelleri_bul(ilk, int(gh * 0.30))
yelek_ab = yelek_rengi_bul(video_yolu, GENISLIK, gh, ust, cim_m)
if yelek_ab is None:
    cap.release()
    raise SystemExit("Yelek rengi tespit edilemedi!")
yelek_h = lab_ab_to_hue(yelek_ab)
print(f"Çim Şeritleri Lab: {np.round(cim_m, 1).tolist()} | Yelek a,b: ({yelek_ab[0]:.1f}, {yelek_ab[1]:.1f}) ≈ H:{yelek_h:.0f}")

isi_y = np.zeros((gh, GENISLIK), dtype=np.float32)
isi_ys = np.zeros((gh, GENISLIK), dtype=np.float32)
bg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=35, detectShadows=True)
kare_no = islenen = top_y = top_ys = 0

while True:
    ret, kare = cap.read()
    if not ret: break
    kare = cv2.resize(kare, (GENISLIK, gh))
    kare_no += 1
    m = bg.apply(kare)
    if kare_no < 20: continue
    m = cv2.morphologyEx(cv2.threshold(m, 200, 255, cv2.THRESH_BINARY)[1], cv2.MORPH_OPEN, k_temiz)
    m[:ust, :] = 0
    kont, _ = cv2.findContours(cv2.dilate(m, k_dikey), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    aday_y, aday_ys = [], []
    for k in kont:
        x, y, w, h = cv2.boundingRect(k)
        if not gecerli_kutu(w, h, cv2.contourArea(k), GENISLIK, gh): continue
        for px, py, pw, ph in kutu_bol(x, y, w, h):
            p = govde_lab(px, py, pw, ph, kare, m)
            if p is None: continue
            cd = cim_filtrele_lab(p, cim_m)
            if len(cd) < 5: continue
            ab_fark = np.hypot(cd[:, 1] - yelek_ab[0], cd[:, 2] - yelek_ab[1])
            kroma = np.hypot(cd[:, 1] - 128.0, cd[:, 2] - 128.0)
            oran = np.sum((ab_fark <= 28.0) & (kroma >= 30.0) & (cd[:, 0] >= 85.0)) / len(cd)
            ax, ay = min(max(px + pw // 2, 0), GENISLIK - 1), min(max(py + ph, 0), gh - 1)
            (aday_y if oran >= 0.20 else aday_ys).append((pw * ph, px, py, pw, ph, ax, ay, oran))
    sec_y, sec_ys = yinelenen_ele(aday_y)[:TAKIM_SAYISI], yinelenen_ele(aday_ys)[:TAKIM_SAYISI]
    for liste, mat, renk in ((sec_y, isi_y, (0, 255, 255)), (sec_ys, isi_ys, (255, 100, 0))):
        for _, px, py, pw, ph, ax, ay, oran in liste:
            mat[ay, ax] += 1.0
            cv2.rectangle(kare, (px, py), (px + pw, py + ph), renk, 2)
            cv2.putText(kare, f"{int(oran * 100)}%", (px, max(py - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.38, renk, 1, cv2.LINE_AA)
    islenen += 1
    top_y, top_ys = top_y + len(sec_y), top_ys + len(sec_ys)
    cv2.rectangle(kare, (6, 6), (430, 28), (0, 0, 0), -1)
    cv2.putText(kare, f"Yelek H:{yelek_h:.0f} | Yelekli:{len(sec_y)}/{TAKIM_SAYISI} | Yeleksiz:{len(sec_ys)}/{TAKIM_SAYISI}",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow(f"K-Means Yelek Takip: {secilen}", kare)
    if cv2.waitKey(1) & 0xFF == ord("q"): break

cap.release()
cv2.destroyAllWindows()
ort_y, ort_ys = (top_y / islenen, top_ys / islenen) if islenen else (0.0, 0.0)
isi_kaydet(isi_y, ilk, os.path.join(CIKTI, f"{dosya_koku}_takim_1_yelekli.jpg"))
isi_kaydet(isi_ys, ilk, os.path.join(CIKTI, f"{dosya_koku}_takim_2_yeleksiz.jpg"))
print(f"Tamamlandı ({islenen} kare) | Ort. Yelekli: {ort_y:.1f}/{TAKIM_SAYISI} | Ort. Yeleksiz: {ort_ys:.1f}/{TAKIM_SAYISI}")