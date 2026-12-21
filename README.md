# Halı Saha Isı Haritası (OpenCV)

Sabit kameralı amatör halı saha videolarından oyuncuları hareket tabanlı tespit eden, CIE Lab renk uzayında çim ve yelek rengi öğrenerek takımları ayıran ve iki takım için ayrı ısı haritası üreten Python aracı.

## Özellikler
- **İki Tonlu Çim Filtreleme (CIE Lab):** İlk karenin alt `%70`'indeki yeşil pikselleri Lab uzayında 2 kümeli K-Means ile modelleyerek çizgili/çift tonlu halı saha zeminini filtreler.
- **Otomatik Yelek Rengi Öğrenimi:** İlk 200 karedeki hareketli oyuncu gövdelerinden çim dışı, parlak ve renkli pikselleri (`kroma >= 36`, `L >= 100`) toplayıp Lab `(a, b)` kanallarında K-Means ile baskın yelek rengini öğrenir.
- **7v7 Oyuncu Sınırı ve Yapışık Oyuncu Bölme:** Genişlik/yükseklik oranına göre yan yana duran 2'li (`w > h * 0.65`) veya 3'lü (`w > h * 1.45`) konturları böler, yinelenen ayak noktalarını eler ve her takımdan kare başına en fazla `7` oyuncu (`TAKIM_SAYISI`) işler.
- **Etkileşimli Video Seçimi:** `videolar/` klasöründeki `.mp4` dosyalarını listeleyip numara ile seçtirir.
- **Isı Haritası Çıktısı:** Her takım için `GaussianBlur (95x95)`, 92. yüzdelik kırpma ve `COLORMAP_JET` alfa harmanlama uygulayıp `760px` genişliğinde JPEG kaydeder.

## Kurulum
```bash
pip install opencv-python numpy
```

## Kullanım
1. `.mp4` maç videolarını `videolar/` klasörüne ekle.
2. Programı çalıştır:
   ```bash
   python main.py
   ```
3. Listeden video numarasını seç. Canlı pencerede **sarı kutular** yelekli, **mavi kutular** yeleksiz takımı gösterir; çıkmak ve ısı haritalarını kaydetmek için `q` tuşuna bas.

## Çıktılar
İşlem bitiminde `ciktilar/` klasörüne iki dosya kaydedilir ve terminalde kare başına ortalama tespit sayıları yazdırılır:
- `<video_adi>_takim_1_yelekli.jpg`
- `<video_adi>_takim_2_yeleksiz.jpg`

## Yapılandırma (`main.py`)
| Sabit | Varsayılan | Açıklama |
| --- | --- | --- |
| `TAKIM_SAYISI` | `7` | Kare başına takım başı maksimum oyuncu sayısı |
| `GENISLIK` | `960` | Video işleme genişliği (px) |
| `ISI_GENISLIK` | `760` | Kaydedilen ısı haritası genişliği (px) |
| `ISI_BLUR` | `95` | GaussianBlur çekirdek boyutu (tek sayı olmalı) |

## Notlar
- Sabit kamera açısı ve sahanın geniş kısmının göründüğü videolarda daha tutarlı sonuç verir.
- Yelek rengi çim tonlarına çok yakınsa `cim_filtrele_lab` toleranslarını ve kroma/parlaklık eşiklerini maç ışığına göre ayarlamak gerekebilir.