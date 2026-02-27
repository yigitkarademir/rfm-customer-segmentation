# K-Means ile RFM Müşteri Segmentasyonu

Bir perakende şirketinin müşterilerini RFM (Recency, Frequency, Monetary) analizi ve K-Means kümeleme algoritması kullanarak segmentlere ayıran bir makine öğrenmesi projesi.

---

## Genel Bakış

Bu projenin amacı, müşterileri satın alma davranışlarına göre anlamlı gruplara ayırmaktır. Bu segmentleri belirleyerek işletmeler, herkese aynı yaklaşımı uygulamak yerine her grup için hedefli pazarlama stratejileri tasarlayabilir.

---

## Veri Seti

Veri seti, Türk ayakkabı ve giyim perakendecisi **FLO**'ya ait ~20.000 müşteri içermektedir. Hem online hem de offline alışveriş geçmişini kapsamaktadır.

> Veri seti, **MIUUL Yapay Zeka Yaz Kampı** kapsamında eğitim amaçlı sağlanmıştır. Bu proje tamamen öğrenme ve analiz pratiği amacıyla yapılmıştır.

| Sütun | Açıklama |
|---|---|
| `master_id` | Benzersiz müşteri kimliği |
| `order_num_total_ever_online` | Toplam online sipariş sayısı |
| `order_num_total_ever_offline` | Toplam offline sipariş sayısı |
| `customer_value_total_ever_online` | Toplam online harcama |
| `customer_value_total_ever_offline` | Toplam offline harcama |
| `last_order_date` | En son alışveriş tarihi |

---

## Yöntem

### 1. RFM Özellik Mühendisliği
Online ve offline değerler birleştirilerek üç temel özellik oluşturulur:
- **Recency** — Müşterinin son alışverişinin üzerinden geçen gün sayısı
- **Frequency** — Toplam sipariş sayısı
- **Monetary** — Toplam harcama miktarı

### 2. Aykırı Değer İşleme
Frequency ve Monetary, **Winsorization** yöntemiyle baskılanmıştır (%5–%95 aralığı). Recency'e dokunulmamıştır; çünkü uç değerler iş açısından anlam taşımaktadır — bir yıldır gelmeyen müşteri, geçen hafta gelen müşteriden anlamlı biçimde farklıdır.

### 3. Çarpıklık Azaltma
| Özellik | Dönüşüm | Dönüşüm Öncesi | Dönüşüm Sonrası |
|---|---|---|---|
| Recency | Karekök | 0.62 | 0.01 |
| Frequency | log1p | 1.26 | 0.55 |
| Monetary | log1p | 1.21 | 0.10 |

### 4. Standardizasyon
K-Means'teki mesafe hesaplamalarında hiçbir özelliğin diğerlerini ezmemesi için `StandardScaler` ile standardizasyon uygulanmıştır.

### 5. Kümeleme
- Optimum küme sayısı **Elbow Yöntemi** ile belirlenmiştir
- K=4 seçilmiş ve **0.322 Silhouette Skoru** ile doğrulanmıştır
- Segment isimleri, küme ortalamaları incelenerek manuel olarak atanmıştır — bu bilinçli bir tercihtir; isimlendirme bir algoritmik adım değil, iş yorumu adımıdır

---

## Sonuçlar

| Segment | Müşteri Sayısı | Ort. Recency | Ort. Frequency | Ort. Monetary |
|---|---|---|---|---|
| Şampiyonlar (VIP) | 4.131 | 66 gün | 8.7 | 1.358 TL |
| Aktif Müşteriler | 5.645 | 44 gün | 3.3 | 479 TL |
| Risk Altındakiler | 4.685 | 213 gün | 5.3 | 800 TL |
| Kaybedilmiş Müşteriler | 5.484 | 212 gün | 2.5 | 316 TL |

---

## İş Önerileri

**Şampiyonlar (VIP)** — Ödüllendirin. Özel sadakat programları, yeni koleksiyonlara erken erişim, ürün yorumu toplayın.

**Aktif Müşteriler** — Geliştirin. Çapraz satış ve üst satış teklifleri, harcamayı artırmak için kademeli üyelik programları.

**Risk Altındakiler** — Geri kazanın. Süreli indirimler, yeniden etkileşim e-postaları, müşteri kaybının nedenini anlamak için anket.

**Kaybedilmiş Müşteriler** — Seçici olun. Tek bir geri kazanım denemesi; yanıt yoksa bütçeyi daha değerli segmentlere yönlendirin.

---

## Çıktı Dosyaları

| Dosya | Açıklama |
|---|---|
| `01_rfm_raw_boxplots.png` | Aykırı değer incelemesi |
| `02_rfm_pre_transform_distributions.png` | Dönüşüm öncesi dağılımlar |
| `03_rfm_post_transform_distributions.png` | Dönüşüm sonrası dağılımlar |
| `04_kmeans_elbow.png` | Elbow yöntemi grafiği |
| `05_rfm_kmeans_3D.png` | 3D küme görselleştirmesi |
| `rfm_segments_final.csv` | Segment etiketleriyle nihai tablo |

---

## Bağımlılıklar

```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

---

## Notlar

Bu proje, ham veriden eyleme dönüştürülebilir iş segmentlerine kadar K-Means kümeleme iş akışını uçtan uca göstermek amacıyla geliştirilmiş bir öğrenme projesidir. Geri bildirim ve önerilerinizi bekliyorum.
