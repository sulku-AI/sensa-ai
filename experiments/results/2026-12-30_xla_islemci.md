# XLA eğitim yolu, işlemcide (2026-12-30)

Gerçek TPU değil: GitHub `ubuntu-latest`, `PJRT_DEVICE=CPU`, Lightning'e tek XLA aygıtı varmış gibi gösterildi.
rfdetr 1.14.2, torch 2.9.1, RF-DETR-Seg Nano, `--device tpu`, çizilmiş kansız şekiller.

| deneme | sonuç |
|---|---|
| 48 görüntü, batch 4, 1 tur | 25 dakikalık iş sınırında bitmedi, günlük kalmadı |
| 16 görüntü, batch 2, 1 tur (8 adım) | 540 saniyede bitmedi, hata yok |

İkinci denemenin sayaçları (saniye: derleme adedi / derleme süresi): 120: 7 / 94, 240: 14 / 210, 390: 15 / 353,
540: 21 / 474. Yani sürenin yaklaşık %88'i derleme.

Beklenen neden, görüntü başına bölge sayısının değişmesi (`pad_targets_to` maskeli modelde yok). Bu neden ayrıca
sınanmadı. Tur bitmediği için eğitimin XLA'da baştan sona çalıştığı da gösterilmedi.

Devamı: neden sınandı ve düzeltildi, `2026-12-30_xla_dolgu.md`.
