# TPU'da eğitim

RF-DETR-Seg Nano, PyTorch/XLA ile tek TPU çipinde eğitilir. Destek `rfdetr` 1.14'ün `xla` ekinden gelir.

**Durum (2026-12-30):** gerçek TPU'da henüz çalıştırılmadı. Colab'da v5e-1 ve v6e-1 denendi, boşta TPU yoktu. Aynı
eğitim kodu yerelde yalnız işlemcide, 32 çizilmiş görüntüyle bir tur çalıştı.

## Deneme (kansız)

`notebooks/colab_tpu.ipynb`: Colab'da TPU seçilir, hücreler sırayla çalıştırılır. Gerçek modeli yalnız çizilmiş
şekillerle eğitir. Komutla:

```bash
pip install -e ".[tpu]"
python -m tools.train_rfdetr synthetic --n 64
python -m tools.train_rfdetr train --device tpu --data data/vekil/egitim --out models/tpu_deneme --epochs 1 --batch 8 --accum 2
```

`run_info.json` süreyi, derleme sayısını ve bellek kullanımını yazar. Gerçek veride aynı komut `--data` verilmeden
çalışır (önce `prepare`).

## Bilinen kısıtlar

- Yalnız Linux; torch 2.9'a sabitlenir. Bu yüzden ayrı bir ortama kurulmalı.
- XLA her yeni tensör boyutunda yeniden derler. `--device tpu` görüntü boyutunu sabitler (`multi_scale` kapalı).
- XLA her yeni bölge sayısında da yeniden derler. `--device tpu`, her görüntüyü eğitim setindeki en kalabalık
  görüntünün bölge sayısına dolgu satırlarıyla tamamlar (`pad_targets_to`). rfdetr 1.14.2 bunu maskeli modelde
  reddeder; `tools/train_rfdetr.py` içindeki `padded_mask_loss` dolgu satırlarını maske kaybında sıfırla çarpar.
  Kaybın ve gradyanın değişmediği `tests/test_training_data.py`'de sınanır (rfdetr kurulu değilse test atlanır).
- **Ölçüldü (XLA, işlemci, TPU değil):** aynı 16 çizilmiş görüntü, batch 2. Dolguyla tur bitti, eğitim adımlarında
  derleme 17'de durdu. Dolgusuz her adım yaklaşık 13 yeni derleme getirdi, tur 1000 saniyede bitmedi. TPU'da süre
  farklı olur. Ayrıntı: `experiments/results/2026-12-30_xla_dolgu.md`.
- Tek görüntüde çok fazla bölge varsa bütün set o sayıya tamamlanır; bunun bellek ve süre etkisi ölçülmedi.

## Çip belleği (HBM, çip başına)

| TPU | bellek |
|---|---|
| v5e | 16 GiB |
| v6e | 32 GB |
| v4 | 32 GiB |
| v5p | 95 GiB |
| TPU7x | 192 GiB |

Kaynak: Google Cloud TPU belgeleri (2026-12-30). Sistem küçük bir bölümünü kendine ayırır.
