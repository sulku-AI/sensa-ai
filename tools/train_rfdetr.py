"""Damıtma eğitimi (M5 yol haritası): RF-DETR-Seg Nano (Apache 2.0, D-011), varsayılan cihaz M5 / MPS.

    pip install "rfdetr[train]"
    python -m tools.train_rfdetr prepare --src data/pozitif/blood_seg_joost data/pozitif/blood_pure_blur \
        data/pozitif/autolabel --neg data/negatif/coco
    python -m tools.train_rfdetr train --epochs 30

`prepare` kaynakları tek "blood" sınıfında birleştirip data/pozitif/egitim/{train,valid,test}
(Roboflow COCO düzeni) yazar; negatif görüntüler etiketsiz eklenir (yanlış alarmı öğretir).
Kutu yalnız etiketler (autolabel) dikdörtgen poligona çevrilir. Görüntüler kopyalanır,
açılmaz. `train` çıktısı models/rfdetr_seg_nano/ (repoya girmez).

Sızıntı önlemi: aynı kaynaktan gelen kopyalar (Roboflow artırması `ad_jpg.rf.<hash>`, autolabel
video kareleri `video_0000123`) tek grup sayılır ve hep aynı bölüme düşer. Kaynağın kendi
train/valid/test klasörü varsa ona uyulur; yoksa grup adının özetiyle 80/10/10 bölünür. valid ve
test'te grup başına tek görüntü, train'de en çok `--aug-per-image` kopya kalır (33 bin görüntülük
artırılmış set T4'te makul sürede biter).

M5 ayarları (tahmin, D-012): batch 2 x grad_accum 8, MPS'te AMP kapalı, num_workers 2.
Fansız kasada uzun eğitim ısınır: geceleri prize takılıyken çalıştır.

TPU (docs/TPU_EGITIM.md): `pip install "rfdetr[train,xla]"`, sonra `train --device tpu`. `synthetic` gerçek
veri istemeyen, çizilmiş şekillerden bir deneme seti yazar (kırmızı daire = hedef, diğerleri = negatif).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "pozitif" / "egitim"
IMG_EXT = {".jpg", ".jpeg", ".png"}


def _box_poly(b: list[float]) -> list[list[float]]:
    x, y, w, h = b
    return [[x, y, x + w, y, x + w, y + h, x, y + h]]


Item = tuple[Path, int, int, list[dict], str, str | None]  # yol, w, h, etiketler, grup, kaynak bölümü
SPLITS = ("train", "valid", "test")


def group_key(path: Path) -> str:
    """Aynı özgün görüntünün/videonun kopyaları aynı anahtarı alır."""
    stem = path.name.split(".rf.")[0]
    stem = re.sub(r"_\d{7}(\.\w+)?$", "", stem)  # autolabel kare numarası
    return f"{path.parent.parent.name}/{stem}" if path.parent.name in SPLITS else f"{path.parent}/{stem}"


VIDEO_FRAME = re.compile(r"_\d{7}(\.\w+)?$")


def is_video_group(members: list[Item]) -> bool:
    """Grup bir videonun farklı kareleri mi (autolabel `video_0001234`), yoksa artırma kopyaları mı."""
    return len(members) > 1 and all(VIDEO_FRAME.search(m[0].name) for m in members)


def hash_split(key: str) -> str:
    u = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "train" if u < 0.8 else "valid" if u < 0.9 else "test"


def collect(src: list[Path], neg: list[Path], train_only: list[Path] | None = None) -> list[Item]:
    """`train_only`: kendi etiketimiz (autolabel) ölçüme girmez; her kare ayrı grup, hep train."""
    items: list[Item] = []
    forced = {f.resolve() for f in train_only or []}
    for folder in [*src, *(train_only or [])]:
        for ann_path in sorted(folder.rglob("_annotations.coco.json")):
            d = json.loads(ann_path.read_text())
            split = ann_path.parent.name if ann_path.parent.name in SPLITS else None
            by_img: dict[int, list[dict]] = {}
            for a in d["annotations"]:
                seg = a.get("segmentation") if isinstance(a.get("segmentation"), list) and a["segmentation"] else None
                by_img.setdefault(a["image_id"], []).append(
                    {"bbox": a["bbox"], "segmentation": seg or _box_poly(a["bbox"]), "area": a.get("area", 0)}
                )
            for img in d["images"]:
                p = ann_path.parent / img["file_name"]
                if folder.resolve() in forced:
                    key, sp = f"{folder.name}:{p.name}", "train"
                else:
                    key, sp = f"{folder.name}:{group_key(p)}", split
                items.append((p, img["width"], img["height"], by_img.get(img["id"], []), key, sp))
    import cv2

    for folder in neg:
        for p in sorted(folder.rglob("*")):
            if p.suffix.lower() in IMG_EXT:
                im = cv2.imread(str(p), cv2.IMREAD_REDUCED_GRAYSCALE_8)  # yalnız boyut için
                if im is not None:
                    # video kareleri (zor negatif madenciliği) tek grup: aynı sahne hem train'de hem test'te olmasın
                    items.append((p, im.shape[1] * 8, im.shape[0] * 8, [], f"neg:{folder.name}:{group_key(p)}", None))
    return items


def split_items(items: list[Item], aug_per_image: int) -> dict[str, list[Item]]:
    """Grup bütün kalır; kaynak bölümü varsa en saklı olan (test > valid > train) seçilir."""
    rank = {"train": 0, "valid": 1, "test": 2}
    groups: dict[str, list[Item]] = {}
    for it in items:
        groups.setdefault(it[4], []).append(it)
    out: dict[str, list[Item]] = {s: [] for s in SPLITS}
    for key, members in sorted(groups.items()):
        given = [m[5] for m in members if m[5] is not None]
        split = max(given, key=rank.__getitem__) if given else hash_split(key)
        if is_video_group(members):  # farklı anlar, kopya değil: hepsi kalır
            out[split].extend(members)
            continue
        keep = aug_per_image if split == "train" else 1
        out[split].extend(members[: max(1, keep)])
    rng = random.Random(0)
    for rows in out.values():
        rng.shuffle(rows)
    return out


def unrelabeled_videos(folder: Path) -> list[str]:
    """`--train-only` autolabel klasöründe relabel_events'ten geçmemiş videolar. Ham etiketler modelin
    kendi kırmızı yanlışlarını içerir (FA-04); onlarla eğitmek hatayı pekiştirir."""
    raw: set[str] = set()
    for ann_path in folder.rglob("_annotations.coco.json"):
        d = json.loads(ann_path.read_text())
        done = set(d.get("relabel", {}))
        for img in d["images"]:
            name = Path(img["file_name"]).name
            if VIDEO_FRAME.search(name) and VIDEO_FRAME.sub("", name) not in done:
                raw.add(VIDEO_FRAME.sub("", name))
    return sorted(raw)


def prepare(args: argparse.Namespace) -> None:
    from sensa_ai import safety

    for folder in args.train_only:
        if raw := unrelabeled_videos(folder):
            raise SystemExit(
                f"{folder}: {', '.join(raw)} etiketleri düzeltilmemiş (FA-04). Önce her video için:\n"
                f"  python -m tools.relabel_events {folder} --video <video> --ranges <gerçek kan dakikaları>\n"
                "Colab'da çıktıysa Drive'daki autolabel.tar eski, ham paket: relabel_events'ten sonra Mac'te "
                "yeniden paketlenmiş autolabel.tar'ı yükle."
            )
    splits = split_items(collect(args.src, args.neg, args.train_only), args.aug_per_image)
    if OUT.exists():
        shutil.rmtree(OUT)
    safety.lock_folder(OUT.parent)
    counts = {}
    for split, rows in splits.items():
        d = OUT / split
        d.mkdir(parents=True)
        coco: dict[str, list] = {"images": [], "annotations": [], "categories": [{"id": 0, "name": "blood"}]}
        for k, (path, w, h, anns, key, _) in enumerate(rows, 1):
            name = f"{k:06d}{path.suffix.lower()}"
            shutil.copyfile(path, d / name)
            src = key.split(":", 1)[0]  # kaynak adı (evaluate kaynağa göre döker)
            coco["images"].append({"id": k, "file_name": name, "width": w, "height": h, "source": src})
            for a in anns:
                coco["annotations"].append(
                    {"id": len(coco["annotations"]) + 1, "image_id": k, "category_id": 0, "iscrowd": 0, **a}
                )
        (d / "_annotations.coco.json").write_text(json.dumps(coco))
        counts[split] = {
            "goruntu": len(rows),
            "bolge": len(coco["annotations"]),
            "bos": sum(1 for r in rows if not r[3]),
        }
    print(counts)


def synthetic(out: Path, n: int, size: int = 312) -> None:
    """Kansız deneme seti: hedef kırmızı daireler, çeldirici mavi daireler ve kırmızı kareler."""
    import cv2
    import numpy as np

    rng = np.random.default_rng(0)
    for split, count in (("train", n), ("valid", max(8, n // 8)), ("test", max(8, n // 8))):
        d = out / split
        d.mkdir(parents=True, exist_ok=True)
        coco: dict[str, list] = {"images": [], "annotations": [], "categories": [{"id": 0, "name": "blood"}]}
        for k in range(1, count + 1):
            img = np.full((size, size, 3), rng.integers(40, 200, 3), np.uint8)
            # 2x2 hücre: şekiller üst üste binmez, etiketler kesin kalır
            for cell in range(4):
                kind = rng.integers(0, 4)  # 0 boş, 1 hedef, 2 mavi daire, 3 kırmızı kare
                r = int(rng.integers(size // 16, size // 5))
                x = int(rng.integers(r, size // 2 - r)) + size // 2 * (cell % 2)
                y = int(rng.integers(r, size // 2 - r)) + size // 2 * (cell // 2)
                if kind == 3:
                    cv2.rectangle(img, (x - r, y - r), (x + r, y + r), (30, 30, 210), -1)
                elif kind:
                    cv2.circle(img, (x, y), r, (30, 30, 210) if kind == 1 else (210, 60, 30), -1)
                if kind == 1:
                    a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
                    poly = np.stack([x + r * np.cos(a), y + r * np.sin(a)], 1).round(1).reshape(-1).tolist()
                    box = [x - r, y - r, 2 * r, 2 * r]
                    ann = {"id": len(coco["annotations"]) + 1, "image_id": k, "category_id": 0, "iscrowd": 0}
                    coco["annotations"].append({**ann, "bbox": box, "segmentation": [poly], "area": 3.14 * r * r})
            cv2.imwrite(str(d / f"{k:06d}.png"), img)
            coco["images"].append({"id": k, "file_name": f"{k:06d}.png", "width": size, "height": size})
        (d / "_annotations.coco.json").write_text(json.dumps(coco))
    print(f"{n} eğitim görüntüsü -> {out}")


def train(args: argparse.Namespace) -> None:
    import torch
    from rfdetr import RFDETRSegNano

    device = args.device or (
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    model = RFDETRSegNano()
    kw: dict = {
        "dataset_dir": str(args.data),
        "output_dir": str(args.out),
        "epochs": args.epochs,
        "batch_size": args.batch,
        "grad_accum_steps": args.accum,
        "lr": args.lr,
        "num_workers": args.workers,
        "early_stopping": True,
        "notes": {"proje": "sensa-ai", "veri": "docs/MODEL_ARASTIRMA.md §5"},
    }
    if args.resume:
        kw["resume"] = str(args.resume)
    kw.update(version_kwargs(getattr(model, "_train_config_class", None), device))
    if device == "tpu":
        kw["multi_scale"] = False  # XLA her yeni görüntü boyutunda yeniden derler
        kw["pad_targets_to"] = max_targets(args.data)  # ve her yeni bölge sayısında
        padded_mask_loss()
    t0 = time.perf_counter()
    model.train(**kw)
    info = {"device": device, "epochs": args.epochs, "batch": args.batch, "accum": args.accum}
    info |= {"train_s": round(time.perf_counter() - t0, 1), "torch": torch.__version__}
    if device == "tpu":
        info |= tpu_stats()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "run_info.json").write_text(json.dumps(info))
    print(info)


def max_targets(data: Path) -> int:
    """Eğitim setinde bir görüntüdeki en çok bölge: dolgu hiçbir etiketi atmasın (D-001)."""
    coco = json.loads((data / "train" / "_annotations.coco.json").read_text())
    return max(Counter(a["image_id"] for a in coco["annotations"]).values(), default=1)


def padded_mask_loss() -> None:
    """rfdetr'nin maske kaybına `pad_targets_to` desteği ekler: dolgu satırları sıfır ağırlık alır.

    rfdetr 1.14.2 maskeli modelde dolguyu NotImplementedError ile reddeder; kutu kaybında aynı `valid`
    maskesini kendisi uygular. shortcut: modül işlevlerini geçici değiştirir, rfdetr destekleyince silinir.
    """
    import torch.nn.functional as F
    from rfdetr.models import criterion as c

    original = c.SetCriterion.loss_masks
    if getattr(original, "padded", False):
        return

    def loss_masks(self, outputs, targets, indices, num_boxes):  # type: ignore[no-untyped-def]
        valid = self._matched_valid_mask(targets, indices)
        if valid is None:
            return original(self, outputs, targets, indices, num_boxes)

        def ce(logits, labels, n):  # type: ignore[no-untyped-def]
            pair = F.binary_cross_entropy_with_logits(logits, labels, reduction="none").mean(1)
            return (pair * valid.to(pair)).sum() / n

        def dice(logits, labels, n):  # type: ignore[no-untyped-def]
            p = logits.sigmoid().flatten(1)
            pair = 1 - (2 * (p * labels).sum(-1) + 1) / (p.sum(-1) + labels.sum(-1) + 1)
            return (pair * valid.to(pair)).sum() / n

        bare = [{k: v for k, v in t.items() if k != "valid"} for t in targets]
        saved = c.sigmoid_ce_loss_jit, c.dice_loss_jit
        c.sigmoid_ce_loss_jit, c.dice_loss_jit = ce, dice
        try:
            return original(self, outputs, bare, indices, num_boxes)
        finally:
            c.sigmoid_ce_loss_jit, c.dice_loss_jit = saved

    loss_masks.padded = True  # type: ignore[attr-defined]
    c.SetCriterion.loss_masks = loss_masks


def tpu_stats() -> dict:
    """Derleme sayısı ve süresi (çoksa boyutlar değişiyor demektir), çip belleği."""
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.debug.metrics as met

    compile_data = met.metric_data("CompileTime")  # (adet, toplam ns, örnekler)
    try:
        memory = {k: str(v) for k, v in xm.get_memory_info(torch_xla.device()).items()}
    except RuntimeError:  # XLA işlemcide bellek bilgisi vermez; eğitim özeti yine de yazılsın
        memory = {}
    return {
        "torch_xla": torch_xla.__version__,
        "compile_count": compile_data[0] if compile_data else 0,
        "compile_s": round(compile_data[1] / 1e9, 1) if compile_data else 0.0,
        "memory": memory,
    }


def version_kwargs(config_class: object, device: str) -> dict:
    """rfdetr sürüm farkı: yeni sürüm (Lightning) `device`/`amp` yerine `accelerator` alır.

    Güvenlik (D-001): sürüm destekliyorsa veri seti ızgara görüntüleri diske yazılmaz.
    """
    fields = getattr(config_class, "model_fields", None)
    if not fields or "device" in fields:
        return {"device": device, "amp": device == "cuda"}
    out: dict = {"accelerator": {"cuda": "gpu"}.get(device, device)}
    if "save_dataset_grids" in fields:
        out["save_dataset_grids"] = False
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--src", type=Path, nargs="+", required=True)
    p.add_argument("--neg", type=Path, nargs="*", default=[])
    p.add_argument("--train-only", type=Path, nargs="*", default=[], help="yalnız train'e (ör. autolabel)")
    p.add_argument("--aug-per-image", type=int, default=2, help="train'de özgün görüntü başına en çok kopya")
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch", type=int, default=2)
    t.add_argument("--accum", type=int, default=8)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--workers", type=int, default=2, help="veri yükleme süreçleri (PC: çekirdek sayısı kadar)")
    t.add_argument("--device", default=None, help="cuda / mps / cpu / tpu (boş: otomatik, tpu hariç)")
    t.add_argument("--data", type=Path, default=OUT, help="prepare ya da synthetic çıktısı")
    t.add_argument("--out", type=Path, default=ROOT / "models" / "rfdetr_seg_nano", help="Colab: Drive klasörü")
    t.add_argument("--resume", type=Path, default=None, help="yarım kalan eğitim: <out>/last.ckpt")
    y = sub.add_parser("synthetic", help="kansız deneme seti yaz (TPU / kurulum denemesi)")
    y.add_argument("--n", type=int, default=800)
    y.add_argument("--out", type=Path, default=ROOT / "data" / "vekil" / "egitim")
    args = ap.parse_args()
    if args.cmd == "synthetic":
        synthetic(args.out, args.n)
    elif args.cmd == "prepare":
        prepare(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
