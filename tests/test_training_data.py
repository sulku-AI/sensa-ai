"""Eğitim verisi hazırlığı ve eğitilmiş model değerlendirmesi: torch gerektirmez, sentetik veri."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sensa_ai import models


def test_split_keeps_augmented_copies_together(tmp_path: Path) -> None:
    """Roboflow artırma kopyaları ve aynı videonun kareleri farklı bölümlere düşmez (sızıntı yok)."""
    from tools import train_rfdetr as tr

    items = []
    for split in ("train", "valid", "test"):
        for g in range(30):
            base = f"{split}{g}_jpg"
            n = 3 if split == "train" else 1
            for k in range(n):
                p = tmp_path / "ds" / split / f"{base}.rf.{k:032x}.jpg"
                items.append((p, 10, 10, [], f"ds:{tr.group_key(p)}", split))
    for v in range(20):
        for f in range(5):
            p = tmp_path / "al" / "images" / f"vid{v}_{f * 10:07d}.jpg"
            items.append((p, 10, 10, [], f"al:{tr.group_key(p)}", None))
    out = tr.split_items(items, aug_per_image=2)
    where: dict[str, set[str]] = {}
    for split, rows in out.items():
        for r in rows:
            where.setdefault(r[4], set()).add(split)
    assert all(len(s) == 1 for s in where.values())
    assert len(where) == 90 + 20
    assert len(out["valid"]) >= 30 and len(out["test"]) >= 30
    assert sum(1 for r in out["train"] if r[4].startswith("ds:")) == 30 * 2  # grup başına en çok 2 kopya
    assert sum(1 for r in out["test"] if r[4].startswith("ds:")) == 30


def test_train_only_source_goes_to_train_frame_by_frame(tmp_path: Path) -> None:
    """Kendi etiketimiz (autolabel) ölçüme sızmaz ve tek video 2 kareye inmez."""
    import json

    from tools import train_rfdetr as tr

    al = tmp_path / "autolabel"
    al.mkdir()
    imgs = [{"id": i + 1, "file_name": f"images/ep1_{i * 24:07d}.jpg", "width": 10, "height": 10} for i in range(40)]
    (al / "_annotations.coco.json").write_text(json.dumps({"images": imgs, "annotations": []}))
    out = tr.split_items(tr.collect([], [], [al]), aug_per_image=2)
    assert len(out["train"]) == 40 and not out["valid"] and not out["test"]


def test_pred_mask_uses_polygon_when_present() -> None:
    from sensa_ai.detect import Detection
    from tools import evaluate

    tri = Detection("blood", (0.0, 0.0, 1.0, 1.0), 1.0, [[0.0, 0.0, 1.0, 0.0, 0.0, 1.0]])
    m = evaluate.pred_mask((100, 100), [tri], 0)
    assert 0.4 < m.mean() < 0.6  # kutu olsaydı 1.0
    box = Detection("x", (0.0, 0.0, 0.5, 0.5), 1.0)
    assert evaluate.pred_mask((100, 100), [box], 0).mean() == pytest.approx(0.25)


def test_seg_detector_returns_polygons() -> None:
    """RF-DETR çıktısı (supervision.Detections biçimi) kutu + maskeden poligona çevrilir."""
    from types import SimpleNamespace

    mask = np.zeros((1, 40, 80), bool)
    mask[0, 10:30, 20:60] = True

    class Fake:
        def predict(self, image: object, threshold: float) -> SimpleNamespace:
            return SimpleNamespace(xyxy=np.array([[20.0, 10.0, 60.0, 30.0]]), confidence=np.array([0.9]), mask=mask)

    det = models.SegDetector(Fake(), "cpu", 0.5, "x.pth")
    (d,) = det(np.zeros((40, 80, 3), np.uint8), ["ignored"])
    assert d.box == pytest.approx((0.25, 0.25, 0.75, 0.75))
    assert d.poly and len(d.poly[0]) >= 6


def test_rfdetr_version_kwargs() -> None:
    from tools import train_rfdetr as tr

    class New:
        model_fields = {"accelerator": 1, "save_dataset_grids": 1, "amp_dtype": 1}

    assert tr.version_kwargs(New, "cuda") == {"accelerator": "gpu", "save_dataset_grids": False}
    assert tr.version_kwargs(None, "mps") == {"device": "mps", "amp": False}


def test_synthetic_training_set(tmp_path: Path) -> None:
    from tools import train_rfdetr as tr

    assert tr.version_kwargs(type("C", (), {"model_fields": {"accelerator": 1}}), "tpu") == {"accelerator": "tpu"}
    tr.synthetic(tmp_path, 12, size=96)
    ann = tmp_path / "train" / "_annotations.coco.json"
    d = json.loads(ann.read_text())
    assert len(d["images"]) == 12 and d["annotations"]
    counts = [sum(a["image_id"] == i["id"] for a in d["annotations"]) for i in d["images"]]
    assert tr.max_targets(tmp_path) == max(counts)
    assert all(min(a["bbox"]) >= 0 and a["bbox"][0] + a["bbox"][2] <= 96 for a in d["annotations"])


def test_padded_mask_loss_matches_unpadded() -> None:
    """Dolgu satırları maske kaybını da gradyanı da değiştirmez."""
    pytest.importorskip("rfdetr")
    import torch
    from rfdetr.models.criterion import SetCriterion
    from rfdetr.utilities.tensors import pad_targets_to_fixed_count

    from tools import train_rfdetr as tr

    crit = SetCriterion.__new__(SetCriterion)
    torch.nn.Module.__init__(crit)
    crit.mask_point_sample_ratio = 16
    # her maske sabit değerli: rastgele nokta seçimi kaybı etkilemez
    level = torch.arange(10.0).reshape(2, 5, 1, 1) / 5 - 1
    fill = torch.tensor([1, 0, 1], dtype=torch.bool)[:, None, None]
    targets = [
        {"boxes": torch.rand(n, 4), "labels": torch.zeros(n, dtype=torch.int64), "masks": fill[:n].expand(n, 32, 32)}
        for n in (3, 1)
    ]
    real = [(torch.tensor([4, 0, 2]), torch.tensor([0, 1, 2])), (torch.tensor([1]), torch.tensor([0]))]
    pad = [
        (torch.tensor([4, 0, 2, 1]), torch.tensor([0, 1, 2, 3])),
        (torch.tensor([1, 0, 3, 4]), torch.tensor([0, 1, 2, 3])),
    ]
    tr.padded_mask_loss()

    def run(t: object, idx: object) -> tuple[list[float], torch.Tensor]:
        x = level.expand(2, 5, 16, 16).clone().requires_grad_()
        out = crit.loss_masks({"pred_masks": x}, t, idx, torch.tensor(4.0))
        sum(out.values()).backward()
        return [float(v) for v in out.values()], x.grad.sum((-1, -2))

    a, ga = run(targets, real)
    b, gb = run(pad_targets_to_fixed_count(targets, 4), pad)
    assert a == pytest.approx(b, abs=1e-5) and torch.allclose(ga, gb, atol=1e-5)


def test_make_detector_routes_checkpoints(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list[str] = []
    monkeypatch.setattr(models.SegDetector, "from_checkpoint", classmethod(lambda cls, p, device=None: seen.append(p)))
    models.make_detector("rfdetr_seg")
    models.make_detector(f"rfdetr:{tmp_path / 'a.pth'}")
    models.make_detector(str(tmp_path / "b.pth"))
    assert seen == [
        "models/rfdetr_seg_nano/checkpoint_best_total.pth",
        str(tmp_path / "a.pth"),
        str(tmp_path / "b.pth"),
    ]


def test_seg_checkpoint_missing_is_clear() -> None:
    with pytest.raises(FileNotFoundError, match="Drive"):
        models.SegDetector.from_checkpoint("models/yok.pth")


def test_evaluate_end_to_end_with_sources(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Sentetik kareler: sol yarıda 'bölge' bulan sahte dedektör; kaynak dökümü ve güven aralığı yazılır."""
    import json
    import sys

    import cv2

    from sensa_ai.detect import Detection
    from tools import evaluate

    split = tmp_path / "egitim" / "test"
    split.mkdir(parents=True)
    imgs, anns = [], []
    for k in range(6):
        cv2.imwrite(str(split / f"{k}.png"), np.full((40, 40, 3), 128, np.uint8))
        imgs.append({"id": k, "file_name": f"{k}.png", "width": 40, "height": 40, "source": "a" if k < 3 else "b"})
        if k % 3:
            anns.append({"image_id": k, "bbox": [0, 0, 20, 40], "segmentation": [[0, 0, 20, 0, 20, 40, 0, 40]]})
    (split / "_annotations.coco.json").write_text(json.dumps({"images": imgs, "annotations": anns}))

    class Fake:
        box_threshold = text_threshold = 0.3
        device = "cpu"
        name = "sahte.pth"

        def __call__(self, frame: np.ndarray, prompts: list[str]) -> list[Detection]:
            return [Detection("blood", (0.0, 0.0, 0.5, 1.0), 0.9)]

    monkeypatch.setattr(models, "make_detector", lambda *a, **k: Fake())
    monkeypatch.setattr(models, "detector_name", lambda d: d.name)
    res = tmp_path / "sonuc"
    argv = ["ev", "--pos", str(split), "--empty-as-neg", "--no-gate", "--results", str(res)]
    monkeypatch.setattr(sys, "argv", argv)
    evaluate.main()
    out = json.loads(next(res.glob("*_eval_sahte_*_k0.3.json")).read_text())
    assert out["pozitif_goruntu"] == 4 and out["negatif_goruntu"] == 2
    assert out["yakalama_orani"] == 1.0 and out["negatif_yanlis_alarm_orani"] == 1.0
    assert set(out["kaynaklar"]) == {"a", "b"}
    assert out["yakalama_alt_95"] < 1.0


def test_default_falls_back_to_owlv2_and_no_tracker(monkeypatch: pytest.MonkeyPatch) -> None:
    from sensa_ai import tracking

    seen: list[str] = []

    def missing(cls: object, p: str, device: str | None = None) -> None:
        raise FileNotFoundError("kontrol noktası yok")

    monkeypatch.setattr(models.SegDetector, "from_checkpoint", classmethod(missing))
    monkeypatch.setattr(models.TextDetector, "from_pretrained", classmethod(lambda cls, m, device=None: seen.append(m)))
    gd = models.build_default()
    assert seen and seen[0].startswith("google/owlv2") and gd.gate is None  # D-016: kapı varsayılan kapalı
    with pytest.raises(FileNotFoundError):
        models.make_detector("rfdetr_seg")  # açıkça istenince sessizce düşmez
    assert tracking.maybe_tracker() is None  # D-016: takip varsayılan kapalı


def test_relabel_events_turns_out_of_range_detections_into_negatives(tmp_path: Path) -> None:
    from tools import relabel_events as rl

    assert rl.parse_ranges("1:00-2:00, 5-6") == [(60.0, 120.0), (300.0, 360.0)]
    imgs = [{"id": i, "file_name": f"images/ep_{i * 25:07d}.jpg", "width": 4, "height": 4} for i in (1, 2, 3, 4)]
    anns = [
        {"id": 1, "image_id": 1, "score": 0.9, "bbox": [0, 0, 1, 1]},  # t=1 s, aralık dışı -> negatif
        {"id": 2, "image_id": 3, "score": 0.9, "bbox": [0, 0, 1, 1]},  # t=3 s, içeride, güçlü -> pozitif
        {"id": 3, "image_id": 4, "score": 0.3, "bbox": [0, 0, 1, 1]},  # t=4 s, içeride, zayıf -> atılır
    ]
    coco, st = rl.relabel({"images": imgs, "annotations": anns}, "ep", 25.0, [(5.0, 10.0)], 0.5)
    assert [a["id"] for a in coco["annotations"]] == [2]
    assert st["negatif_oldu"] == 1 and st["pozitif_kaldi"] == 1 and st["atildi"] == 1
    assert {i["id"] for i in coco["images"]} == {1, 2, 3}
