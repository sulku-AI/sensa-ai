"""README demosu: çizilmiş, kansız bir sahnede (kırmızı balon) hattın gerçek çıktısı.

    python -m tools.readme_demo docs/assets/demo.webp

Sahne kodla çizilir; tespit `ColorProxyDetector` (eğitilmiş model değil), iz ve bulanıklık ürünün kendi
kodudur. CI yalnız bu dosyanın yolunu medya denetiminden muaf tutar (D-025).
"""

from __future__ import annotations

import argparse
import math
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from sensa_ai import blur, config, pipeline
from sensa_ai.detect import ColorProxyDetector

W, H, FPS, SECONDS = 960, 640, 24, 6
INK, PAPER = (24, 28, 44), (246, 243, 236)


def background() -> Image.Image:
    y = np.linspace(0, 1, H)[:, None, None]
    top, low = np.array([58, 76, 120]), np.array([244, 206, 170])
    img = Image.fromarray(np.broadcast_to(top * (1 - y) + low * y, (H, W, 3)).astype(np.uint8))
    d = ImageDraw.Draw(img)
    d.ellipse((640, 250, 780, 390), fill=(255, 236, 200))
    for base, amp, k, color in (
        (430, 46, 0.008, (120, 126, 158)),
        (500, 38, 0.012, (76, 92, 126)),
        (570, 26, 0.017, INK),
    ):
        ridge = [
            (x, base + amp * math.sin(x * k + base) + amp * 0.4 * math.sin(x * k * 2.7)) for x in range(0, W + 8, 8)
        ]
        d.polygon([(0, H), *ridge, (W, H)], fill=color)
    return img


def scene(bg: Image.Image, t: float) -> np.ndarray:
    """RGB kare. Balon soldan girer, sağdan çıkar; döngü başı ve sonu boş sahnedir."""
    img = bg.copy()
    d = ImageDraw.Draw(img)
    x = -110 + (W + 220) * t / SECONDS
    y = 250 + 34 * math.sin(t * 1.9)
    d.line([(x + 7 * math.sin(i / 3 + t * 3), y + 92 + i * 9) for i in range(15)], fill=PAPER, width=3)
    d.polygon([(x, y + 82), (x - 11, y + 99), (x + 11, y + 99)], fill=(178, 22, 30))
    d.ellipse((x - 70, y - 84, x + 70, y + 86), fill=(206, 28, 36))
    for dx, dy in (
        (-34, -34),
        (6, -50),
        (40, -18),
        (-8, -8),
        (-46, 14),
        (28, 26),
        (-14, 44),
    ):  # desen: bulanınca kaybolur
        d.ellipse((x + dx - 9, y + dy - 9, x + dx + 9, y + dy + 9), fill=PAPER)
    return np.asarray(img)


def make(out: Path) -> Path:
    bg = background()
    frames = [scene(bg, i / FPS) for i in range(FPS * SECONDS)]
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "scene.mp4"
        vw = cv2.VideoWriter(str(clip), cv2.VideoWriter.fourcc(*"mp4v"), FPS, (W, H))
        for f in frames:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()
        bt = pipeline.analyze(clip, ColorProxyDetector(), config.load_prompts()["proxy"])
    b = config.load()["blur"]
    font = ImageFont.load_default(size=19)
    sheets = []
    for i, f in enumerate(frames[::2]):
        regions = bt.active_regions(i * 2 / FPS, **blur.timing(b))
        mask = blur.region_mask((H, W), regions, int(b["dilate_px"]), int(b["feather_px"]))
        sheet = Image.new("RGB", (W, H // 2 + 44), INK)
        d = ImageDraw.Draw(sheet)
        for k, (img, text) in enumerate(((f, "Original"), (blur.apply(f, mask, b["sigma_px"]), "With Sensa AI"))):
            sheet.paste(
                Image.fromarray(img).resize((W // 2 - 2, H // 2), Image.Resampling.LANCZOS), (k * (W // 2 + 2), 44)
            )
            d.text((k * (W // 2 + 2) + 16, 11), text, font=font, fill=PAPER)
        sheets.append(sheet)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheets[0].save(out, save_all=True, append_images=sheets[1:], duration=2000 // FPS, loop=0, quality=82, method=6)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    print("->", make(ap.parse_args().out))


if __name__ == "__main__":
    main()
