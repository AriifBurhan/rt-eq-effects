"""Draw the application icon (10 equalizer bars) and save packaging/icon.ico.

    python packaging/make_icon.py
"""
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
SIZE = 256
BARS = [0.45, 0.70, 0.85, 0.60, 0.40, 0.55, 0.80, 0.65, 0.50, 0.35]   # bar heights (0..1)


def draw(size: int = SIZE) -> Image.Image:
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, size - 1, size - 1], radius=size // 6, fill="#1a1a19")
    margin, gap = size * 0.14, size * 0.02
    width = (size - 2 * margin - gap * (len(BARS) - 1)) / len(BARS)
    bottom = size - margin
    for i, h in enumerate(BARS):
        x0 = margin + i * (width + gap)
        top = bottom - h * (size - 2 * margin)
        color = "#3987e5" if i % 2 == 0 else "#1baf7a"
        d.rounded_rectangle([x0, top, x0 + width, bottom], radius=width / 3, fill=color)
    return img


if __name__ == "__main__":
    out = HERE / "icon.ico"
    draw().save(out, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    draw().save(HERE / "icon.png")
    print("saved", out)
