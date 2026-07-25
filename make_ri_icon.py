#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Generate RI app icon assets.

Creates:
- ri_icon.png
- ri_icon.ico
"""

from __future__ import annotations

import os

from PIL import Image, ImageDraw, ImageFont


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PNG_PATH = os.path.join(BASE_DIR, "ri_icon.png")
ICO_PATH = os.path.join(BASE_DIR, "ri_icon.ico")


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\seguiemj.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def main() -> None:
    size = 256
    img = Image.new("RGBA", (size, size), (17, 24, 39, 255))
    draw = ImageDraw.Draw(img)

    draw.rounded_rectangle((18, 18, size - 18, size - 18), radius=42, outline=(55, 65, 81, 255), width=4, fill=(17, 24, 39, 255))
    draw.ellipse((48, 48, 146, 146), fill=(245, 158, 11, 255), outline=None)
    draw.ellipse((76, 76, 118, 118), fill=(17, 24, 39, 255), outline=None)

    ring_points = [(160, 74), (192, 92), (192, 128), (160, 146), (128, 128), (128, 92)]
    draw.polygon(ring_points, outline=(249, 250, 251, 255), fill=None)
    draw.line([160, 74, 160, 146], fill=(249, 250, 251, 255), width=4)
    draw.line([128, 92, 192, 128], fill=(249, 250, 251, 255), width=4)
    draw.line([128, 128, 192, 92], fill=(249, 250, 251, 255), width=4)

    font = load_font(54)
    draw.text((72, 168), "RI", fill=(249, 250, 251, 255), font=font)
    sub_font = load_font(22)
    draw.text((70, 214), "Predictor", fill=(203, 213, 225, 255), font=sub_font)

    img.save(PNG_PATH)
    img.save(ICO_PATH, format="ICO", sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)])
    print(PNG_PATH)
    print(ICO_PATH)


if __name__ == "__main__":
    main()
