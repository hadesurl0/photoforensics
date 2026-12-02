"""Создаёт тестовые фото в samples/: «подделку» с EXIF и GPS и «чистое» фото без метаданных."""

from pathlib import Path

from PIL import Image, ImageDraw
from PIL.TiffImagePlugin import IFDRational as R

OUT = Path(__file__).resolve().parent.parent / "samples"


def gradient(color_a, color_b, size=(800, 600)):
    img = Image.new("RGB", size)
    draw = ImageDraw.Draw(img)
    for y in range(size[1]):
        t = y / size[1]
        c = tuple(int(a + (b - a) * t) for a, b in zip(color_a, color_b))
        draw.line([(0, y), (size[0], y)], fill=c)
    return img


def main():
    OUT.mkdir(exist_ok=True)

    fake = gradient((255, 170, 80), (120, 60, 160))
    exif = fake.getexif()
    exif[0x010F] = "Apple"
    exif[0x0110] = "iPhone 13"
    exif[0x0131] = "Adobe Photoshop 25.0"
    exif[0x0132] = "2026:11:20 18:00:00"
    exif.get_ifd(0x8769)[0x9003] = "2026:11:15 14:32:10"
    gps = exif.get_ifd(0x8825)
    gps[1] = "N"
    gps[2] = (R(43), R(14), R(3600, 100))
    gps[3] = "E"
    gps[4] = (R(76), R(53), R(2400, 100))
    fake.save(OUT / "demo_fake.jpg", exif=exif)

    gradient((60, 140, 220), (20, 40, 90)).save(OUT / "demo_clean.jpg")
    print(f"Готово: {OUT}")


if __name__ == "__main__":
    main()
