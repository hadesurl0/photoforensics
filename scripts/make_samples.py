"""Создаёт тестовые фото в samples/:
- demo_fake.jpg — «подделка» с EXIF, Photoshop и GPS;
- demo_clean.jpg — фото без метаданных;
- demo_ai_sd.png — картинка со служебным блоком Stable Diffusion;
- demo_ai_xmp.jpg — картинка с меткой IPTC «создано ИИ»;
- demo_copymove.jpg — сцена, где фрагмент скопирован внутри кадра (copy-move);
- demo_c2pa_trusted.jpg / demo_c2pa_tampered.jpg — тестовые файлы с подписью C2PA
  из официального репозитория contentauth/c2pa-python (скачиваются, лицензия MIT/Apache-2.0).
"""

from pathlib import Path

from PIL import Image, ImageDraw
from PIL.PngImagePlugin import PngInfo
from PIL.TiffImagePlugin import IFDRational as R

OUT = Path(__file__).resolve().parent.parent / "samples"

SD_PARAMS = (
    "photo of a cat on a skateboard, golden hour, 35mm\n"
    "Negative prompt: blurry, lowres\n"
    "Steps: 30, Sampler: DPM++ 2M Karras, CFG scale: 7, Seed: 1234567, Size: 800x600, "
    "Model: sd_xl_base_1.0"
)

XMP = (
    '<?xpacket begin="" id="W5M0MpCehiHzreSzNTczkc9d"?>'
    '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    '<rdf:Description rdf:about="" xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/">'
    '<Iptc4xmpExt:DigitalSourceType>http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia'
    '</Iptc4xmpExt:DigitalSourceType></rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>'
)


def gradient(color_a, color_b, size=(800, 600)):
    img = Image.new("RGB", size)
    draw = ImageDraw.Draw(img)
    for y in range(size[1]):
        t = y / size[1]
        c = tuple(int(a + (b - a) * t) for a, b in zip(color_a, color_b))
        draw.line([(0, y), (size[0], y)], fill=c)
    return img


def copymove_scene(size=(900, 600), seed=7):
    """Текстурная «каменистая» сцена + клон фрагмента в другом месте кадра."""
    import numpy as np
    from PIL import ImageFilter
    rng = np.random.default_rng(seed)
    w, h = size
    base = rng.normal(120, 28, (h, w, 3)).clip(0, 255).astype("uint8")
    img = Image.fromarray(base).filter(ImageFilter.GaussianBlur(2))
    draw = ImageDraw.Draw(img)
    for _ in range(140):
        x, y = rng.integers(0, w), rng.integers(0, h)
        r = int(rng.integers(6, 38))
        col = tuple(int(c) for c in rng.integers(30, 230, 3))
        draw.ellipse([x - r, y - int(r * rng.uniform(.5, 1)), x + r, y + r], fill=col,
                     outline=tuple(max(0, c - 60) for c in col), width=2)
    img = img.filter(ImageFilter.GaussianBlur(0.8))
    noise = rng.normal(0, 6, (h, w, 3))
    img = Image.fromarray((np.asarray(img, float) + noise).clip(0, 255).astype("uint8"))
    patch = img.crop((90, 80, 290, 260))
    img.paste(patch, (560, 330))
    return img


C2PA_FIXTURES = {
    "demo_c2pa_trusted.jpg": "tests/fixtures/cloud.jpg",
    "demo_c2pa_tampered.jpg": "tests/fixtures/files-for-reading-tests/XCA.jpg",
}


def fetch_c2pa_fixtures():
    import urllib.request
    base = "https://raw.githubusercontent.com/contentauth/c2pa-python/main/"
    for name, path in C2PA_FIXTURES.items():
        target = OUT / name
        if target.exists():
            continue
        try:
            with urllib.request.urlopen(base + path, timeout=20) as r:
                target.write_bytes(r.read())
        except Exception as exc:  # без сети просто пропускаем
            print(f"Не скачал {name}: {exc}")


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

    png = PngInfo()
    png.add_text("parameters", SD_PARAMS)
    gradient((240, 90, 140), (40, 200, 190)).save(OUT / "demo_ai_sd.png", pnginfo=png)

    ai = gradient((90, 220, 120), (30, 60, 160))
    ai_exif = ai.getexif()
    ai_exif[0x0131] = "Adobe Firefly"
    ai.save(OUT / "demo_ai_xmp.jpg", exif=ai_exif, xmp=XMP.encode())

    copymove_scene().save(OUT / "demo_copymove.jpg", quality=92)
    fetch_c2pa_fixtures()
    print(f"Готово: {OUT}")


if __name__ == "__main__":
    main()
