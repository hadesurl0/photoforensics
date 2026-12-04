from pathlib import Path

import pytest

from forensics import build_report, detect, extract_metadata
from forensics.ai_detect import ml_available
from forensics.fetch import FetchError, check_url, find_og_image

SAMPLES = Path(__file__).resolve().parent.parent / "samples"


def ai_of(name):
    data = (SAMPLES / name).read_bytes()
    return detect(data, extract_metadata(data).exif)


def test_stable_diffusion_png():
    ai = ai_of("demo_ai_sd.png")
    assert ai.metadata_says_ai
    assert "Stable Diffusion" in ai.generator


def test_iptc_and_software_marker():
    ai = ai_of("demo_ai_xmp.jpg")
    assert any("trainedAlgorithmicMedia" in s for s in ai.signals)
    assert ai.generator == "Adobe Firefly"


def test_real_photos_have_no_ai_signals():
    assert not ai_of("demo_fake.jpg").signals
    assert not ai_of("demo_clean.jpg").signals


def test_ai_verdict():
    report = build_report((SAMPLES / "demo_ai_sd.png").read_bytes(), "demo_ai_sd.png")
    assert "нейросет" in report["verdict"]
    assert "parameters" in report["text"]


def test_c2pa_hides_no_metadata_warning():
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (300, 300)).save(buf, "PNG")
    data = buf.getvalue() + b"c2pa claim_generator OpenAI-API"
    report = build_report(data, "x.png")
    codes = {f["code"] for f in report["findings"]}
    assert "NO_METADATA" not in codes and "NO_EXIF" in codes
    assert report["ai"]["generator"].startswith("OpenAI")


def test_screenshot_detected():
    import io
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
    info = PngInfo()
    info.add_itxt("XML:com.adobe.xmp", '<x:xmpmeta><exif:UserComment>Screenshot</exif:UserComment></x:xmpmeta>')
    buf = io.BytesIO()
    Image.new("RGB", (1170, 2532)).save(buf, "PNG", pnginfo=info)
    report = build_report(buf.getvalue(), "IMG_0001.PNG")
    assert "SCREENSHOT" in {f["code"] for f in report["findings"]}
    assert "скриншот" in report["verdict"]


def test_og_image_parsing():
    html = '<html><head><meta property="og:image" content="/img/photo.jpg?a=1&amp;b=2"></head></html>'
    assert find_og_image(html, "https://example.com/item/42") == "https://example.com/img/photo.jpg?a=1&b=2"
    assert find_og_image("<html></html>", "https://example.com") is None


@pytest.mark.parametrize("url", ["ftp://example.com/a.jpg", "file:///etc/passwd", "not a url",
                                 "http://127.0.0.1/a.jpg", "http://192.168.1.1/a.jpg", "http://localhost/a.jpg"])
def test_bad_urls_rejected(url):
    with pytest.raises(FetchError):
        check_url(url)


@pytest.mark.skipif(not ml_available(), reason="нужен requirements-ml.txt")
def test_ml_probability_range():
    data = (SAMPLES / "demo_fake.jpg").read_bytes()
    ai = detect(data, use_ml=True)
    assert ai.ml_error is None
    assert 0.0 <= ai.ml_probability <= 1.0
