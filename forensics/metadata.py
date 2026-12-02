"""Извлечение EXIF и GPS из изображения."""

from dataclasses import dataclass, field
from io import BytesIO
from typing import Optional

from PIL import ExifTags, Image

EXIF_IFD = 0x8769
GPS_IFD = 0x8825


@dataclass
class PhotoMetadata:
    format: Optional[str]
    width: int
    height: int
    exif: dict = field(default_factory=dict)
    gps: dict = field(default_factory=dict)
    text: dict = field(default_factory=dict)
    latitude: Optional[float] = None
    longitude: Optional[float] = None

    @property
    def make(self) -> Optional[str]:
        return _text(self.exif.get("Make"))

    @property
    def model(self) -> Optional[str]:
        return _text(self.exif.get("Model"))

    @property
    def device(self) -> Optional[str]:
        parts = [p for p in (self.make, self.model) if p]
        return " ".join(parts) if parts else None

    @property
    def software(self) -> Optional[str]:
        return _text(self.exif.get("Software"))

    @property
    def date_taken(self) -> Optional[str]:
        return _text(self.exif.get("DateTimeOriginal"))

    @property
    def date_modified(self) -> Optional[str]:
        return _text(self.exif.get("DateTime"))

    @property
    def has_metadata(self) -> bool:
        return bool(self.exif or self.gps or self.text)

    @property
    def has_gps(self) -> bool:
        return self.latitude is not None and self.longitude is not None


def _text(value) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="ignore")
    value = str(value).strip("\x00 ").strip()
    return value or None


def to_degrees(value, ref: str) -> float:
    """Переводит GPS (градусы, минуты, секунды) в десятичные градусы."""
    d, m, s = (float(x) for x in value)
    deg = d + m / 60 + s / 3600
    if str(ref).upper() in ("S", "W"):
        deg = -deg
    return round(deg, 6)


def extract_metadata(data: bytes) -> PhotoMetadata:
    """Читает метаданные из байтов изображения."""
    img = Image.open(BytesIO(data))
    raw = img.getexif()

    exif = {ExifTags.TAGS.get(k, str(k)): v for k, v in raw.items()}
    exif.update({ExifTags.TAGS.get(k, str(k)): v for k, v in raw.get_ifd(EXIF_IFD).items()})
    exif.pop("ExifOffset", None)
    exif.pop("GPSInfo", None)

    gps = {ExifTags.GPSTAGS.get(k, str(k)): v for k, v in raw.get_ifd(GPS_IFD).items()}

    text = {
        str(k): v for k, v in (img.info or {}).items()
        if isinstance(v, str) and k not in ("exif", "icc_profile") and v.strip()
    }

    lat = lon = None
    if "GPSLatitude" in gps and "GPSLongitude" in gps:
        try:
            lat = to_degrees(gps["GPSLatitude"], gps.get("GPSLatitudeRef", "N"))
            lon = to_degrees(gps["GPSLongitude"], gps.get("GPSLongitudeRef", "E"))
        except (TypeError, ValueError, ZeroDivisionError):
            lat = lon = None

    return PhotoMetadata(
        format=img.format,
        width=img.width,
        height=img.height,
        exif=exif,
        gps=gps,
        text=text,
        latitude=lat,
        longitude=lon,
    )


def readable(value) -> str:
    """Превращает значение тега в строку для таблиц и отчётов."""
    if isinstance(value, bytes):
        return value[:40].hex() + ("..." if len(value) > 40 else "")
    return str(value)
