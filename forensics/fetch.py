"""Загрузка изображения по ссылке (прямая ссылка на картинку или страница с og:image)."""

import ipaddress
import re
import socket
from html import unescape
from io import BytesIO
from typing import Optional, Tuple
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

from PIL import Image

MAX_BYTES = 25 * 1024 * 1024
TIMEOUT = 15
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) PhotoForensics/1.1"

OG_RE = re.compile(
    r'<meta[^>]+(?:property|name)=["\'](?:og:image(?::secure_url)?|twitter:image)["\'][^>]*>', re.I
)
CONTENT_RE = re.compile(r'content=["\']([^"\']+)["\']', re.I)


class FetchError(Exception):
    pass


def check_url(url: str) -> str:
    """Проверяет ссылку: только http(s) и только публичные адреса."""
    url = (url or "").strip()
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise FetchError("Нужна ссылка вида https://…")
    try:
        infos = socket.getaddrinfo(parsed.hostname, None)
    except socket.gaierror:
        raise FetchError(f"Не удалось найти сайт {parsed.hostname}")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            raise FetchError("Ссылки на локальные и внутренние адреса запрещены.")
    return url


def find_og_image(html: str, base_url: str) -> Optional[str]:
    """Достаёт ссылку на главную картинку страницы (og:image / twitter:image)."""
    for tag in OG_RE.findall(html):
        m = CONTENT_RE.search(tag)
        if m:
            return urljoin(base_url, unescape(m.group(1)))
    return None


def _download(url: str) -> Tuple[bytes, str, str]:
    check_url(url)
    req = Request(url, headers={"User-Agent": UA, "Accept": "image/*,text/html;q=0.9,*/*;q=0.5"})
    try:
        with urlopen(req, timeout=TIMEOUT) as r:
            final_url = r.geturl()
            check_url(final_url)
            ctype = (r.headers.get("Content-Type") or "").lower()
            data = r.read(MAX_BYTES + 1)
    except FetchError:
        raise
    except Exception as e:
        raise FetchError(f"Не удалось скачать: {e}")
    if len(data) > MAX_BYTES:
        raise FetchError("Файл больше 25 МБ.")
    return data, ctype, final_url


def _is_image(data: bytes) -> bool:
    try:
        Image.open(BytesIO(data)).verify()
        return True
    except Exception:
        return False


def fetch_image(url: str) -> Tuple[bytes, str, str]:
    """Возвращает (байты, имя файла, итоговый URL картинки)."""
    data, ctype, final_url = _download(url)

    if not _is_image(data):
        if "html" not in ctype and not data[:512].lstrip().lower().startswith((b"<!doctype", b"<html")):
            raise FetchError("По ссылке не изображение и не веб-страница.")
        img_url = find_og_image(data.decode("utf-8", "ignore"), final_url)
        if not img_url:
            raise FetchError("На странице не найдено главное изображение (og:image). Дайте прямую ссылку на фото.")
        data, ctype, final_url = _download(img_url)
        if not _is_image(data):
            raise FetchError("Ссылка из og:image не открывается как изображение.")

    name = urlparse(final_url).path.rsplit("/", 1)[-1] or "image"
    if "." not in name:
        fmt = (Image.open(BytesIO(data)).format or "img").lower()
        name = f"{name}.{fmt}"
    return data, name[:100], final_url
