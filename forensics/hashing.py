"""Цифровой отпечаток файла (chain of custody)."""

import hashlib


def file_hashes(data: bytes) -> dict:
    """Возвращает MD5, SHA-1 и SHA-256 для байтов файла."""
    return {
        "md5": hashlib.md5(data).hexdigest(),
        "sha1": hashlib.sha1(data).hexdigest(),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
