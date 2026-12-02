"""PhotoForensics — криминалистический анализ метаданных фотографий."""

from .analysis import Finding, analyze
from .hashing import file_hashes
from .metadata import PhotoMetadata, extract_metadata
from .report import build_report, report_to_json, report_to_text

__version__ = "1.0.0"

__all__ = [
    "Finding",
    "PhotoMetadata",
    "analyze",
    "build_report",
    "extract_metadata",
    "file_hashes",
    "report_to_json",
    "report_to_text",
]
