"""PhotoForensics — криминалистический анализ фотографий: метаданные, C2PA, пиксели, ИИ."""

from .ai_detect import AIResult, detect
from .analysis import Finding, analyze, analyze_ai
from .fetch import FetchError, fetch_image
from .hashing import file_hashes
from .metadata import PhotoMetadata, extract_metadata
from .report import build_report, report_to_json, report_to_text

__version__ = "2.0.0"

__all__ = [
    "AIResult",
    "FetchError",
    "Finding",
    "PhotoMetadata",
    "analyze",
    "analyze_ai",
    "detect",
    "fetch_image",
    "build_report",
    "extract_metadata",
    "file_hashes",
    "report_to_json",
    "report_to_text",
]
