"""CLI: python -m forensics photo.jpg [--json] [-o report.txt]"""

import argparse
import sys
from pathlib import Path

from .report import build_report, report_to_json, report_to_text


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m forensics", description="Анализ метаданных фото")
    parser.add_argument("files", nargs="+", help="пути к изображениям")
    parser.add_argument("--json", action="store_true", help="вывод в JSON")
    parser.add_argument("-o", "--output", help="сохранить отчёт в файл (для одного файла)")
    args = parser.parse_args(argv)

    out = []
    code = 0
    for name in args.files:
        path = Path(name)
        if not path.is_file():
            print(f"Файл не найден: {path}", file=sys.stderr)
            code = 1
            continue
        try:
            report = build_report(path.read_bytes(), path.name)
        except Exception as e:
            print(f"Не удалось обработать {path}: {e}", file=sys.stderr)
            code = 1
            continue
        out.append(report_to_json(report) if args.json else report_to_text(report))

    text = "\n\n".join(out)
    if args.output and len(args.files) == 1 and out:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"Отчёт сохранён: {args.output}")
    elif text:
        print(text)
    return code


if __name__ == "__main__":
    sys.exit(main())
