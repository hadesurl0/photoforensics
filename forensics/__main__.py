"""CLI: python -m forensics photo.jpg|URL [--ml] [--json] [-o report.txt]"""

import argparse
import sys
from pathlib import Path

from .fetch import FetchError, fetch_image
from .report import build_report, report_to_json, report_to_text


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m forensics", description="Анализ метаданных фото")
    parser.add_argument("files", nargs="+", help="пути к изображениям или ссылки http(s)://")
    parser.add_argument("--ml", action="store_true", help="нейросетевая проверка на ИИ (нужен requirements-ml.txt)")
    parser.add_argument("--json", action="store_true", help="вывод в JSON")
    parser.add_argument("-o", "--output", help="сохранить отчёт в файл (для одного файла)")
    args = parser.parse_args(argv)

    out = []
    code = 0
    for name in args.files:
        try:
            if name.startswith(("http://", "https://")):
                data, fname, src = fetch_image(name)
            else:
                path = Path(name)
                if not path.is_file():
                    print(f"Файл не найден: {path}", file=sys.stderr)
                    code = 1
                    continue
                data, fname, src = path.read_bytes(), path.name, None
            report = build_report(data, fname, use_ml=args.ml, source=src)
        except FetchError as e:
            print(f"{name}: {e}", file=sys.stderr)
            code = 1
            continue
        except Exception as e:
            print(f"Не удалось обработать {name}: {e}", file=sys.stderr)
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
