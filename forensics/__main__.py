"""CLI: python -m forensics photo.jpg|URL [--ml] [--pixels] [--pdf out.pdf] [--case N] [--json] [-o report.txt]"""

import argparse
import sys
from pathlib import Path

from .fetch import FetchError, fetch_image
from .report import build_report, report_to_json, report_to_text


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m forensics", description="Криминалистический анализ фото")
    parser.add_argument("files", nargs="+", help="пути к изображениям или ссылки http(s)://")
    parser.add_argument("--ml", action="store_true", help="нейросетевая проверка на ИИ (нужен requirements-ml.txt)")
    parser.add_argument("--pixels", action="store_true", help="анализ пикселей: ELA, шум, copy-move")
    parser.add_argument("--pdf", help="сохранить PDF-заключение (для одного файла)")
    parser.add_argument("--case", help="номер дела для заключения")
    parser.add_argument("--examiner", help="ФИО эксперта для заключения")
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
            case = {"case_id": args.case, "examiner": args.examiner}
            report = build_report(data, fname, use_ml=args.ml, source=src,
                                  pixels=args.pixels or bool(args.pdf), case=case)
            if args.pdf and len(args.files) == 1:
                from io import BytesIO

                from PIL import Image

                from .report_pdf import build_pdf
                images = {**report["_images"], "original": Image.open(BytesIO(data))}
                Path(args.pdf).write_bytes(build_pdf(report, images, case))
                print(f"PDF-заключение сохранено: {args.pdf}", file=sys.stderr)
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
