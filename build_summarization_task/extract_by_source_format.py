"""Keep complete JSONL pairs when both reports match the source and format filters."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

if __package__:
    from .extract_by_error_type import PROCESSED_DIR, single_name
else:
    from extract_by_error_type import PROCESSED_DIR, single_name


SOURCES = {"original", "republish", "unsure"}
FORMATS = {"brief", "standard", "long", "live_update"}


def parse_labels(value, allowed):
    labels = {item.strip() for item in value.split(",")}
    if not labels <= allowed:
        raise argparse.ArgumentTypeError(
            f"expected comma-separated labels from: {', '.join(sorted(allowed))}"
        )
    return labels


def matching_lines(stream, sources, formats):
    for number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            news = json.loads(line)["news"]
            if not isinstance(news, list) or len(news) != 2:
                raise ValueError("news must contain exactly two reports")
            for report in news:
                if report["source"] not in SOURCES or report["format"] not in FORMATS:
                    raise ValueError("invalid report source or format")
            if all(report["source"] in sources and report["format"] in formats for report in news):
                yield line
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Input line {number}: {error}") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_folder", type=single_name, default="GlobeSumm")
    parser.add_argument("--input", type=single_name, required=True)
    parser.add_argument("--output", type=single_name, required=True)
    parser.add_argument("--extract_sources", required=True, type=lambda value: parse_labels(value, SOURCES))
    parser.add_argument("--extract_formats", required=True, type=lambda value: parse_labels(value, FORMATS))
    args = parser.parse_args()
    folder = PROCESSED_DIR / args.data_folder
    source = folder / args.input
    target = folder / args.output
    if source.resolve() == target.resolve():
        parser.error("input and output must be different files")

    count = 0
    with source.open(encoding="utf-8-sig", newline="") as stream:
        output = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=folder, delete=False)
        temporary = Path(output.name)
        try:
            with output:
                for line in matching_lines(stream, args.extract_sources, args.extract_formats):
                    output.write(line)
                    count += 1
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Wrote {count} matching samples to {target}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from None
