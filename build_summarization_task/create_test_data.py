"""Expand each bilingual news pair into four Alpaca test records."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

if __package__:
    from .extract_by_error_type import PROCESSED_DIR, SCRIPT_DIR, single_name
else:
    from extract_by_error_type import PROCESSED_DIR, SCRIPT_DIR, single_name


def load_mapping(name):
    path = SCRIPT_DIR / name
    if path.suffix == ".jsonl" and not path.exists():
        path = path.with_suffix(".json")
    with path.open(encoding="utf-8-sig") as stream:
        if path.suffix == ".jsonl":
            records = (json.loads(line) for line in stream if line.strip())
        else:
            records = [json.load(stream)]
        mapping = {}
        for record in records:
            if not isinstance(record, dict):
                raise ValueError(f"{path.name} must map language codes to text")
            for code, text in record.items():
                if code in mapping or not isinstance(text, str) or not text.strip():
                    raise ValueError(f"Duplicate or invalid entry for {code} in {path.name}")
                mapping[code] = text
    return mapping


def alpaca_records(sample, instructions, tags, template):
    first, second = sample["news"]
    languages = (first["lang_abbr"], second["lang_abbr"])
    if languages[0] == languages[1]:
        raise ValueError("Expected two different report languages")
    for left, right in ((first, second), (second, first)):
        for code in languages:
            content = template.format(
                tag=tags[code],
                title1=left["title"], article1=left["article"],
                title2=right["title"], article2=right["article"],
            )
            yield {
                "instruction": instructions[code],
                "input": content,
                "output": "",
                "instruction_lang_code": code,
                "ID_event": sample["id"],
                "ID_news1": left["id"],
                "ID_news2": right["id"],
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_folder", type=single_name, default="GlobeSumm")
    parser.add_argument("--input", type=single_name, required=True)
    parser.add_argument("--output", type=single_name, required=True)
    parser.add_argument("--instruction", type=single_name, required=True)
    parser.add_argument("--news_tag", type=single_name, required=True)
    parser.add_argument("--input_template", type=single_name, default="news_pair.txt",
                        help="Input template filename relative to the script directory")
    args = parser.parse_args()
    folder = PROCESSED_DIR / args.data_folder
    source = folder / args.input
    target = folder / args.output
    if source.resolve() == target.resolve():
        parser.error("input and output must be different files")

    instructions = load_mapping(args.instruction)
    tags = load_mapping(args.news_tag)
    template = (SCRIPT_DIR / args.input_template).read_text(encoding="utf-8-sig").rstrip("\n")
    count = 0
    with source.open(encoding="utf-8-sig") as stream:
        output = NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=folder, delete=False)
        temporary = Path(output.name)
        try:
            with output:
                for number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        sample = json.loads(line)
                        for record in alpaca_records(sample, instructions, tags, template):
                            output.write(json.dumps(record, ensure_ascii=False) + "\n")
                            count += 1
                    except (KeyError, TypeError, ValueError) as error:
                        raise ValueError(f"Input line {number}: {error}") from error
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Wrote {count} Alpaca records to {target}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from None
