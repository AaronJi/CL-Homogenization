"""Convert Q1 or Q2 instances to Alpaca JSONL without exposing silver answers in prompts."""

import argparse
from pathlib import Path, PureWindowsPath
from string import Formatter

if __package__:
    from . import qa_common as qa, qa_io
else:
    import qa_common as qa
    import qa_io


METADATA = ("sample_id", "event_id", "qa_id", "type", "setting", "side", "lang")


def single_name(value):
    if not value.strip() or value in (".", "..") or PureWindowsPath(value).name != value or ":" in value:
        raise argparse.ArgumentTypeError("Expected a single name without directories")
    return value


def load_mapping(name):
    """Read a language map or merge one or more language maps from JSONL."""
    path = qa_io.HERE / name
    if path.suffix == ".jsonl" and not path.exists():
        path = path.with_suffix(".json")
    mapping = {}
    with path.open(encoding="utf-8-sig") as stream:
        records = (line for line in stream if line.strip()) if path.suffix == ".jsonl" else [stream.read()]
        for record in records:
            values = qa.strict_loads(record)
            if not isinstance(values, dict) or not all(qa.nonblank(v) for v in values.values()):
                raise ValueError(f"{path.name} must map language codes to nonempty strings")
            if mapping.keys() & values.keys():
                raise ValueError(f"Duplicate language code in {path.name}")
            mapping.update(values)
    if not mapping:
        raise ValueError(f"Empty language mapping in {path.name}")
    return mapping


def load_template(name, kind, localize):
    path = qa_io.HERE / name if Path(name).name == name else qa_io.project_path(name)
    template = path.read_text(encoding="utf-8-sig").rstrip("\n")
    # Support the existing Q1 template as well as explicit {background} placeholders.
    if localize:
        for label in ("Context", "background"):
            template = template.replace(f"<{label}>", "<{background}>").replace(
                f"</{label}>", "</{background}>")
    fields = set()
    for _, field, spec, conversion in Formatter().parse(template):
        if field is None:
            continue
        if field not in {"tag", "article1", "article2", "background", "context", "question"} or spec or conversion:
            raise ValueError(f"Unsupported template placeholder: {field}")
        fields.add(field)
    if not {"article1", "article2", "question"} <= fields:
        raise ValueError("Template must include {article1}, {article2} and {question}")
    if "background" in fields and "context" not in fields:
        raise ValueError("{background} requires {context}")
    if kind == "Q1" and "context" not in fields:
        raise ValueError("Q1 template must include {context}")
    if kind == "Q2" and "context" in fields:
        raise ValueError("Q2 template must omit {context}")
    return template


def alpaca_record(row, template, instructions, tags, backgrounds):
    kind, lang = row["type"], row["lang"]
    first, second = row["shared_context"]["articles"]
    if (first["source_side"], second["source_side"]) != qa.SIDES:
        raise ValueError("Expected articles in x, y order")
    if row["side"] not in qa.SIDES or lang != {"x": first, "y": second}[row["side"]]["lang"]:
        raise ValueError("Invalid side or target language")
    values = {"tag": tags[lang], "article1": first["article"], "article2": second["article"],
              "question": row["question"]}
    if kind == "Q1":
        values["context"] = row["context"]
        values["background"] = backgrounds[lang] if backgrounds is not None else "Background"
    if not all(qa.nonblank(v) for v in values.values()):
        raise ValueError("Empty question or template value")
    return {
        "instruction": instructions[lang],
        "input": template.format(**values),
        "output": "",
        **qa.pick(row, METADATA),
        "ID_news1": first["news_id"],
        "ID_news2": second["news_id"],
        "answer": row["answer"],
        "evidence": row["evidence"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_folder", type=single_name, default="GlobeSumm")
    parser.add_argument("--input", type=single_name, required=True)
    parser.add_argument("--output", type=single_name, required=True)
    parser.add_argument("--type", required=True, choices=("Q1", "Q2"), help="Question type to export")
    parser.add_argument("--instruction", type=single_name, required=True,
                        help="Local language map (.jsonl falls back to .json if missing)")
    parser.add_argument("--news_tag", type=single_name, required=True)
    parser.add_argument("--backgrounds_tag", type=single_name)
    parser.add_argument("--input_template", required=True,
                        help="Project-relative template or local filename. Include {context} for Q1, omit for Q2.")
    args = parser.parse_args()
    folder = qa_io.project_path(f"data/processed/{args.data_folder}/qa")
    source, target = folder / args.input, folder / args.output
    if source.resolve() == target.resolve() or (target.exists() and source.samefile(target)):
        parser.error("Input and output must be different files")
    instructions = load_mapping(args.instruction)
    tags = load_mapping(args.news_tag)
    backgrounds = load_mapping(args.backgrounds_tag) if args.backgrounds_tag else None
    kind = args.type
    template = load_template(args.input_template, kind, backgrounds is not None)
    seen = set()
    with qa_io.atomic_text(target) as out:
        for line, row, error in qa_io.rows(source):
            try:
                if error or not isinstance(row, dict):
                    raise ValueError(error or "Expected a JSON object")
                if row["setting"] != qa.SETTINGS[row["type"]]:
                    raise ValueError("Inconsistent type and setting")
                if row["type"] != kind:
                    continue
                key = row["qa_id"], row["side"]
                if key in seen:
                    raise ValueError(f"Duplicate instance {key}")
                seen.add(key)
                qa_io.write_row(out, alpaca_record(row, template, instructions, tags, backgrounds))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{source.name} line {line}: {exc}") from exc
        if not seen:
            raise ValueError(f"No {kind} instances found")
    print(f"Wrote {len(seen)} {kind} Alpaca records to {target}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Error: {exc}") from None
