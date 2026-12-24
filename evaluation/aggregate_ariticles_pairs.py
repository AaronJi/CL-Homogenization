"""Aggregate GlobeSumm inference rows without changing article order.

Summarization emits one record per event and ordered article pair. Its sides
follow article_pair and lang_pair, with null for a missing language.
QA emits one record per observed side of that pair, x before y. Q1 and Q2
are separate lists of complete input rows, including all question IDs.
"""

import argparse
import json
import sys
from pathlib import Path, PureWindowsPath
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data/processed/GlobeSumm/summarization/GlobeSumm_test_with_ids.json"
QA_SETTINGS = {"Q1": "A", "Q2": "B"}


def project_path(value):
    path = (ROOT / value.replace("\\", "/")).resolve()
    if not value.strip() or PureWindowsPath(value).anchor or not path.is_relative_to(ROOT):
        raise ValueError(f"Expected a project-relative path: {value!r}")
    return path


def output_path(folder, value, source):
    name = value.strip()
    if (not name or name in (".", "..") or "," in name or ":" in name
            or PureWindowsPath(name).name != name):
        raise ValueError("--output_name requires one filename without directories")
    target = folder / name
    if target.resolve() in (source.resolve(), REFERENCE.resolve()):
        raise ValueError("Output must be distinct from the input and the reference")
    return target


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name} line {number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path.name} line {number}: expected a JSON object")
            yield number, row


def load_languages(path):
    """The with_ids file contains one event per line despite its .json suffix."""
    languages = {}
    for number, event in rows(path):
        for news in event["news"]:
            news_id, lang = news["id"], news["lang_abbr"]
            if not news_id or not lang or languages.setdefault(news_id, lang) != lang:
                raise ValueError(f"{path.name} line {number}: missing or conflicting language for {news_id}")
    return languages


def ordered_key(row, task):
    """The two input permutations are distinct experiments in every interface."""
    event = row["event_id" if task == "QA" else "ID_event"]
    a, b = row["ID_news1"], row["ID_news2"]
    if not event or not a or not b or a == b:
        raise ValueError("Expected an event and two distinct article IDs")
    return event, a, b


def language_index(lang, articles, langs):
    if len(langs) != 2 or langs[0] == langs[1]:
        raise ValueError("Expected two articles in different languages")
    if lang not in langs:
        raise ValueError(f"Unexpected language {lang!r} for {articles}, expected one of {langs}")
    return langs.index(lang)


def add_row(groups, row, task, languages):
    is_qa = task == "QA"
    key = ordered_key(row, task)
    event, *articles = key
    langs = [languages[news_id] for news_id in articles]
    lang = row["lang" if is_qa else "instruction_lang_code"]
    index = language_index(lang, articles, langs)
    pair = groups.setdefault(key, {
        "event_id": event,
        "article_pair": articles,
        "lang_pair": langs,
    })
    if is_qa:
        kind, qa_id = row["type"], row["qa_id"]
        if kind not in QA_SETTINGS or row["setting"] != QA_SETTINGS[kind]:
            raise ValueError("Expected Q1/A or Q2/B")
        if not qa_id or not row["sample_id"]:
            raise ValueError("Missing QA identifiers")
        if row["side"] != ("x", "y")[index]:
            raise ValueError(f"QA side {row['side']!r} disagrees with {lang!r} for {articles}")
        if pair.setdefault("sample_id", row["sample_id"]) != row["sample_id"]:
            raise ValueError(f"Inconsistent sample_id for {key}")
        # qa_id links x and y within a type. Q1 and Q2 have independent IDs.
        sides = pair.setdefault(kind, {}).setdefault(qa_id, [None, None])
    else:
        sides = pair.setdefault("sides", [None, None])
    if sides[index] is not None:
        raise ValueError(f"Duplicate {lang!r} row for {row.get('qa_id', key)}")
    sides[index] = row


def qa_records(pair):
    """Keep all questions in first-seen order within each type and language."""
    for index, side in enumerate(("x", "y")):
        questions = {
            kind: [slots[index] for slots in pair.get(kind, {}).values() if slots[index] is not None]
            for kind in QA_SETTINGS
        }
        if any(questions.values()):
            yield {
                "event_id": pair["event_id"],
                "sample_id": pair["sample_id"],
                "article_pair": pair["article_pair"],
                "lang_pair": pair["lang_pair"],
                "side": side,
                "lang": pair["lang_pair"][index],
                **questions,
            }


def aggregate(source, task, languages):
    groups = {}
    for number, row in rows(source):
        try:
            add_row(groups, row, task, languages)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{source.name} line {number}: {exc}") from exc
    if not groups:
        raise ValueError(f"No input rows in {source}")
    if task == "QA":
        return [record for pair in groups.values() for record in qa_records(pair)]
    return list(groups.values())


def write_records(target, records):
    target.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=target.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "For evaluation, also provide --reference_data, --input_mode, --instruction_mode and --model_name."))
    parser.add_argument("--input", required=True, help="Project-relative inference JSONL file")
    parser.add_argument("--task", required=True, choices=("summarization", "QA"))
    parser.add_argument("--output_folder", required=True, help="Project-relative output folder")
    parser.add_argument("--output_name", required=True, help="Single output JSONL filename")
    args = parser.parse_args()
    source = project_path(args.input)
    target = output_path(project_path(args.output_folder), args.output_name, source)
    records = aggregate(source, args.task, load_languages(REFERENCE))
    write_records(target, records)
    if args.task == "QA":
        counts = ", ".join(f"{kind}: {sum(len(r[kind]) for r in records)}" for kind in QA_SETTINGS)
        print(f"QA: wrote {len(records)} language records ({counts}) to {target}")
    else:
        incomplete = sum(None in r["sides"] for r in records)
        print(f"summarization: wrote {len(records)} pairs ({incomplete} incomplete) to {target}")


if __name__ == "__main__":
    # The original four arguments still select standalone aggregation.
    evaluation_args = {"--reference_data", "--input_mode", "--instruction_mode", "--model_name"}
    if any(arg.split("=", 1)[0] in evaluation_args for arg in sys.argv[1:]):
        from stage_runner import stage_main

        stage_main(1)
        raise SystemExit(0)
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from None
