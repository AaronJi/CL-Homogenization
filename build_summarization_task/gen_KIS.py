"""Generate source-language KIS for every within-event GlobeSumm Test pair."""

import argparse
import json
import os
from itertools import combinations
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
import yaml


PROJECT_DIR = Path(__file__).resolve().parents[1]
KIS_FIELD = "KIS_generated"
NUMBERED_SENTENCE = re.compile(r"(\d+)[.、)]\s*(\S.*)")


def single_name(value):
    if value in ("", ".", "..") or any(separator in value for separator in ("/", "\\", ":")):
        raise argparse.ArgumentTypeError("pass a name without directories")
    return value


def add_dataset_arguments(parser):
    parser.add_argument("--data_folder", type=single_name, default="GlobeSumm",
                        help="dataset folder under data/processed (default: GlobeSumm)")
    parser.add_argument("--input", type=single_name, required=True, help="input filename")
    parser.add_argument("--output", type=single_name, required=True, help="output filename")


def dataset_paths(args, *, output_dir=None):
    data_dir = PROJECT_DIR / "data/processed" / args.data_folder
    input_path = data_dir / args.input
    output_path = (data_dir if output_dir is None else output_dir) / args.output
    if input_path.resolve() == output_path.resolve():
        raise ValueError("input and output must be different files")
    return input_path, output_path


def load_prompt(name):
    prompt_file = Path(__file__).resolve().with_name("prompts.yaml")
    with prompt_file.open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)[name]


def load_kis_prompt():
    return load_prompt("kis")


def numbered_kis(text):
    sentences = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        match = NUMBERED_SENTENCE.fullmatch(line)
        if match is None or int(match[1]) != len(sentences) + 1:
            raise ValueError("KIS must contain consecutively numbered sentences")
        sentences.append(f"{len(sentences) + 1}. {match[2]}")
    if not sentences:
        raise ValueError("KIS is empty")
    return "\n".join(sentences)


def chat_completion_text(client, model, prompt, *, stage, report_id):
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
        )
    except OpenAIError as error:
        raise RuntimeError(f"{stage} request for {report_id} failed ({type(error).__name__})") from None

    if not response.choices:
        raise ValueError(f"{stage} response for {report_id} contains no completion")
    choice = response.choices[0]
    if choice.finish_reason != "stop" or not choice.message.content:
        raise ValueError(f"{stage} response for {report_id} did not finish with text")
    return choice.message.content


def generate_kis(client, model, template, report):
    prompt = template.format(source_language=report["lang_full"], article=report["article"])
    text = chat_completion_text(client, model, prompt, stage="KIS", report_id=report["id"])
    try:
        return numbered_kis(text)
    except ValueError as error:
        raise ValueError(f"KIS response for {report['id']}: {error}") from error


def paired_records(events, client, model, template):
    cache = {}
    for event in events:
        reports = event["news"]
        if len(reports) < 2:
            continue

        annotated = []
        for report in reports:
            if KIS_FIELD in report:
                raise ValueError(f"Report {report['id']} already has a {KIS_FIELD} field")
            # Reuse only when the report ID and both prompt inputs agree.
            key = (report["id"], report["lang_full"], report["article"])
            if key not in cache:
                cache[key] = generate_kis(client, model, template, report)
            annotated.append({**report, KIS_FIELD: cache[key]})

        for first, second in combinations(annotated, 2):
            yield {**event, "news": [first, second]}


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False,
    )
    temp_path = Path(stream.name)
    count = 0
    try:
        with stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                count += 1
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)
    return count


def configured_client():
    with (PROJECT_DIR / "settings.yaml").open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)["llm"]

    model = settings.get("model")
    base_url = settings.get("base_url")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Set llm.model in settings.yaml")
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("Set llm.base_url in settings.yaml")

    load_dotenv(PROJECT_DIR / ".env", override=False)
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Set LLM_API_KEY in .env")
    return OpenAI(base_url=base_url.strip(), api_key=api_key, timeout=120.0), model.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_dataset_arguments(parser)
    input_path, output_path = dataset_paths(parser.parse_args())
    template = load_kis_prompt()
    client, model = configured_client()

    with client:
        with input_path.open(encoding="utf-8-sig") as stream:
            events = [json.loads(line) for line in stream if line.strip()]
        count = write_jsonl(output_path, paired_records(events, client, model, template))
    print(f"Wrote {count} report pairs to {output_path.relative_to(PROJECT_DIR)}")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, RuntimeError, ValueError, yaml.YAMLError) as error:
        raise SystemExit(f"Error: {error}") from None
