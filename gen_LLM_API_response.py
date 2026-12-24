"""Fill Alpaca JSONL output fields using OpenAI-compatible Chat Completions."""

import argparse
import json
import os
from pathlib import Path
import re

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError
import yaml

from build_summarization_task import gen_KIS


PROJECT_DIR = Path(__file__).resolve().parent
TASK_SUBDIRS = {"summarization": "", "QA": "qa"}


def configured_client(settings_path):
    with settings_path.open(encoding="utf-8-sig") as stream:
        settings = yaml.safe_load(stream)
    llm = settings["llm"]
    options = {key: value for key, value in settings["generation"].items() if value is not None}
    if options.get("n", 1) != 1 or options.get("stream", False):
        raise ValueError("Alpaca output requires n=1 and stream=false")
    if {"messages", "model"} & options.keys():
        raise ValueError("Do not override messages or model in generation settings")
    for key in ("base_url", "model"):
        if not isinstance(llm.get(key), str) or not llm[key].strip():
            raise ValueError(f"Set llm.{key} in {settings_path}")
    load_dotenv(PROJECT_DIR / ".env", override=False)
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        raise ValueError("Set LLM_API_KEY in .env")
    client = OpenAI(api_key=api_key, base_url=llm["base_url"].strip(), **settings["client"])
    return client, llm["model"].strip(), options


def final_text(response):
    if not response.choices or response.choices[0].finish_reason != "stop":
        raise ValueError("Missing or incomplete model response")
    # Some compatible providers embed reasoning in content instead of a separate field.
    content = response.choices[0].message.content or ""
    content = re.sub(r"<(think|thinking|reasoning)>.*?</\1>", "", content, flags=re.I | re.S).strip()
    if not content or re.search(r"</?(?:think|thinking|reasoning)\b", content, re.I):
        raise ValueError("Empty answer or unmatched reasoning tags")
    return content


def generated_records(path, client, model, options):
    # Close the input before write_jsonl atomically replaces a same-name target.
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not all(
                    isinstance(row.get(key), str) for key in ("instruction", "input")
                ):
                    raise ValueError("Expected text instruction and input fields")
                prompt = row["instruction"] + "\n\n" + row["input"]
                response = client.chat.completions.create(
                    model=model, messages=[{"role": "user", "content": prompt}], **options
                )
                row["output"] = final_text(response)
            except OpenAIError as error:
                raise RuntimeError(f"Input line {number}: API request failed ({type(error).__name__})") from None
            except ValueError as error:
                raise ValueError(f"Input line {number}: {error}") from error
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_folder", type=gen_KIS.single_name, default="GlobeSumm")
    parser.add_argument("--data", type=gen_KIS.single_name, required=True,
                        help="Alpaca JSONL file whose output fields will be overwritten")
    parser.add_argument("--task", choices=TASK_SUBDIRS, required=True,
                        help="Use the dataset directory for summarization or its qa subdirectory for QA")
    parser.add_argument("--format", choices=["alpaca"], required=True)
    parser.add_argument("--settings", type=gen_KIS.single_name, default="settings_gen.yaml")
    args = parser.parse_args()
    folder = PROJECT_DIR / "data/processed" / args.data_folder / TASK_SUBDIRS[args.task]
    data_path = folder / args.data
    if not data_path.is_file():
        parser.error(f"Data file not found for {args.task}: {data_path}")
    client, model, options = configured_client(PROJECT_DIR / args.settings)
    with client:
        count = gen_KIS.write_jsonl(data_path, generated_records(data_path, client, model, options))
    print(f"Wrote {count} responses to {data_path}")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, RuntimeError, ValueError, yaml.YAMLError) as error:
        raise SystemExit(f"Error: {error}") from None
