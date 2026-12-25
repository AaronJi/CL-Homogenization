"""Align each report's generated KIS to English in an existing pair JSONL."""

import argparse
import json

import yaml

if __package__:
    from . import gen_KIS
else:
    import gen_KIS


SOURCE_FIELD = "KIS_generated"
CLP_FIELD = "CLP_generated"
TARGET_LANGUAGE = "English"


def generate_clp(client, model, template, report):
    report_id = report["id"]
    try:
        source = gen_KIS.numbered_kis(report[SOURCE_FIELD])
    except ValueError as error:
        raise ValueError(f"{SOURCE_FIELD} for {report_id}: {error}") from error

    prompt = template.format(
        source_language=report["lang_full"], target_language=TARGET_LANGUAGE, kis=source,
    )
    text = gen_KIS.chat_completion_text(client, model, prompt, stage="CLP", report_id=report_id)
    try:
        aligned = gen_KIS.numbered_kis(text)
    except ValueError as error:
        raise ValueError(f"CLP response for {report_id}: {error}") from error

    source_count = len(source.splitlines())
    aligned_count = len(aligned.splitlines())
    if aligned_count != source_count:
        raise ValueError(f"CLP response for {report_id} has {aligned_count} items, expected {source_count}")
    return aligned


def aligned_records(stream, client, model, template):
    cache = {}
    for line_number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            sample = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON on input line {line_number}: {error.msg}") from error
        reports = sample.get("news") if isinstance(sample, dict) else None
        if not isinstance(reports, list) or len(reports) != 2:
            raise ValueError(f"Input line {line_number} must contain exactly two reports in 'news'")

        annotated = []
        for report in reports:
            if not isinstance(report, dict) or not isinstance(report.get(SOURCE_FIELD), str):
                raise ValueError(f"Each report on input line {line_number} needs a text {SOURCE_FIELD}")
            report_id = report["id"]
            if CLP_FIELD in report:
                raise ValueError(f"Report {report_id} already has a {CLP_FIELD} field")
            key = (report_id, report["lang_full"], report[SOURCE_FIELD])
            if key not in cache:
                cache[key] = generate_clp(client, model, template, report)
            annotated.append({**report, CLP_FIELD: cache[key]})
        yield {**sample, "news": annotated}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    gen_KIS.add_dataset_arguments(parser)
    input_path, output_path = gen_KIS.dataset_paths(parser.parse_args())
    template = gen_KIS.load_prompt("clp")
    with input_path.open(encoding="utf-8-sig") as stream:
        client, model = gen_KIS.configured_client()
        with client:
            count = gen_KIS.write_jsonl(output_path, aligned_records(stream, client, model, template))
    print(f"Wrote {count} aligned report pairs to {output_path.relative_to(gen_KIS.PROJECT_DIR)}")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, RuntimeError, ValueError, yaml.YAMLError) as error:
        raise SystemExit(f"Error: {error}") from None
