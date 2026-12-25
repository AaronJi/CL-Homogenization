"""Classify unique reports by source and format, then join the labels to news pairs."""

import argparse
import json

import yaml

if __package__:
    from . import gen_KIS
else:
    import gen_KIS


SOURCE_TYPES = ("original", "republish", "unsure")
FORMAT_TYPES = ("brief", "standard", "long", "live_update")
LABEL_FIELDS = {"source", "format", "republish_source"}
REPORT_FIELDS = ("id", "lang_abbr", "lang_full", "date", "title", "url", "URL", "article")


def read_pairs(path):
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                sample = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on input line {number}: {error.msg}") from error
            news = sample.get("news") if isinstance(sample, dict) else None
            if not isinstance(news, list) or len(news) != 2:
                raise ValueError(f"Input line {number} must contain exactly two reports in 'news'")
            for report in news:
                if not isinstance(report, dict) or not all(
                    isinstance(report.get(key), str) and report[key].strip() for key in ("id", "article")
                ):
                    raise ValueError(f"Input line {number} needs a text id and article for each report")
                if LABEL_FIELDS.intersection(report):
                    raise ValueError(f"Report {report['id']} already has source or format annotations")
            yield sample


def unique_reports(path):
    reports = {}
    for sample in read_pairs(path):
        for news in sample["news"]:
            # Event-specific summaries can differ for the same original report.
            report = {key: news[key] for key in REPORT_FIELDS if key in news}
            if reports.setdefault(news["id"], report) != report:
                raise ValueError(f"Conflicting report content for ID {news['id']}")
    return reports


def parse_labels(text):
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.partition("\n")[2][:-3].strip()
    labels = json.loads(text)
    if not isinstance(labels, dict) or labels.get("source") not in SOURCE_TYPES:
        raise ValueError(f"Expected one source from {SOURCE_TYPES}")
    if labels.get("format") not in FORMAT_TYPES:
        raise ValueError(f"Expected one format from {FORMAT_TYPES}")
    if labels.keys() - LABEL_FIELDS:
        raise ValueError("Unexpected fields in source/format response")
    if labels["source"] == "republish":
        origin = labels.get("republish_source")
        if origin is not None and not isinstance(origin, str):
            raise ValueError("republish_source must be text")
        labels["republish_source"] = (origin or "").strip() or "unsure"
    else:
        labels.pop("republish_source", None)
    return labels


def generate_labels(client, model, template, report):
    prompt = template.format(
        source_types=json.dumps(SOURCE_TYPES),
        format_types=json.dumps(FORMAT_TYPES),
        report=json.dumps(report, ensure_ascii=False),
    )
    for attempt in range(2):
        text = gen_KIS.chat_completion_text(
            client, model, prompt, stage="source/format", report_id=report["id"],
        )
        try:
            return parse_labels(text)
        except ValueError as error:
            if attempt:
                raise ValueError(f"Invalid source/format response for {report['id']}: {error}") from error
            prompt += "\nYour previous response failed validation. Return only the specified JSON object."


def joined_pairs(path, labels_by_id):
    for sample in read_pairs(path):
        news = [{**report, **labels_by_id[report["id"]]} for report in sample["news"]]
        yield {**sample, "news": news}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    gen_KIS.add_dataset_arguments(parser)
    parser.add_argument("--immediate", type=gen_KIS.single_name, required=True,
                        help="JSONL filename for one labeled record per unique news ID")
    args = parser.parse_args()
    input_path, output_path = gen_KIS.dataset_paths(args)
    immediate_path = input_path.with_name(args.immediate)
    if immediate_path.resolve() in (input_path.resolve(), output_path.resolve()):
        parser.error("--immediate must differ from --input and --output")

    reports = unique_reports(input_path)
    template = gen_KIS.load_prompt("source_format")
    client, model = gen_KIS.configured_client()
    with client:
        labels_by_id = {
            report_id: generate_labels(client, model, template, report)
            for report_id, report in reports.items()
        }
    labeled_reports = ({**report, **labels_by_id[key]} for key, report in reports.items())
    report_count = gen_KIS.write_jsonl(immediate_path, labeled_reports)
    pair_count = gen_KIS.write_jsonl(output_path, joined_pairs(input_path, labels_by_id))
    print(f"Wrote {report_count} unique reports to {immediate_path.relative_to(gen_KIS.PROJECT_DIR)}")
    print(f"Wrote {pair_count} report pairs to {output_path.relative_to(gen_KIS.PROJECT_DIR)}")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, RuntimeError, ValueError, yaml.YAMLError) as error:
        raise SystemExit(f"Error: {error}") from None
