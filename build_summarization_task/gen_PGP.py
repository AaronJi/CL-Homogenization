"""Generate PGP findings, conflict strategies, and an English summary per report pair."""

import argparse
import json
from pathlib import Path

import yaml

if __package__:
    from . import gen_CLP, gen_KIS
else:
    import gen_CLP
    import gen_KIS


PGP_FIELD = "PGP_generated"
PROTOCOL_PATH = Path(__file__).resolve().with_name("pgp_protocol.jsonl")
WHERE_KINDS = {"redundancy", "omission", "conflict"}
CONFLICT_TYPES = {
    "conflict-time_update",
    "conflict-perspectives",
    "conflict-cultural_discrepanices",
    "conflict-inhere_error",
    "conflict-other",
}
ERROR_TYPES = {"redundancy", "omission"} | CONFLICT_TYPES


def load_protocol():
    with PROTOCOL_PATH.open(encoding="utf-8-sig") as stream:
        entries = [json.loads(line) for line in stream if line.strip()]
    types = [entry["error_type"] for entry in entries]
    if len(types) != len(ERROR_TYPES) or set(types) != ERROR_TYPES:
        raise ValueError("pgp_protocol.jsonl must contain each of the seven error types exactly once")
    for entry in entries:
        for field in ("name", "definition", "strategy"):
            nonblank(entry.get(field), f"Protocol {entry['error_type']} {field}")
        if "example" not in entry:
            raise ValueError(f"Protocol {entry['error_type']} needs an example field")
    return entries


def request_entries(client, model, prompt, stage, pair_id):
    text = gen_KIS.chat_completion_text(client, model, prompt, stage=stage, report_id=pair_id).strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.partition("\n")[2][:-3].strip()
    try:
        entries = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"{stage} must return a JSON array: {error.msg}") from error
    if not isinstance(entries, list) or not all(isinstance(item, dict) for item in entries):
        raise ValueError(f"{stage} must return a JSON array of objects")
    return entries


def nonblank(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be non-empty text")
    return value.strip()


def validate_refs(refs, count, field):
    if (not isinstance(refs, list)
            or any(type(index) is not int or not 1 <= index <= count for index in refs)
            or len(refs) != len(set(refs))):
        raise ValueError(f"{field} must contain unique integers from 1 to {count}")
    return refs


def validate_findings(entries, news1_count, news2_count):
    findings = []
    for where_id, entry in enumerate(entries, 1):
        kind = entry.get("kind")
        if not isinstance(kind, str) or kind not in WHERE_KINDS:
            raise ValueError(f"Invalid where kind in item {where_id}")
        news1_refs = validate_refs(entry.get("news1_refs"), news1_count, "news1_refs")
        news2_refs = validate_refs(entry.get("news2_refs"), news2_count, "news2_refs")
        cited_reports = bool(news1_refs) + bool(news2_refs)
        expected_reports = 1 if kind == "omission" else 2
        if cited_reports != expected_reports:
            raise ValueError(f"Where item {where_id} ({kind}) must cite {expected_reports} report(s)")
        findings.append({
            "where_id": where_id, "kind": kind,
            "news1_refs": news1_refs, "news2_refs": news2_refs,
            "detail": nonblank(entry.get("detail"), "where detail"),
        })
    return findings


def validate_strategies(entries, conflict_ids):
    strategies = {}
    for entry in entries:
        where_id = entry.get("where_id")
        error_type = entry.get("error_type")
        if type(where_id) is not int or where_id not in conflict_ids or where_id in strategies:
            raise ValueError(f"Unexpected or repeated strategy where_id {where_id!r}")
        if not isinstance(error_type, str) or error_type not in CONFLICT_TYPES:
            raise ValueError(f"Invalid conflict error_type for where item {where_id}")
        strategies[where_id] = {
            "where_id": where_id, "error_type": error_type,
            "resolution": nonblank(entry.get("resolution"), "strategy resolution"),
        }
    if strategies.keys() != conflict_ids:
        raise ValueError(f"Missing strategy for where IDs {sorted(conflict_ids - strategies.keys())}")
    return strategies


def generate_pgp(client, model, templates, protocol, reports):
    news1, news2 = (
        gen_KIS.numbered_kis(nonblank(report.get(gen_CLP.CLP_FIELD), gen_CLP.CLP_FIELD))
        for report in reports
    )
    pair_id = " / ".join(report["id"] for report in reports)
    news = {"news1": news1, "news2": news2}
    where_prompt = templates["where"].format(**news)
    entries = request_entries(client, model, where_prompt, "PGP where", pair_id)
    findings = validate_findings(entries, len(news1.splitlines()), len(news2.splitlines()))

    conflict_ids = {item["where_id"] for item in findings if item["kind"] == "conflict"}
    strategies = {}
    if conflict_ids:
        strategy_prompt = templates["strategy"].format(
            **news, where=json.dumps(findings, ensure_ascii=False),
            protocol=json.dumps(protocol, ensure_ascii=False),
        )
        entries = request_entries(client, model, strategy_prompt, "PGP strategy", pair_id)
        strategies = validate_strategies(entries, conflict_ids)

    for item in findings:
        if item["kind"] == "conflict":
            item["error_type"] = strategies[item["where_id"]]["error_type"]
        else:
            item["error_type"] = item["kind"]
    ordered_strategies = [strategies[where_id] for where_id in sorted(strategies)]
    rules = [{"error_type": entry["error_type"], "strategy": entry["strategy"]} for entry in protocol]
    summary_prompt = templates["summary"].format(
        **news, where=json.dumps(findings, ensure_ascii=False),
        strategy=json.dumps(ordered_strategies, ensure_ascii=False),
        rules=json.dumps(rules, ensure_ascii=False),
    )
    text = gen_KIS.chat_completion_text(client, model, summary_prompt, stage="PGP summary", report_id=pair_id)
    return {"where": findings, "strategy": ordered_strategies, "summary": nonblank(text, "summary")}


def annotated_records(stream, client, model, templates, protocol):
    for line_number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            sample = json.loads(line)
            reports = sample.get("news") if isinstance(sample, dict) else None
            if not isinstance(reports, list) or len(reports) != 2 or not all(isinstance(r, dict) for r in reports):
                raise ValueError("Input must contain exactly two report objects in 'news'")
            if PGP_FIELD in sample:
                raise ValueError(f"Input already has a {PGP_FIELD} field")
            result = generate_pgp(client, model, templates, protocol, reports)
        except (KeyError, RuntimeError, ValueError) as error:
            raise ValueError(f"Input line {line_number}: {error}") from error
        yield {**sample, PGP_FIELD: result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    gen_KIS.add_dataset_arguments(parser)
    input_path, output_path = gen_KIS.dataset_paths(parser.parse_args())
    templates = gen_KIS.load_prompt("pgp")
    protocol = load_protocol()
    with input_path.open(encoding="utf-8-sig") as stream:
        client, model = gen_KIS.configured_client()
        with client:
            count = gen_KIS.write_jsonl(output_path, annotated_records(stream, client, model, templates, protocol))
    print(f"Wrote {count} PGP report pairs to {output_path.relative_to(gen_KIS.PROJECT_DIR)}")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, OSError, RuntimeError, ValueError, yaml.YAMLError) as error:
        raise SystemExit(f"Error: {error}") from None
