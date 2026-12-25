"""Filter whole JSONL samples by their PGP error types."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


SCRIPT_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = SCRIPT_DIR.parent / "data" / "processed"


def single_name(value):
    if value in ("", ".", "..") or any(char in value for char in ("/", "\\", ":")):
        raise argparse.ArgumentTypeError("pass a name without directories")
    return value


def parse_error_types(value):
    requested = {item.strip() for item in value.split(",")}
    if "" in requested:
        raise argparse.ArgumentTypeError("error types must be non-empty comma-separated names")
    with (SCRIPT_DIR / "pgp_protocol.jsonl").open(encoding="utf-8-sig") as stream:
        allowed = {json.loads(line)["error_type"] for line in stream if line.strip()}
    unknown = requested - allowed
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown error types: {', '.join(sorted(unknown))}. Allowed: {', '.join(sorted(allowed))}"
        )
    return requested


def matching_lines(stream, requested, criteria="include"):
    requested_other = {label for label in requested if not label.startswith("conflict-")}
    for number, line in enumerate(stream, 1):
        if not line.strip():
            continue
        try:
            findings = json.loads(line)["PGP_generated"]["where"]
            if not isinstance(findings, list):
                raise ValueError("PGP_generated.where must be an array")
            labels = {item["error_type"] for item in findings}
            if criteria == "match_conflict":
                conflicts = {label for label in labels if label.startswith("conflict-")}
                matches = (
                    bool(conflicts) and conflicts <= requested
                    and (not requested_other or bool(labels & requested_other))
                )
            elif criteria == "match":
                matches = bool(labels) and labels <= requested
            elif criteria == "include":
                matches = bool(labels & requested)
            else:
                raise ValueError(f"Unknown criterion: {criteria}")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Input line {number}: {error}") from error
        if matches:
            yield line


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_folder", type=single_name, default="GlobeSumm")
    parser.add_argument("--input", type=single_name, required=True)
    parser.add_argument("--output", type=single_name, required=True)
    parser.add_argument("--extract_error_types", type=parse_error_types, required=True,
                        help="Comma-separated list of allowed error types.")
    parser.add_argument("--extract_criteria", choices=("match", "include", "match_conflict"),
                        default="include", help="Match all observed types (match) or any (include, default). "
                        "match_conflict requires at least one conflict, allows only listed conflicts, "
                        "and requires any listed non-conflict type if specified.")
    args = parser.parse_args()
    if args.extract_criteria == "match_conflict" and not any(
        label.startswith("conflict-") for label in args.extract_error_types
    ):
        parser.error("match_conflict requires at least one conflict type in --extract_error_types")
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
                for line in matching_lines(stream, args.extract_error_types, args.extract_criteria):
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
        raise SystemExit(str(error)) from None
