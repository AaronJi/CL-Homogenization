"""Shared configuration, stable artifact identities and JSON I/O for evaluation."""
import argparse
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path, PureWindowsPath
import re
import shlex
import sys
from tempfile import NamedTemporaryFile

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REQUIRED_FIELDS = {
    "data_format", "sample_format", "data_folder", "data_files", "exp_configs",
    "eval_result_format", "eval_result_folder", "reference_data",
}
OPTIONAL_FIELDS = {"instruction_files", "input_template", "news_tag", "article_data",
                   "review_data", "replicate_id"}
QA_OPTIONAL_FIELDS = {"instruction_files", "news_tag", "backgrounds_tag", "qa_instances",
                      "review_data", "replicate_id"}
SCHEMA = "globesumm-summary-v2.1"
QA_SCHEMA = "globesumm-qa-v2.1"
SCRIPTS = {
    1: "aggregate_ariticles_pairs.py",
    2: "validate_shared_references.py",
    3: "summarization_atomic_efficient.py",
    4: "summarization_side.py",
    5: "summarization_sample.py",
    6: "summarization_export.py",
    7: "summarization_global.py",
}
QA_SCRIPTS = {1: SCRIPTS[1], 2: SCRIPTS[2], 3: "qa_atomic.py", 4: "qa_side.py",
              5: "qa_sample.py", 6: "qa_export.py", 7: "qa_global.py"}
EXPERIMENT_FIELDS = ("input_mode", "instruction_mode", "model_id")
PAIR_OPTIONS = ("input_template", "news_tag", "article_data", "qa_instances", "backgrounds_tag", "replicate_id")


class ConfigLoader(yaml.SafeLoader):
    """Reject duplicate keys before PyYAML silently overwrites a value."""

    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            line = key_node.start_mark.line + 1
            if not isinstance(key, str) or not key.strip():
                raise ValueError(f"Invalid YAML key on line {line}")
            if key in result:
                raise ValueError(f"Duplicate YAML key {key!r} on line {line}")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def config_path(value, field):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{field} must be a nonempty path without surrounding whitespace")
    return resolve(value)


def task_section(config, task):
    cfg = yaml.load(config.read_text(encoding="utf-8-sig"), Loader=ConfigLoader)
    if not isinstance(cfg, dict) or not isinstance(cfg.get(task), dict):
        raise ValueError(f"{config}: expected a YAML mapping for {task}")
    section = cfg[task]
    missing = REQUIRED_FIELDS - section.keys()
    optional = QA_OPTIONAL_FIELDS if task == "QA" else OPTIONAL_FIELDS
    unknown = section.keys() - REQUIRED_FIELDS - optional
    if missing or unknown:
        errors = []
        if missing:
            errors.append(f"missing fields {sorted(missing)}")
        if unknown:
            errors.append(f"unknown fields {sorted(unknown)}")
        raise ValueError(f"{task}: " + ", ".join(errors))
    for name, required in (("data_format", "jsonl"), ("sample_format", "alpaca"),
                           ("eval_result_format", "jsonl")):
        if section[name] != required:
            raise ValueError(f"{task}.{name} must be {required}")
    for name in ("article_data", "input_template", "news_tag", "review_data", "qa_instances", "backgrounds_tag"):
        if name in section:
            config_path(section[name], name)
    if "qa_instances" in section and Path(section["qa_instances"]).suffix != ".jsonl":
        raise ValueError("qa_instances must name a .jsonl file")
    if "instruction_files" in section:
        if not isinstance(section["instruction_files"], dict):
            raise ValueError("instruction_files must map modes to paths")
        for mode, value in section["instruction_files"].items():
            config_path(value, f"instruction_files.{mode}")
    if "replicate_id" in section:
        replica = section["replicate_id"]
        if type(replica) not in (str, int) or not str(replica).strip():
            raise ValueError("replicate_id must be a nonempty string or an integer")
    return section


def resolve(name):
    if not isinstance(name, (str, Path)) or not str(name).strip():
        raise ValueError("Expected a non-empty path")
    return (ROOT / str(name).replace("\\", "/")).resolve()


def relative(path):
    return str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return sha256(json_text(value).encode("utf-8")).hexdigest()


def file_hash(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


@contextmanager
def atomic_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=path.parent, delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            yield stream
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, value):
    with atomic_file(path) as stream:
        stream.write(json_text(value) + "\n")


def write_rows(path, records):
    count = 0
    with atomic_file(path) as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            count += 1
    return count


def read_rows(path):
    with path.open(encoding="utf-8-sig") as f:
        for number, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path} line {number}: invalid JSON") from exc


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def parser(description):
    """Only the experiment planner accepts a macro configuration."""
    p = argparse.ArgumentParser(description=description, allow_abbrev=False)
    p.add_argument("--task", required=True, choices=["summarization", "QA"])
    p.add_argument("--config", required=True, help="Path to the evaluation YAML, relative to the project root")
    p.add_argument("--model_name", help="Select a model by its exact name in exp_configs")
    p.add_argument("--settings", default="settings_eval.yaml", help="Judge settings for stages 2 and 3")
    p.add_argument("--limit", type=positive, help="Use a separate file for the first N ordered pairs")
    p.add_argument("--resume", action="store_true", help="Reuse matching, complete stage outputs")
    p.add_argument("--stage-7-only", action="store_true",
                   help="Recompute global metrics and comparisons from completed Stage 6 exports")
    p.add_argument("--dry-run", action="store_true", help="Check inputs and show the plan without API calls")
    p.add_argument("--write-detailed", action="store_true", help="Regenerate the full detailed script and exit")
    return p


def experiment_fields(input_mode, instruction_mode, model_name):
    fields = (input_mode, instruction_mode, model_name)
    if any(not isinstance(v, str) or not v.strip() or v != v.strip() for v in fields):
        raise ValueError("Expected nonempty input_mode, instruction_mode and model_name")
    if input_mode != "joint_input":
        raise ValueError("Only joint_input is supported")
    if model_name.lower().endswith((".json", ".jsonl")):
        raise ValueError("model_name includes a file extension")
    return dict(zip(EXPERIMENT_FIELDS, fields))


def display(path):
    return relative(path).replace("\\", "/")


def check_file(path):
    if not path.is_file():
        raise ValueError(f"File not found: {path}")
    if not any(entry.name == path.name for entry in path.parent.iterdir()):
        raise ValueError(f"Filename case does not match: {path}")


def manifest_path(artifact):
    return artifact.with_suffix(".manifest.json")


@dataclass
class Experiment:
    task: str
    source: Path
    reference: Path
    result_folder: Path
    experiment: dict
    settings: Path
    options: dict
    limit: int | None

    @property
    def scripts(self):
        return QA_SCRIPTS if self.task == "qa" else SCRIPTS

    @property
    def schema(self):
        return QA_SCHEMA if self.task == "qa" else SCHEMA

    @property
    def stem(self):
        parts = [self.experiment[name] for name in EXPERIMENT_FIELDS]
        if "replicate_id" in self.options:
            parts.append(f"replicate-{self.options['replicate_id']}")
        if self.limit:
            parts.append(f"limit-{self.limit}")
        return "__".join(re.sub(r"[^\w.-]+", "_", part) for part in parts)

    def artifact(self, stage):
        return self.result_folder / f"stage-{stage}" / f"{self.stem}.jsonl"

    def manifest(self, stage):
        return manifest_path(self.artifact(stage))

    def check(self):
        for path in (self.source, self.reference, self.settings):
            check_file(path)
        for key in ("article_data", "review_data", "qa_instances"):
            if key in self.options:
                check_file(ROOT / self.options[key].replace("\\", "/"))
        if self.result_folder.exists() and not self.result_folder.is_dir():
            raise ValueError(f"eval_result_folder is not a directory: {self.result_folder}")
        if self.source.resolve() == self.reference.resolve():
            raise ValueError("reference_data must not be an inference file")


def jobs(args):
    section = task_section(resolve(args.config), args.task)
    files, experiments = section["data_files"], section["exp_configs"]
    if not isinstance(files, list) or not files or not isinstance(experiments, list) or len(files) != len(experiments):
        raise ValueError("data_files and exp_configs must be nonempty lists of equal length")
    base = config_path(section["data_folder"], "data_folder")
    # Retain the spelling in YAML even on case-insensitive filesystems.
    for field in ("reference_data", "eval_result_folder"):
        config_path(section[field], field)
    ref = ROOT / section["reference_data"].replace("\\", "/")
    dest = ROOT / section["eval_result_folder"].replace("\\", "/")
    if ref.suffix != ".jsonl":
        raise ValueError("reference_data must name a .jsonl file")
    selected = []
    seen = set()
    for i, (filename, raw) in enumerate(zip(files, experiments, strict=True), 1):
        if (not isinstance(filename, str) or filename != filename.strip()
                or PureWindowsPath(filename).name != filename or Path(filename).suffix != ".jsonl"):
            raise ValueError(f"data_files entry {i} must be a .jsonl filename under data_folder")
        fields = [field.strip() for field in raw.split(",")] if isinstance(raw, str) else []
        if len(fields) != 3:
            raise ValueError(f"exp_configs entry {i} requires input_mode,instruction_mode,model_name")
        experiment = experiment_fields(*fields)
        if (args.task.lower() == "qa" and fields[1] != "instruction_standard"
                and fields[1] not in section.get("instruction_files", {})):
            raise ValueError(f"exp_configs entry {i}: unknown QA instruction mode {fields[1]!r}")
        item = Experiment(args.task.lower(), base / filename, ref, dest, experiment,
                          resolve(args.settings), section, args.limit)
        if item.stem.casefold() in seen:
            raise ValueError(f"Experiments would overwrite the same file: {item.stem}.jsonl")
        seen.add(item.stem.casefold())
        if args.model_name is None or args.model_name == fields[2]:
            selected.append(item)
    if not selected:
        raise ValueError(f"No experiment for model_name {args.model_name!r}")
    return selected


def pair_options(item):
    options = item.options
    args = []
    if item.limit:
        args += ["--limit", str(item.limit)]
    mapping = options.get("instruction_files", {})
    mode = item.experiment["instruction_mode"]
    if mode in mapping:
        args += ["--instruction_file", mapping[mode].replace("\\", "/")]
    for key in PAIR_OPTIONS:
        if key in options:
            value = str(options[key])
            args += ["--" + key, value if key == "replicate_id" else value.replace("\\", "/")]
    return args


def stage_command(item, stage):
    """A complete, standalone command, with no dependency on the YAML planner."""
    src = item.source if stage == 1 else item.artifact(stage - 1)
    target = item.artifact(stage)
    exp = item.experiment
    cmd = ["python", "evaluation/" + item.scripts[stage], "--input", display(src),
           "--output_folder", display(target.parent) + "/", "--output_name", target.name]
    if stage in (1, 2):
        cmd += ["--task", "QA" if item.task == "qa" else "summarization",
                "--reference_data", display(item.reference)]
    cmd += ["--input_mode", exp["input_mode"], "--instruction_mode", exp["instruction_mode"],
            "--model_name", exp["model_id"]]
    if stage == 1:
        cmd += pair_options(item)
    if stage in (2, 3):
        cmd += ["--settings", display(item.settings)]
        if "review_data" in item.options:
            cmd += ["--review_data", item.options["review_data"].replace("\\", "/")]
    return cmd


def comparison_commands(experiments):
    """Compare only explicitly selected models with the same task and instruction."""
    groups = {}
    for item in experiments:
        exp = item.experiment
        key = item.task, item.result_folder, exp["input_mode"], exp["instruction_mode"]
        groups.setdefault(key, []).append(item)
    for (task, folder, mode, instruction), items in groups.items():
        if len(items) < 2:
            continue
        parts = [mode, instruction]
        if "replicate_id" in items[0].options:
            parts.append(f"replicate-{items[0].options['replicate_id']}")
        if items[0].limit:
            parts.append(f"limit-{items[0].limit}")
        stem = "__".join(re.sub(r"[^\w.-]+", "_", part) for part in parts)
        target = folder / "stage-7" / "_comparison" / (stem + ".json")
        yield ["python", f"evaluation/{task}_compare.py", "--inputs",
               *(display(item.artifact(7)) for item in items), "--output", display(target)]


def write_detailed(task, experiments):
    """Keep the static commands in stage, setting, then YAML model order."""
    template = HERE / f"run_{task}.sh"
    headers = [line.strip() for line in template.read_text(encoding="utf-8").splitlines()
               if line.strip().startswith("# stage ")]
    stages = QA_SCRIPTS if task == "qa" else SCRIPTS
    if len(headers) != len(stages):
        raise ValueError(f"Expected {len(stages)} stage headings in {template}")
    groups = {}
    for item in experiments:
        key = display(item.settings), item.experiment["input_mode"], item.experiment["instruction_mode"]
        groups.setdefault(key, []).append(item)
    target = HERE / f"run_detailed_{task}.sh"
    with atomic_file(target) as stream:
        stream.write('#!/usr/bin/env bash\nset -euo pipefail\ncd -- "$(dirname -- "$0")/.."\n')
        stream.write('export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1\n')
        stream.write('if [[ -n ${PYTHON:-} ]]; then hash -p "$PYTHON" python; fi\n')
        stream.write('if [[ ${1:-} != --stage-7-only ]]; then\n')
        for stage in stages:
            if stage == 7:
                stream.write("fi\n")
            stream.write("\n" + headers[stage - 1] + "\n")
            for (settings, mode, instruction), items in groups.items():
                label = f"{mode} | {instruction}"
                if stage in (2, 3):
                    label += " | " + settings
                stream.write("# " + " ".join(label.splitlines()) + "\n")
                for item in items:
                    stream.write(shlex.join(stage_command(item, stage)) + "\n")
        for cmd in comparison_commands(experiments):
            unit = "questions" if task == "qa" else "article pairs and conflict points"
            stream.write(f"\n# Compare the same evaluable {unit} across models.\n")
            stream.write(shlex.join(cmd) + "\n")
    print(f"Wrote {display(target)}", file=sys.stderr)


def list_jobs(argv=None):
    cli = parser("Plan GlobeSumm evaluation stages or generate a detailed Bash script.")
    cli.add_argument("--compare", action="store_true", help="Compare completed Stage 7 results")
    with redirect_stdout(sys.stderr):
        args = cli.parse_args(argv)
    try:
        selected = jobs(args)
        if args.compare:
            if not args.write_detailed:
                for cmd in comparison_commands(selected):
                    print(shlex.join(cmd), flush=True)
                    if not args.dry_run:
                        if args.task == "QA":
                            from evaluation.qa_compare import main
                        else:
                            from evaluation.summarization_compare import main
                        main(cmd[2:])
            return
        if args.write_detailed:
            if args.model_name or args.limit or args.resume or args.dry_run or args.stage_7_only:
                cli.error("--write-detailed generates a full script and cannot be combined with run controls")
            write_detailed(args.task.lower(), selected)
            return
        for item in selected:
            if args.stage_7_only:
                check_file(item.artifact(6))
            else:
                item.check()
        if args.dry_run and not args.stage_7_only:
            from evaluation.judge import settings
            settings(selected[0].settings)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        cli.error(str(exc))
    for item in selected:
        exp = item.experiment
        preview = ""
        extras = ["--stage-7-only"] if args.stage_7_only else pair_options(item)
        if args.dry_run:
            extras.append("--dry-run")
            if not args.stage_7_only:
                preview = "\n".join(shlex.join(stage_command(item, n)) for n in item.scripts if n > 1)
        fields = (display(item.source), display(item.result_folder), item.artifact(1).name,
                  exp["input_mode"], exp["instruction_mode"], exp["model_id"], display(item.reference),
                  display(item.settings), item.options.get("review_data", "").replace("\\", "/"),
                  "--resume" if args.resume else "", preview, len(extras), *extras)
        for value in fields:
            sys.stdout.buffer.write(str(value).encode("utf-8") + b"\0")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    list_jobs()
