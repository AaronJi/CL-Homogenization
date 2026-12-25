"""Project-relative CLI, streaming stage boundaries and local run records."""

import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import sys
from tempfile import NamedTemporaryFile

if __package__:
    from . import qa_common as qa
else:
    import qa_common as qa

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
OUTPUTS = {
    "prepare": ("prepared",),
    "questions": ("questions",),
    "answers": ("answers",),
    "review": ("reviewed",),
    "export": ("enriched", "pairs", "instances"),
}
INPUT_STATUS = {
    "questions": ("prepared",), "answers": ("questions_generated",),
    "review": ("answers_generated",), "export": ("completed", "partial_error"),
}
NEXT_STATUS = {"prepare": "prepared", "questions": "questions_generated",
               "answers": "answers_generated"}
MODEL_STAGES = ("questions", "answers", "review")


def project_path(name):
    if not name.strip() or Path(name).anchor or PureWindowsPath(name).anchor or ":" in name:
        raise ValueError("Use a project-relative path")
    path = (PROJECT / name).resolve()
    if not path.is_relative_to(PROJECT):
        raise ValueError("Path escapes the project directory")
    return path


def check_prefix(name):
    if (not name.strip() or name.strip() != name or any(c in name for c in '/\\:*?"<>|.')
            or any(name.lower().endswith("_qa_" + suffix)
                   for outputs in OUTPUTS.values() for suffix in outputs)):
        raise ValueError("--prefix must be a filename stem without directories, extension or QA suffix")


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


@contextmanager
def atomic_text(path):
    target = NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=path.parent,
                                prefix=".qa-", suffix=".tmp", delete=False)
    try:
        with target as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(target.name, path)
    finally:
        Path(target.name).unlink(missing_ok=True)


def save_json(path, data):
    with atomic_text(path) as out:
        json.dump(data, out, ensure_ascii=False, allow_nan=False, indent=2)
        out.write("\n")


def write_row(out, row):
    out.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def rows(path):
    """Keep physical line numbers for JSONL and one-based indices for JSON arrays."""
    with path.open("r", encoding="utf-8-sig") as stream:
        first = next((line for line in stream if line.strip()), "")
        stream.seek(0)
        if first.lstrip().startswith("["):
            for index, value in enumerate(qa.strict_loads(stream.read()), 1):
                yield index, value, None
        else:
            for index, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        value = qa.strict_loads(line)
                    except ValueError:
                        yield index, None, "invalid_json_line"
                    else:
                        yield index, value, None


def has_stage_error(data):
    return any(isinstance(w, dict) and w.get("level") == "stage_error" for w in data["warnings"])


def candidate_groups(run, data, context):
    """Keep the stored order. Invalid candidates stay in the audit record, outside requests."""
    groups = {kind: [] for kind in qa.SETTINGS}
    id_counts = Counter(item["qa_id"] for kind in groups for item in data[kind.lower()]
                        if isinstance(item, dict) and qa.nonblank(item.get("qa_id")))
    for kind, entries in groups.items():
        for ordinal, item in enumerate(data[kind.lower()], 1):
            try:
                view = qa.question_view(item, context, data["sample_id"], kind, ordinal)
                qa.require(id_counts[view["qa_id"]] == 1, "duplicate_qa_id")
                entries.append((item, view))
            except qa.ContractError as exc:
                if isinstance(item, dict):
                    item["status"] = "stage_error"
                run.issue(data, str(exc), type=kind, ordinal=ordinal)
    return groups


def duplicate_questions(index):
    """Flag later exact repeats within this sample. The reviewer handles paraphrases."""
    seen, pivots, duplicates = set(), set(), set()
    for question in index:
        key = (question["type"], qa.question_key(question))
        if key in seen:
            duplicates.add(question["qa_id"])
        seen.add(key)
        if question["type"] == "Q1":
            pivot = qa.pivot_key(question)
            if pivot in pivots:
                duplicates.add(question["qa_id"])
            pivots.add(pivot)
    return duplicates


class Run:
    def __init__(self, stage, args):
        self.stage, self.args = stage, args
        check_prefix(args.prefix)
        self.source = project_path(args.input)
        if not self.source.is_file():
            raise ValueError(f"Input file not found: {args.input}")
        self.folder = project_path(args.output_dir)
        self.base = args.prefix + "_qa_"
        self.paths = {key: self.path(key + ".jsonl") for key in OUTPUTS[stage]}
        self.manifest_path = self.path("manifest.json")
        self.stats_path = self.path("stats.json")
        self.errors_path = self.path("errors.jsonl")
        self.cache = self.path("cache")
        if self.source.is_relative_to(self.cache):
            raise ValueError("Input must not be inside the output cache")
        self.counts = Counter(input_rows=0, valid_rows=0, invalid_rows=0, partial_rows=0,
                              input_error=0, stage_error=0, context_errors=0)
        for key in OUTPUTS[stage]:
            self.counts[key + "_rows"] = 0
        self.seen = set()
        self.errors = []
        self.line = None
        self.client = None
        self.streams = {}
        self.report = None
        self.input_hash = file_hash(self.source)

    def path(self, suffix):
        path = self.folder / (self.base + suffix)
        if path.resolve() != path or path == self.source or (
                path.is_file() and path.samefile(self.source)):
            raise ValueError(f"Unsafe or overlapping output: {path.name}")
        return path

    def issue(self, data, code, *, level="stage_error", **details):
        issue = {"stage": self.stage, "level": level, "code": code, **details}
        if data is not None:
            data["warnings"].append(issue)
        self.errors.append({**issue, "line": self.line,
                            "sample_id": data.get("sample_id") if data else None})
        self.counts[level] += 1
        if code == "context_mismatch":
            self.counts["context_errors"] += 1

    def emit(self, name, row):
        write_row(self.streams[name], row)
        self.counts[name + "_rows"] += 1

    def _load_manifest(self):
        if self.manifest_path.exists():
            manifest = qa.strict_loads(self.manifest_path.read_text(encoding="utf-8"))
            if (not isinstance(manifest, dict) or manifest.get("schema_version") != qa.VERSION
                    or manifest.get("mapping") != qa.MAPPING
                    or not isinstance(manifest.get("stages"), dict)):
                raise ValueError("Incompatible run manifest. Choose a separate output directory or prefix")
            return manifest
        if any(p.exists() for p in (self.stats_path, self.errors_path, self.cache)):
            raise ValueError("Unmatched run artifacts. Choose a separate output directory or prefix")
        return {"schema_version": qa.VERSION, "mapping": qa.MAPPING, "stages": {}}

    def _start(self):
        self.manifest = self._load_manifest()
        stages = self.manifest["stages"]
        args = vars(self.args)
        spec = {"arguments": args, "input_sha256": self.input_hash}
        if self.client:
            spec.update(self.client.metadata)
        previous = stages.get(self.stage)
        # A successful batch can be replayed after an interrupted or partially failed stage.
        # A different experiment must never silently replace an existing run.
        if previous:
            before = previous["spec"]
            if (before != spec and not (
                    previous["state"] in ("running", "partial_error")
                    and {k: v for k, v in before.items() if k != "input_sha256"}
                    == {k: v for k, v in spec.items() if k != "input_sha256"})):
                raise ValueError("Stage inputs or settings changed. Choose a new prefix or output directory")
        elif any(p.exists() for p in self.paths.values()):
            raise ValueError("Existing output has no matching stage manifest. Choose a new prefix")
        for name, info in stages.items():
            for filename, digest in info.get("files", {}).items():
                if self.folder / filename == self.source and digest != self.input_hash:
                    raise ValueError(f"Input differs from the recorded {name} output. Use a new prefix")
        self.folder.mkdir(parents=True, exist_ok=True)
        stages[self.stage] = {"spec": spec, "state": "running"}
        if self.client and previous:
            self.client.restore_stats(previous.get("api", {}))
            stages[self.stage]["api"] = self.client.run_stats()
        save_json(self.manifest_path, self.manifest)

    def checkpoint_api(self):
        """Keep provider-reported usage across interruptions, even before publication."""
        self.manifest["stages"][self.stage]["api"] = self.client.run_stats()
        save_json(self.manifest_path, self.manifest)

    def _finish(self):
        old_errors = []
        if self.errors_path.exists():
            for _, record, error in rows(self.errors_path):
                if error or not isinstance(record, dict):
                    raise ValueError("Invalid existing errors file")
                if record.get("stage") != self.stage:
                    old_errors.append(record)
        with atomic_text(self.errors_path) as out:
            for item in old_errors + self.errors:
                write_row(out, item)
        info = self.manifest["stages"][self.stage]
        info["counts"] = dict(self.counts)
        info["files"] = {p.name: file_hash(p) for p in self.paths.values()}
        info["state"] = "partial_error" if any(self.counts[k] for k in (
            "stage_error", "input_error", "partial_rows", "invalid_rows")) else "completed"
        if self.client:
            info["api"] = self.client.run_stats()
        stats = {"stages": {stage: {key: data[key] for key in ("counts", "state", "api") if key in data}
                            for stage, data in self.manifest["stages"].items()}}
        stats["context_errors"] = sum(
            entry.get("counts", {}).get("context_errors", 0) for entry in stats["stages"].values()
        )
        if self.report is not None:
            info["report"] = self.report.summary()
        stats.update(self.manifest["stages"].get("export", {}).get("report", {}))
        save_json(self.stats_path, stats)
        save_json(self.manifest_path, self.manifest)
        print(f"{self.stage}: {info['state']}, {dict(self.counts)}")
        for path in self.paths.values():
            print(path.relative_to(PROJECT))
        if info["state"] != "completed":
            print(f"Check {self.errors_path.relative_to(PROJECT)} and qa.warnings", file=sys.stderr)

    def _invalid(self, row, reason):
        # Never replace an existing namespace or invent IDs for records that lack them.
        if self.stage == "prepare" and "qa" not in row:
            row["qa"] = {
                "schema_version": qa.VERSION, "prompt_version": qa.VERSION,
                "event_id": row.get("id") if qa.nonblank(row.get("id")) else None,
                "sample_id": None, "input_scope": "multi_source",
                "context_sha256": None, "warnings": [], "q1": [], "q2": [],
            }
        data = row.get("qa")
        if not isinstance(data, dict) or not isinstance(data.get("warnings"), list):
            self.issue(None, reason, level="input_error")
            return False
        data["status"] = "input_error"
        # A damaged intermediate context invalidates both sides of every candidate.
        if self.stage != "prepare":
            for kind in qa.SETTINGS:
                items = data.get(kind.lower())
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict):
                            item["status"] = "stage_error"
                            item["checks"] = {"shared_context_ok": False, "issues": [reason]}
            self.issue(data, reason)
        else:
            self.issue(data, reason, level="input_error")
        return True

    def _process(self, row, handler):
        if self.stage == "prepare" and "qa" in row:
            self.issue(None, "existing_qa_namespace", level="input_error")
            return False
        if self.stage != "prepare":
            data = row.get("qa")
            if isinstance(data, dict) and any(
                    data.get(key) != qa.VERSION for key in ("schema_version", "prompt_version")):
                raise ValueError(f"Expected QA version {qa.VERSION} at row {self.line}. "
                                 "Regenerate from prepare_qa.py in a separate output directory")
            if isinstance(data, dict) and data.get("status") == "input_error":
                return True
            if not isinstance(data, dict) or data.get("status") not in INPUT_STATUS[self.stage]:
                raise ValueError(f"Unexpected input for {self.stage} at row {self.line}. Check stage order")
        try:
            context = qa.shared_context(row)
            sid = qa.sample_id(row)
            if sid in self.seen:
                self.issue(None, "duplicate_sample_id", level="input_error", duplicate_id=sid)
                return False
            self.seen.add(sid)
            if self.stage != "prepare":
                qa.check_context(row, context)
        except qa.ContractError as exc:
            return self._invalid(row, str(exc))
        if self.client:
            self.client.begin_row(row)
        handler(self, row, context)
        data = row["qa"]
        if self.stage in NEXT_STATUS:
            data["status"] = NEXT_STATUS[self.stage]
        else:
            data["status"] = "partial_error" if has_stage_error(data) else "completed"
        return True

    def run(self, handler):
        self._start()
        try:
            self._publish(handler)
        except (Exception, KeyboardInterrupt) as exc:
            info = self.manifest["stages"][self.stage]
            info["state"] = "partial_error"
            info["interrupted_at"] = {"line": self.line, "error_type": type(exc).__name__}
            if self.client:
                info["api"] = self.client.run_stats()
            save_json(self.manifest_path, self.manifest)
            raise
        self._finish()

    def _publish(self, handler):
        with ExitStack() as files:
            self.streams = {name: files.enter_context(atomic_text(path)) for name, path in self.paths.items()}
            primary = OUTPUTS[self.stage][0]
            for self.line, row, error in rows(self.source):
                self.counts["input_rows"] += 1
                if error or not isinstance(row, dict):
                    self.issue(None, error or "record_not_object", level="input_error")
                    continue
                if self._process(row, handler):
                    data = row["qa"]
                    if data["status"] == "input_error":
                        self.counts["invalid_rows"] += 1
                    else:
                        self.counts["valid_rows"] += 1
                        if has_stage_error(data):
                            self.counts["partial_rows"] += 1
                    self.emit(primary, row)
                if self.client and self.counts["input_rows"] % 10 == 0:
                    print(f"{self.stage}: {self.counts['input_rows']} rows processed", flush=True)
            if file_hash(self.source) != self.input_hash:
                raise ValueError("Input changed while processing. Outputs not published")
            if self.stage == "export" and self.counts["instances_rows"] != 2 * self.counts["pairs_rows"]:
                raise ValueError("Expected exactly two instances for each accepted pair")


def main(stage, handler, *, report=None):
    parser = argparse.ArgumentParser(description=handler.__doc__)
    parser.add_argument("--input", required=True, help="Project-relative input file to process in full")
    parser.add_argument("--output_dir", required=True, help="Project-relative output directory")
    parser.add_argument("--prefix", required=True, help="Filename prefix without the QA suffix")
    args = parser.parse_args()
    try:
        run = Run(stage, args)
        if report is not None:
            run.report = report()
        if stage in MODEL_STAGES:
            if __package__:
                from .llm_client import ModelClient
            else:
                from llm_client import ModelClient
            with ModelClient(run) as client:
                run.client = client
                run.run(handler)
        else:
            run.run(handler)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{stage} failed: {error}\n")
