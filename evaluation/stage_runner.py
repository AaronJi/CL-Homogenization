"""Execute one stage with checked upstream artifacts and atomic checkpoints."""
import argparse
from collections import Counter
from dataclasses import dataclass
import inspect
from pathlib import Path
import shlex
import sys
from time import monotonic

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation import summary_metrics
from evaluation import summary_pairs
from evaluation.judge import Judge, settings
from evaluation.pipeline import (
    HERE, ROOT, SCHEMA, QA_SCHEMA, SCRIPTS, QA_SCRIPTS, PAIR_OPTIONS, check_file, digest,
    experiment_fields, file_hash, manifest_path, positive, read_json, read_rows, relative,
    resolve, save_json, write_rows,
)
from evaluation.summary_references import load_catalog


@dataclass
class StageRun:
    """A single invocation. All paths and experiment labels come from the CLI."""
    task: str
    source: Path
    target: Path
    experiment: dict
    options: dict
    reference: Path | None
    settings: Path | None
    limit: int | None

    @property
    def scripts(self):
        return QA_SCRIPTS if self.task == "qa" else SCRIPTS

    @property
    def schema(self):
        return QA_SCHEMA if self.task == "qa" else SCHEMA

    @property
    def result_folder(self):
        return self.target.parent


def stage_parser(stage, task):
    cli = argparse.ArgumentParser(description=f"GlobeSumm evaluation stage {stage}", allow_abbrev=False)
    cli.add_argument("--input", required=True, help="Inference JSONL or the previous stage's JSONL")
    cli.add_argument("--output_folder", required=True)
    cli.add_argument("--output_name", required=True, help="Filename inside --output_folder")
    if task is None:
        cli.add_argument("--task", choices=("summarization", "QA", "qa"), required=True)
    else:
        cli.set_defaults(task=task)
    if stage in (1, 2):
        cli.add_argument("--reference_data", required=True, help="Source annotations or enriched QA JSONL")
    cli.add_argument("--input_mode", required=True, choices=["joint_input"])
    cli.add_argument("--instruction_mode", required=True)
    cli.add_argument("--model_name", required=True, help="Evaluated model, recorded as model_id")
    if stage == 1:
        cli.add_argument("--limit", type=positive)
        cli.add_argument("--instruction_file")
        for key in PAIR_OPTIONS:
            cli.add_argument("--" + key)
    if stage in (2, 3):
        cli.add_argument("--settings", required=True, help="LLM judge settings")
        cli.add_argument("--review_data", help="Optional human review JSONL")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--dry-run", action="store_true")
    return cli


def stage_run(args, stage):
    def input_file(name):
        value = getattr(args, name, None)
        if value is None:
            return None
        path = ROOT / value.replace("\\", "/")
        check_file(path)
        return path.resolve()

    task = args.task.lower()
    exp = experiment_fields(args.input_mode, args.instruction_mode, args.model_name)
    raw = input_file("input")
    reference = input_file("reference_data")
    settings_file = input_file("settings")
    name = args.output_name
    if (not name or name.strip() != name or any(c in name for c in ("/", "\\", ":"))
            or Path(name).suffix != ".jsonl"):
        raise ValueError("--output_name must be a single .jsonl filename")
    target = resolve(args.output_folder) / name
    if target.resolve() in (raw, reference, settings_file):
        raise ValueError("Output must not overwrite an input")
    if raw.suffix != ".jsonl" or (reference and (reference.suffix != ".jsonl" or raw == reference)):
        raise ValueError("Input and reference must be distinct JSONL files")
    opts = {}
    if stage == 1:
        opts = {key: getattr(args, key) for key in PAIR_OPTIONS if getattr(args, key) is not None}
        unsupported = ({"input_template", "article_data"} if task == "qa" else
                       {"backgrounds_tag", "qa_instances"}) & opts.keys()
        if unsupported:
            raise ValueError(f"Unexpected {task} options: {sorted(unsupported)}")
        if args.instruction_file:
            opts["instruction_files"] = {args.instruction_mode: args.instruction_file}
        elif task == "qa" and args.instruction_mode != "instruction_standard":
            raise ValueError("A custom QA instruction mode requires --instruction_file")
    if getattr(args, "review_data", None):
        opts["review_data"] = args.review_data
    return StageRun(task, raw, target, exp, opts, reference, settings_file, getattr(args, "limit", None))


def pairing(job):
    if job.task == "qa":
        from evaluation import qa_pairs
        return qa_pairs
    return summary_pairs


def protocol(stage, job):
    modules = {
        1: ["summary_pairs.py", "aggregate_ariticles_pairs.py"],
        2: ["summary_references.py", "judge.py", "prompts/references.py"],
        3: ["summary_atomic.py", "judge.py", "prompts/atomic.py"],
        4: ["summary_metrics.py"], 5: ["summary_metrics.py"], 6: ["summary_metrics.py"],
        7: ["summary_metrics.py"],
    }
    if job.task == "qa":
        modules = {
            1: [*modules[1], "qa_pairs.py", "summary_references.py",
                "../build_QA_task/export_qa.py", "../build_QA_task/create_test_data.py",
                "../build_QA_task/qa_common.py", "../build_QA_task/qa_schemas.py"],
            2: [*modules[2], "qa_references.py", "prompts/qa_references.py",
                "../build_QA_task/qa_schemas.py", "qa_pairs.py", "../build_QA_task/export_qa.py"],
            3: ["qa_judgments.py", "judge.py", "prompts/qa_atomic.py", "summary_atomic.py"],
            4: ["qa_metrics.py"], 5: ["qa_metrics.py"], 6: ["qa_metrics.py"],
            7: ["qa_metrics.py"],
        }
    # Both summary judges share the original base protocol. The efficient CLI adds
    # its own implementation and prompt hashes on top of this in execute().
    script = "summarization_atomic.py" if stage == 3 and job.task == "summarization" else job.scripts[stage]
    files = modules[stage] + ["pipeline.py", "stage_runner.py", script]
    versions = {name: file_hash(HERE / name) for name in files}
    if stage <= 6 or job.task == "qa":
        # Preserve the exact identities of unchanged stages across runner-only extensions.
        compat = read_json(HERE / "runner_compat.json")
        if all(versions[name] == value for name, value in compat["summary_stage_7_runners"].items()):
            versions.update(compat["stage_7_runners"])
        if stage <= 6 and all(versions[name] == value for name, value in compat["stage_7_runners"].items()):
            versions.update(compat["previous_runners"])
    if stage == 3 and job.task == "summarization":
        versions["joint"] = digest([inspect.getsource(summary_metrics.joint_category),
                                    summary_metrics.CONFLICT_LABELS, summary_metrics.SAME_LABEL,
                                    summary_metrics.RETENTION, summary_metrics.SELECTION])
    if stage in (2, 3):
        versions["settings"] = file_hash(job.settings)
    if stage == 4 and job.task == "summarization":
        versions["tokenizer"] = [summary_metrics.TOKENIZER_ID, summary_metrics.TOKENIZER_VERSION]
    return digest([job.schema, versions])


def input_identity(job, stage):
    paths = {"input": job.source}
    if job.reference:
        paths["reference"] = job.reference
    if stage == 1:
        paths.update(pairing(job).assets(job))
        if "article_data" in job.options:
            paths["article_data"] = resolve(job.options["article_data"])
    return {k: {"path": relative(v), "sha256": file_hash(v)} for k, v in paths.items()}


def dependencies(job, stage, inputs, manifests):
    deps = {"schema": job.schema, "stage": stage, "protocol": protocol(stage, job),
            "experiment": job.experiment, "inputs": inputs,
            "upstream": [m["sha256"] for m in manifests]}
    if stage == 1:
        deps.update(limit=job.limit, replicate_id=job.options.get("replicate_id"))
    if job.options.get("review_data"):
        deps["review_hash"] = digest([review for review in read_rows(resolve(job.options["review_data"]))
                                      if review["stage"] == stage])
    return deps


def checked_manifest(artifact, checksum=None):
    path = manifest_path(artifact)
    if not path.is_file():
        return None
    manifest = read_json(path)
    if resolve(manifest["path"]) != artifact or manifest["status"] not in ("complete", "partial"):
        return None
    if not artifact.is_file() or manifest["sha256"] != (checksum or file_hash(artifact)):
        return None
    for extra in manifest["additional_artifacts"]:
        file = resolve(extra["path"])
        if not file.is_file() or file_hash(file) != extra["sha256"]:
            return None
    return manifest


def reusable(job, stage, existing, deps):
    if not existing or existing["status"] != "complete":
        return False
    previous = existing["dependencies"]
    if previous == deps:
        return True
    if stage != 1 or job.task != "qa":
        return False
    # A renamed inference file can keep its original provenance in the cached rows.
    # Require the original path to be gone and every hash and other input to match.
    old_path = previous["inputs"]["input"]["path"]
    old = resolve(old_path)
    if old.exists() or old.parent != job.source.parent:
        return False
    inputs = deps["inputs"]
    renamed = {**inputs, "input": {**inputs["input"], "path": old_path}}
    return previous == {**deps, "inputs": renamed}


def upstream(job, stage, inputs):
    """Follow the actual JSONL input and its manifests, independent of folder conventions."""
    prior = []
    artifact = job.source
    for number in range(stage - 1, 0, -1):
        manifest = checked_manifest(artifact, inputs["input"]["sha256"] if number == stage - 1 else None)
        if not manifest:
            raise ValueError(f"Stage {number} is missing, changed or incompatible: {artifact}")
        deps = manifest["dependencies"]
        if (manifest["task"] != job.task or deps["stage"] != number or deps["schema"] != job.schema
                or deps["experiment"] != job.experiment):
            raise ValueError(f"Stage {number} task, stage or experiment mismatch: {artifact}")
        if job.target.resolve() == artifact:
            raise ValueError("Output must not overwrite an earlier stage")
        prior.append(manifest)
        artifact = resolve(deps["inputs"]["input"]["path"])
    prior.reverse()
    for index, manifest in enumerate(prior):
        if manifest["dependencies"]["upstream"] != [m["sha256"] for m in prior[:index]]:
            raise ValueError(f"Inconsistent upstream files for stage {index + 1}")
    if stage == 2 and inputs["reference"]["sha256"] != prior[0]["dependencies"]["inputs"]["reference"]["sha256"]:
        raise ValueError("Stage 2 must use the same reference data as stage 1")
    if prior and any(job.target.resolve() == resolve(item["path"])
                     for item in prior[0]["dependencies"]["inputs"].values()):
        raise ValueError("Output must not overwrite source data")
    return prior


def combined(job, prior):
    """Read the supplied input and join earlier evidence by exact sample identity."""
    streams = [read_rows(resolve(m["path"])) for m in prior[:-1]] + [read_rows(job.source)]
    for rows in zip(*streams, strict=True):
        merged = {}
        for part in rows:
            if part["sample_metadata"] != rows[0]["sample_metadata"] or part["schema_version"] != job.schema:
                raise ValueError("Inconsistent sample identity or version across stages")
            merged.update(part)
        meta = merged["sample_metadata"]
        if meta["task"] != job.task or any(meta[k] != v for k, v in job.experiment.items()):
            raise ValueError("Sample belongs to another task or experiment")
        yield merged


def reference_record(row, catalog, judge, job, inputs):
    meta = row["sample_metadata"]
    key = (meta["event_id"], meta["article_x_id"], meta["article_y_id"])
    source = catalog.get(key)
    # Only these fields are available to the validator. No output, job or model IDs.
    pair = {k: meta[k] for k in ("event_id", "article_pair_id", "shared_context_sha256")}
    pair["article_pair"] = row["article_pair"]
    if job.task == "qa":
        from evaluation.qa_pairs import selected_items
        from evaluation.qa_references import validate_reference
        # Reconstruct selected candidates solely from the frozen export, never from predictions.
        pair["qa_pairs"] = selected_items(source)
        if ([(q["type"], q["qa_id"]) for q in pair["qa_pairs"]] !=
                [(q["type"], q["question_pair_id"]) for q in row["output_pair"]["qa_pairs"]]):
            raise ValueError(f"QA export selection changed for {key}")
    else:
        from evaluation.summary_references import validate_reference
    identity = digest([pair, digest(source), judge.protocol])
    judge.begin({"reference_input": identity})
    reference = validate_reference(pair, source, judge)
    reference["reference_source"] = {**inputs["reference"], "key": list(key)}
    reference["reference_input_hash"] = identity
    reference["reference_audit"]["human_reviews"] = [
        a["human_review"] for a in judge.calls if "human_review" in a]
    ref_hash = digest(reference)
    snapshot_id = digest([identity, ref_hash])
    reference.update(reference_snapshot_id=snapshot_id, reference_hash=ref_hash)
    snapshot = judge.root / "snapshots" / f"{snapshot_id}.json"
    if snapshot.exists():
        if read_json(snapshot) != reference:
            raise ValueError(f"Reference snapshot mismatch at {snapshot}")
    elif reference["reference_status"] != "stage_error":
        save_json(snapshot, reference)
    validity = row["evaluation_validity"]
    validity["reference_status"] = reference["reference_status"]
    audit = reference["reference_audit"]
    validity["reference_review"] = {
        "pending_ids": [item["candidate_id"] for family in ("kis_clp", "conflict", "redundancy")
                        for item in audit[family] if "needs_review" in
                        (item.get("status"), item.get("kis_status"), item.get("clp_status"))],
        "invalid_ids": [item["candidate_id"] for family in ("kis_clp", "conflict", "redundancy")
                        for item in audit[family] if "invalid_reference" in
                        (item.get("status"), item.get("kis_status"), item.get("clp_status"))],
        "unprocessed_ids": audit.get("unprocessed_candidate_ids", {}),
    }
    if job.task == "qa":
        validity["reference_review"]["qa"] = [
            {k: item[k] for k in ("type", "question_pair_id", "reference_status", "rationale")}
            for item in reference["qa_reference_pairs"] if item["reference_status"] != "valid"]
    if reference["reference_status"] != "ready":
        validity["failure_reasons"].append({
            "code": reference["reference_status"], "task": job.task, "stage": 2, "side": None,
            "reason": "See reference_audit", "reference_snapshot_id": snapshot_id,
        })
    return {"sample_metadata": meta, "schema_version": job.schema, "shared_reference": reference,
            "reference_calls": judge.calls, "evaluation_validity": validity}


def process(job, stage, inputs, prior, stats, judge):
    if stage == 1:
        yield from pairing(job).prepare(job, inputs["input"]["sha256"], stats)
        return
    if stage == 7:
        if job.task == "qa":
            from evaluation.qa_global import aggregate, linked_rows
            rows = linked_rows(job.source, prior[2])
        else:
            from evaluation.summarization_global import aggregate
            rows = read_rows(job.source)
        result = aggregate(rows, job.experiment, prior[-1]["records"])
        stats.update(result["coverage"]["sample_status_counts"])
        stats["input_samples"] = result["coverage"]["samples"]
        stats["with_stage_error"] = result["coverage"]["samples_with_stage_error"]
        yield result
        return

    if stage == 3:
        if job.task == "qa":
            from evaluation.qa_judgments import atomic
        else:
            from evaluation.summary_atomic import atomic
    if stage >= 4:
        if job.task == "qa":
            from evaluation import qa_metrics as metrics
        else:
            metrics = summary_metrics
    catalog = load_catalog(job.reference) if stage == 2 else None
    for row in combined(job, prior):
        meta = row["sample_metadata"]
        base = {"schema_version": job.schema, "sample_metadata": meta}
        if stage == 2:
            yield reference_record(row, catalog, judge, job, inputs)
        elif stage == 3:
            judge.begin({"experiment": job.experiment, "reference_hash": row["shared_reference"]["reference_hash"],
                         "shared_context_sha256": meta["shared_context_sha256"]})
            result = atomic(row, judge)
            yield {**base, "atomic_level": result["atomic_level"], "atomic_calls": judge.calls,
                   "evaluation_validity": result["evaluation_validity"]}
        elif stage in (4, 5):
            result = metrics.side_level(row) if stage == 4 else metrics.sample_level(row)
            if job.task == "qa":
                fields = ["side_level", "evaluation_validity"]
                if stage == 5:
                    fields.extend(("qa_q1", "qa_q2"))
                if "diagnostic_only" in result:
                    fields.append("diagnostic_only")
            else:
                fields = ["summarization_x", "summarization_y", "evaluation_validity"]
                if stage == 5:
                    fields.append("summarization_joint")
            yield {**base, **{k: result[k] for k in fields}}
        else:
            metrics.validate_result(row)
            def link(number):
                artifact = prior[number - 1]
                return {"path": artifact["path"], "sha256": artifact["sha256"], "sample_key": meta["sample_key"]}
            ref = row["shared_reference"]
            keys = ("reference_snapshot_id", "reference_hash", "reference_status",
                    "reference_validation_version", "conflict_status", "redundancy_status")
            if job.task == "qa":
                keys += ("qa_reference_counts", "qa_reference_ids")
                fields = ["side_level", "qa_q1", "qa_q2", "evaluation_validity"]
                if "diagnostic_only" in row:
                    fields.append("diagnostic_only")
            else:
                keys += ("dpr_denominator", "total_common_facts", "summary_reference_status")
                fields = ["summarization_x", "summarization_y", "summarization_joint", "evaluation_validity"]
            shared = {k: ref[k] for k in keys}
            shared["artifact_ref"] = link(2)
            yield {**base, "shared_reference": shared, "pair_artifact_ref": link(1), "atomic_artifact_ref": link(3),
                   **{k: row[k] for k in fields}}


def tracked(records, stats, stage):
    for number, row in enumerate(records, 1):
        validity = row["evaluation_validity"]
        stats[validity["sample_status"]] += 1
        if stage >= 2:
            stats["reference_" + validity["reference_status"]] += 1
        reasons = validity["failure_reasons"]
        if any(r["code"] == "stage_error" for r in reasons):
            stats["with_stage_error"] += 1
        if reasons:
            stats["with_issues"] += 1
        if stage in (2, 3) and number % 10 == 0:
            print(f"Stage {stage}: processed {number} samples, {stats['with_stage_error']} with errors",
                  flush=True)
        yield row


def review_queue(output):
    for row in read_rows(output):
        validity = row["evaluation_validity"]
        reasons = validity["failure_reasons"]
        statuses = validity["metric_statuses"]
        if (not reasons and not validity.get("reference_review", {}).get("qa")
                and all(v in ("valid", "no_matched_reference_language", "no_factual_claims",
                              "no_homogenization", "no_one_sided_bias", "no_valid_questions")
                        for v in statuses.values())):
            continue
        yield {"sample_metadata": row["sample_metadata"], "evaluation_validity": validity,
               "judge_calls": row.get("reference_calls", row.get("atomic_calls")),
               "reference": row.get("shared_reference", {}).get("artifact_ref"),
               "atomic": row.get("atomic_artifact_ref")}


def artifact_info(path, count):
    return {"path": relative(path), "sha256": file_hash(path), "records": count}


def execute(job, stage, args):
    target = job.target
    start = monotonic()
    inputs = input_identity(job, stage)
    previous_stages = upstream(job, stage, inputs)
    deps = dependencies(job, stage, inputs, previous_stages)
    stats = Counter()
    if args.dry_run:
        if stage in (2, 3):
            settings(job.settings)
        if stage == 1:
            count = sum(1 for _ in pairing(job).prepare(job, inputs["input"]["sha256"], stats))
            print(f"{job.experiment['model_id']}: {count} selected pairs. {dict(stats)}", flush=True)
            if stats["invalid_pair"] or stats["missing_reference"]:
                raise ValueError("Preflight found invalid input or missing source links")
        if stage == 7:
            list(process(job, stage, inputs, previous_stages, stats, None))
            task = "QA" if job.task == "qa" else job.task
            print(f"Stage 7: validated {stats['input_samples']} {task} samples")
        return
    if args.resume:
        existing = checked_manifest(target)
        if reusable(job, stage, existing, deps):
            print(f"Reusing {relative(target)}", flush=True)
            return

    judge = Judge(job, stage, deps["protocol"]) if stage in (2, 3) else None
    try:
        records = process(job, stage, inputs, previous_stages, stats, judge)
        count = write_rows(target, records if stage == 7 else tracked(records, stats, stage))
    finally:
        if judge is not None:
            judge.close()
    if not count or (previous_stages and count != (1 if stage == 7 else previous_stages[0]["records"])):
        raise ValueError("Stage lost or added samples")
    extras = []
    if stage in (1, 2, 3, 6):
        path = target.with_suffix(".review.jsonl")
        extras.append(artifact_info(path, write_rows(path, review_queue(target))))
    manifest = {
        **artifact_info(target, count), "additional_artifacts": extras, "dependencies": deps,
        "status": "partial" if stats["with_stage_error"] else "complete",
        "counts": dict(stats), "elapsed_seconds": monotonic() - start,
        "task": job.task, "limit": previous_stages[0]["limit"] if previous_stages else job.limit,
    }
    if job.task == "qa":
        from build_QA_task.export_qa import MATCH_SEED
        manifest["qa_reference_role"] = {
            "reference_data": "enriched", "selection": "export_qa.matched_items",
            "selection_seed": MATCH_SEED, "instances_verified": "qa_instances" in (
                previous_stages[0]["dependencies"]["inputs"] if previous_stages else inputs),
        }
    if stage in (2, 3):
        manifest["judge"] = judge.config
        manifest["template_version"] = judge.prompts.VERSION
        manifest["template_hashes"] = {name: digest(text) for name, text in judge.prompts.PROMPTS.items()}
    if 4 <= stage <= 6 and job.task == "summarization":
        manifest["tokenizer"] = {"id": summary_metrics.TOKENIZER_ID, "version": summary_metrics.TOKENIZER_VERSION,
                                 "policy": "Casefold then NFC; letters, numbers and attached marks. "
                                           "Punctuation separates tokens. No stemming.",
                                 "languages": sorted(summary_metrics.WORD_LANGUAGES)}
    if stage == 6:
        manifest["stages"] = previous_stages
        manifest["aggregation"] = (
            "Q1 paired accuracy, Q2 pooled answer count accuracy and pair diagnostics. No global scores."
            if job.task == "qa" else
            "Separate side scores and sufficient counts only. No side means or global scores.")
    if stage == 7:
        result = next(read_rows(target))
        if job.task == "qa":
            manifest["aggregation"] = (
                "Q1 paired accuracy, partial credit and graded score use released pairs. "
                "Q1 answer accuracy pools independently released sides. Q2 pools answers and pairs "
                "separately. Language groups use query languages. Language pairs are unordered.")
            metrics = result["qa_q1"]
            names = ("q1_paired_accuracy", "q1_answer_accuracy", "q1_partial_credit_score", "q1_graded_score")
        else:
            manifest["aggregation"] = result["aggregation_policy"]
            metrics = result["summarization"]
            names = (*summary_metrics.METRICS[:4], "rouge_l_f1")
        print(" ".join(f"{k}={metrics[k]:.2%}" if metrics[k] is not None else f"{k}=null"
                       for k in names), flush=True)
    save_json(manifest_path(target), manifest)
    unit = "global result" if stage == 7 else "samples"
    print(f"Stage {stage}: {count} {unit}, {manifest['status']}, {relative(target)}", flush=True)


def stage_main(stage, task=None):
    args = stage_parser(stage, task).parse_args()
    print(shlex.join(["python", *sys.argv]), flush=True)
    try:
        execute(stage_run(args, stage), stage, args)
    except (OSError, RuntimeError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise SystemExit(f"Stage {stage} failed: {exc}") from None
