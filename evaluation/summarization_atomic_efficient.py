"""Efficient summarization Stage 3 with the same inputs and exports as Stage 3."""

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shlex
import shutil
import sys
from tempfile import TemporaryDirectory, mkdtemp
from threading import local
from time import monotonic

import yaml

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation import stage_runner as stages, summary_atomic_efficient as efficient
from evaluation.judge import Judge, settings
from evaluation.pipeline import (
    digest, file_hash, manifest_path, positive, relative, save_json, write_rows,
)
from evaluation.prompts import atomic_efficient as prompts


class EfficientJudge(Judge):
    """Reuse validation, retries, human overrides and request auditing from the normal judge."""

    def __init__(self, job, protocol):
        super().__init__(job, 3, protocol)
        self.prompts = prompts
        self.root = job.result_folder / "_judge_efficient"
        self.usage = Counter()

    def _send(self, prompt, user):
        self.usage["api_attempts"] += 1
        response = super()._send(prompt, user)
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.usage["responses_with_usage"] += 1
            self.usage["input_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
            self.usage["output_tokens"] += getattr(usage, "completion_tokens", 0) or 0
            details = getattr(usage, "prompt_tokens_details", None)
            self.usage["cached_input_tokens"] += getattr(details, "cached_tokens", 0) or 0
        return response


def _records(job, prior, protocol, workers, usage):
    """Bound the queue, reuse one client per thread and write in original sample order."""
    state = local()
    clients = []

    def score(row):
        if not hasattr(state, "judge"):
            state.judge = EfficientJudge(job, protocol)
            clients.append(state.judge)
        judge = state.judge
        meta = row["sample_metadata"]
        judge.begin({"experiment": job.experiment,
                     "reference_hash": row["shared_reference"]["reference_hash"],
                     "shared_context_sha256": meta["shared_context_sha256"]})
        result = efficient.atomic(row, judge)
        judge.usage["validated_calls"] += sum(c["status"] == "validated" for c in judge.calls)
        return {"schema_version": job.schema, "sample_metadata": meta,
                "atomic_level": result["atomic_level"], "atomic_calls": judge.calls,
                "evaluation_validity": result["evaluation_validity"]}

    pending = deque()
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        for row in stages.combined(job, prior):
            pending.append(pool.submit(score, row))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        for client in clients:
            usage.update(client.usage)
            client.close()


def _publish(job, directory, manifest):
    """Preserve an existing result set when the two CLIs use the same output name."""
    target = job.target
    paths = (target, target.with_suffix(".review.jsonl"), manifest_path(target))
    save_json(directory / paths[-1].name, manifest)
    existing = [path for path in paths if path.exists()]
    if existing:
        archive = target.parent / "_previous"
        archive.mkdir(exist_ok=True)
        backup = Path(mkdtemp(dir=archive, prefix="stage-3-"))
        for path in existing:
            shutil.copy2(path, backup / path.name)
        print(f"Previous Stage 3 files saved in {relative(backup)}", flush=True)
    # Commit the checksummed manifest last, after both data files have been written.
    for path in paths:
        (directory / path.name).replace(path)


def execute(job, args):
    start = monotonic()
    inputs = stages.input_identity(job, 3)
    prior = stages.upstream(job, 3, inputs)
    config = settings(job.settings)
    deps = stages.dependencies(job, 3, inputs, prior)
    # Keep the original runner and all of its protocol hashes untouched.
    deps["protocol"] = digest([deps["protocol"], prompts.VERSION, *(
        file_hash(Path(name)) for name in (__file__, efficient.__file__, prompts.__file__))])
    target = job.target
    expected = prior[0]["records"]
    if args.dry_run:
        count = sum(1 for _ in stages.combined(job, prior))
        if not count or count != expected:
            raise ValueError("Stage 1 and 2 record counts do not match")
        print(f"Efficient Stage 3: {count} pairs, {args.workers} workers, {relative(target)}")
        if target.exists():
            print("An existing result will be backed up before replacement.")
        return
    if args.resume:
        old = stages.checked_manifest(target)
        if old and old["status"] == "complete" and old["dependencies"] == deps:
            print(f"Reusing {relative(target)}", flush=True)
            return

    stats, usage = Counter(), Counter()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent, prefix=".stage-3-") as temp:
        directory = Path(temp)
        output = directory / target.name
        review = output.with_suffix(".review.jsonl")
        records = _records(job, prior, deps["protocol"], args.workers, usage)
        try:
            count = write_rows(output, stages.tracked(records, stats, 3))
        finally:
            records.close()
        if not count or count != expected:
            raise ValueError("Stage 3 lost or added samples")
        reviews = write_rows(review, stages.review_queue(output))
        manifest = {
            "path": relative(target), "sha256": file_hash(output), "records": count,
            "additional_artifacts": [{"path": relative(target.with_suffix(".review.jsonl")),
                                      "sha256": file_hash(review), "records": reviews}],
            "dependencies": deps, "task": job.task, "limit": prior[0]["limit"],
            "status": "partial" if stats["with_stage_error"] else "complete",
            "counts": dict(stats), "elapsed_seconds": monotonic() - start,
            "judge": config, "template_version": prompts.VERSION,
            "template_hashes": {k: digest(v) for k, v in prompts.PROMPTS.items()},
            "usage": dict(usage), "workers": args.workers,
        }
        _publish(job, directory, manifest)
    print(f"Efficient Stage 3: {count} samples, {manifest['status']}, {relative(target)}", flush=True)
    print(f"Usage for this run: {dict(usage)}", flush=True)


def main():
    cli = stages.stage_parser(3, "summarization")
    cli.description = __doc__
    cli.add_argument("--workers", type=positive, default=8, help="Concurrent samples (default 8)")
    args = cli.parse_args()
    print(shlex.join(["python", *sys.argv]), flush=True)
    try:
        execute(stages.stage_run(args, 3), args)
    except (OSError, RuntimeError, KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise SystemExit(f"Efficient Stage 3 failed: {exc}") from None


if __name__ == "__main__":
    main()
