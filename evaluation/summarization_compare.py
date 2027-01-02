"""Compare explicit Stage 7 models on shared article pairs, joint points and ROUGE sides."""
import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.pipeline import SCHEMA, digest, read_rows, relative, resolve, save_json
from evaluation.stage_runner import StageRun, checked_manifest, input_identity, upstream
from evaluation.summary_metrics import CASE_TAXONOMY
from evaluation.summarization_global import (
    CORE, ROUGE, index_pairs, joint_points, joint_summary, mean, pair_scores, sides,
)


def _index(path, signatures):
    manifest = checked_manifest(path)
    if not manifest or manifest["records"] != 1 or manifest["task"] != "summarization":
        raise ValueError(f"Expected a checked summarization global result: {path}")
    deps = manifest["dependencies"]
    exp = deps["experiment"]
    result, = read_rows(path)
    if (deps["stage"] != 7 or deps["schema"] != SCHEMA or result["experiment"] != exp
            or result["level"] != "global" or result["task"] != "summarization"):
        raise ValueError(f"Expected summarization Stage 7: {path}")
    if result.get("case_taxonomy") != CASE_TAXONOMY:
        raise ValueError(f"Summarization case definitions changed. Recompute Stage 7 for {path}")
    source = resolve(deps["inputs"]["input"]["path"])
    job = StageRun("summarization", source, path, exp, {}, None, None, None)
    inputs = input_identity(job, 7)
    chain = upstream(job, 7, inputs)
    if inputs != deps["inputs"] or deps["upstream"] != [m["sha256"] for m in chain]:
        raise ValueError(f"Stale Stage 7 result: {path}")

    core, joint, rouge = {}, {}, {}
    groups = index_pairs(read_rows(source), exp, chain[-1]["records"])
    for key, orders in groups.items():
        for order, row in orders.items():
            meta = row["sample_metadata"]
            signature = (meta["ordered_article_ids"], meta["language_pair"], meta["shared_context_sha256"],
                         row["shared_reference"]["reference_hash"])
            if signatures.setdefault((key, order), signature) != signature:
                raise ValueError(f"Different sources or frozen references for {key} {order}")
        scores = pair_scores(orders)
        if all(value is not None for value in scores.values()):
            core[key] = scores
        points = joint_points(orders)
        if points:
            joint[key] = [p["joint_conflict_cate"] for p in points]
        for order, tag, side in sides(orders):
            if side["rouge_l_status"] == "valid":
                unit = (*key, order, tag, side["reference_language"], side["reference_hash"])
                rouge[unit] = {name: side[name] for name in ROUGE}
    return exp, manifest["sha256"], {"core_pairs": core, "joint_pairs": joint, "rouge_sides": rouge}


def compare(paths):
    inputs, runs, signatures = [], {}, {}
    modes = set()
    for path in paths:
        exp, checksum, indices = _index(path, signatures)
        model = exp["model_id"]
        if model in runs:
            raise ValueError(f"Duplicate model: {model}")
        modes.add((exp["input_mode"], exp["instruction_mode"]))
        runs[model] = indices
        inputs.append({"path": relative(path), "sha256": checksum, "model_id": model})
    if len(runs) < 2 or len(modes) != 1:
        raise ValueError("Compare at least two different models in one input and instruction mode")
    mode, instruction = modes.pop()
    shared = {unit: sorted(set.intersection(*(set(run[unit]) for run in runs.values())))
              for unit in ("core_pairs", "joint_pairs", "rouge_sides")}
    models = {}
    for model, indices in runs.items():
        scores = {name: mean([indices[unit][k][name] for k in shared[unit]])
                  for unit, names in (("core_pairs", CORE), ("rouge_sides", ROUGE)) for name in names}
        labels = [label for key in shared["joint_pairs"] for label in indices["joint_pairs"][key]]
        models[model] = {
            "own_counts": {unit: len(index) for unit, index in indices.items()},
            "summarization": scores, "summarization_joint": joint_summary(labels),
        }
    return {
        "schema_version": SCHEMA, "task": "summarization", "level": "common", "aggregation": "macro",
        "input_mode": mode, "instruction_mode": instruction, "inputs": inputs,
        "case_taxonomy": CASE_TAXONOMY,
        "aggregation_policy": "Core metrics share complete pairs across all four metrics and all models. "
                              "Joint pools both orders on a separate intersection of resolved pairs. "
                              "ROUGE-L uses common ordered sides with the same reference.",
        "common_counts": {unit: len(keys) for unit, keys in shared.items()},
        "common_event_counts": {unit: len({k[0] for k in keys}) for unit, keys in shared.items()},
        "common_id_sha256": {unit: digest(keys) for unit, keys in shared.items()}, "models": models,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    output = resolve(args.output)
    if output.suffix != ".json" or output.name.endswith(".manifest.json"):
        parser.error("Choose a non-manifest .json output")
    result = compare([resolve(path) for path in args.inputs])
    save_json(output, result)
    print(f"Compared {len(result['models'])} models on {result['common_counts']}, {relative(output)}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"Summarization comparison failed: {exc}") from None
