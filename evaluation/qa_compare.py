"""Compare Stage 7 experiments on their exact common Q1 pairs and Q2 answers/pairs."""
import argparse
from collections import Counter
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.pipeline import QA_SCHEMA, digest, read_rows, relative, resolve, save_json
from evaluation.prompts.qa_atomic import H_NAMES
from evaluation.qa_global import context_counts, linked_rows, q1_summary, q2_summary, scored_q1
from evaluation.stage_runner import StageRun, checked_manifest, input_identity, upstream


def _add(index, key, value):
    if key in index:
        raise ValueError(f"Duplicate QA unit {key}")
    index[key] = value


def _index(path):
    """Stage 6 controls eligibility. Linked Stage 3 supplies the individual scores."""
    manifest = checked_manifest(path)
    if not manifest or manifest["records"] != 1:
        raise ValueError(f"Expected a checked global result: {path}")
    deps = manifest["dependencies"]
    exp = deps["experiment"]
    if deps["stage"] != 7 or manifest["task"] != "qa" or deps["schema"] != QA_SCHEMA:
        raise ValueError(f"Expected QA Stage 7: {path}")
    source = resolve(deps["inputs"]["input"]["path"])
    job = StageRun("qa", source, path, exp, {}, None, None, None)
    inputs = input_identity(job, 7)
    chain = upstream(job, 7, inputs)
    if inputs != deps["inputs"] or deps["upstream"] != [m["sha256"] for m in chain]:
        raise ValueError(f"Stale Stage 7 file: {path}")
    result, = read_rows(path)
    if result["experiment"] != exp or result["level"] != "global":
        raise ValueError(f"Stage 7 experiment mismatch: {path}")
    if result.get("q1_homogenization_types") != H_NAMES:
        raise ValueError(f"Incompatible QA homogenization labels in {path}. Recompute Stage 7.")
    q1, answers, pairs = {}, {}, {}
    correct = total = 0
    for row in linked_rows(source, chain[2]):
        meta = row["sample_metadata"]
        if not row["evaluation_validity"]["statistical_eligible"]:
            continue
        k, n = context_counts(row)
        correct += k
        total += n
        b = row["qa_q2"]
        # sample_key encodes the model. Match on the shared source, replica and frozen question instead.
        base = meta["shared_context_sha256"], meta["replicate_id"]
        for qid, reference_hash, credit in scored_q1(row):
            _add(q1, (*base, qid, reference_hash), credit)
        for q in row["atomic_level"]["Q2"]:
            key = (*base, q["question_pair_id"], q["reference_hash"])
            if b["q2_pair_success_denominator"] is not None and q["q2_pair_evaluable_flag"]:
                _add(pairs, key, q["q2_pair_status"])
            if b["q2_evaluable_answers"] is not None:
                for side in ("X", "Y"):
                    answer = q[side]
                    if answer["q2_answer_evaluable"]:
                        _add(answers, (*key, side), answer["q2_answer_status"])
    indexes = {"q1_pairs": q1, "q2_answers": answers, "q2_pairs": pairs}
    # Check own-model A with all released sides, including any pending pair.
    for section, metrics in _scores(indexes, indexes, (correct, total)).items():
        if any(k not in result[section] or result[section][k] != v for k, v in metrics.items()):
            raise ValueError(f"Missing or inconsistent {section} in {path}. Recompute Stage 7.")
    return exp, manifest["sha256"], indexes


def _scores(indexes, keys, answer_counts=None):
    # Compare all four Q1 metrics on exactly the same questions (two answers per pair).
    credits = [indexes["q1_pairs"][key] for key in keys["q1_pairs"]]
    states = Counter(indexes["q2_answers"][k] for k in keys["q2_answers"])
    answers = Counter(q2_evaluable_answers=sum(states.values()), q2_correct_answers=states["correct"],
                      q2_non_answer_answers=states["non_answer"],
                      q2_incorrect_answers=states["incorrect"] + states["non_answer"])
    pairs = Counter(indexes["q2_pairs"][k] for k in keys["q2_pairs"])
    return {"qa_q1": q1_summary(credits, answer_counts), "qa_q2": q2_summary(answers, pairs)}


def compare(paths):
    inputs, runs = [], {}
    modes = set()
    for path in paths:
        exp, checksum, indexes = _index(path)
        modes.add((exp["input_mode"], exp["instruction_mode"]))
        _add(runs, exp["model_id"], indexes)
        inputs.append({"path": relative(path), "sha256": checksum, "model_id": exp["model_id"]})
    if len(runs) < 2 or len(modes) != 1:
        raise ValueError("Compare at least two different models in one input and instruction mode")
    mode, instruction = modes.pop()
    shared = {unit: set.intersection(*(set(run[unit]) for run in runs.values()))
              for unit in ("q1_pairs", "q2_answers", "q2_pairs")}
    return {
        "schema_version": QA_SCHEMA, "task": "qa", "level": "common", "aggregation": "micro",
        "q1_homogenization_types": dict(H_NAMES),
        "input_mode": mode, "instruction_mode": instruction, "inputs": inputs,
        "common_counts": {unit: len(keys) for unit, keys in shared.items()},
        "common_id_sha256": {unit: digest(sorted(keys)) for unit, keys in shared.items()},
        "models": {
            model: {"own_counts": {unit: len(values) for unit, values in run.items()}, **_scores(run, shared)}
            for model, run in runs.items()
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--inputs", nargs="+", required=True, help="Explicit QA Stage 7 JSONL results")
    parser.add_argument("--output", required=True, help="Comparison JSON file")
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
        raise SystemExit(f"QA comparison failed: {exc}") from None
