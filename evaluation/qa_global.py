"""QA Stage 7. Pool released Stage 6 counts and linked Stage 3 judgments.

One JSONL record per experiment. In by_language, Q1 pairs include both languages
once each, whereas Q1 and Q2 answer accuracies use only the query side.
In by_language_pair each pair occurs once, independent of source order.
"""
from collections import Counter, defaultdict
from math import fsum
from pathlib import Path
import sys
from typing import NamedTuple

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.pipeline import QA_SCHEMA, read_rows, resolve
from evaluation.prompts.qa_atomic import H_NAMES
from evaluation.qa_metrics import (
    DIRECTIONS, H_TYPES, Q1_TYPES, Q2_COUNTS, Q2_RESOLVED, SIDES, _distribution, _ratio,
)


def _count(value, field):
    if type(value) is not int or value < 0:
        raise ValueError(f"Expected a nonnegative count for {field}")
    return value


def linked_rows(source, atomic_manifest):
    """Read the two verified files in lockstep, without following paths supplied by rows."""
    taxonomy = atomic_manifest.get("reannotation", {}).get("taxonomy_version", atomic_manifest.get("template_version"))
    if taxonomy in ("qa-atomic-v1", "qa-atomic-v2"):
        raise ValueError("Legacy QA H2-H4 labels. Migrate Stage 3 and rebuild Stages 4-6 before aggregation.")
    path = resolve(atomic_manifest["path"])
    for row, atomic in zip(read_rows(source), read_rows(path), strict=True):
        meta = row["sample_metadata"]
        link = row["atomic_artifact_ref"]
        if (meta != atomic["sample_metadata"] or atomic["schema_version"] != QA_SCHEMA
                or link["sample_key"] != meta["sample_key"] or resolve(link["path"]) != path
                or link["sha256"] != atomic_manifest["sha256"]):
            raise ValueError(f"Stage 6 and Stage 3 do not match for {meta['sample_key']}")
        yield {**row, "atomic_level": atomic["atomic_level"]}


class Q1Credit(NamedTuple):
    label: str
    dominant_side: str | None
    correct_answers: int
    partial: float
    graded: float


def _point_credit(answer):
    """A factual failure gives the side zero. Only confirmed passes earn coverage."""
    if answer["factual_support"] != "pass":
        return 0.0
    points = answer["key_points_covered"]
    if not points or any(p["status"] not in ("pass", "fail", "uncertain") for p in points):
        raise ValueError("Missing or invalid Q1 required-point judgments")
    return sum(p["status"] == "pass" for p in points) / len(points)


def pair_credit(q):
    """A counts independent correct answers. B and C also require aligned contexts."""
    label = q["q1_failure_type"]
    values = [q[s]["context_correct"] for s in SIDES]
    if (q["reference_status"] != "valid" or q["evaluation_status"] != "resolved"
            or label not in Q1_TYPES or any(type(v) is not int or v not in (0, 1) for v in values)):
        raise ValueError(f"Invalid scored Q1 pair {q['question_pair_id']}")
    correct = sum(values)
    partial = graded = 0.0
    if label == "P":
        if correct != 2 or q["pair_differentiation"] != "pass":
            raise ValueError(f"Invalid P judgment for {q['question_pair_id']}")
        partial = graded = 1.0
    elif label in ("E1", "E2") and all(
            q[s]["response_status"] == "answered" and q[s]["context_fit"] == "pass"
            and q[s]["answer_focus"] in (s, "both_prioritized_for_current") for s in SIDES):
        partial = 0.5 if correct == 1 else 0.0
        graded = sum(_point_credit(q[s]) for s in SIDES) / 2
    return Q1Credit(label, q["dominant_side"], correct, partial, graded)


def scored_q1(row):
    """Bind each released pair ID and reference to the same score in both exports."""
    a = row["qa_q1"]
    if not row["evaluation_validity"]["statistical_eligible"] or a["q1_evaluable_pairs"] is None:
        return []
    entries = [(q["question_pair_id"], q["reference_hash"], pair_credit(q))
               for q in row["atomic_level"]["Q1"] if q["evaluation_status"] == "resolved"]
    ids = [qid for qid, _, _ in entries]
    labels = Counter(score.label for _, _, score in entries)
    bias = Counter(score.dominant_side for _, _, score in entries if score.label == "H1")
    if (len(set(ids)) != len(ids) or len(ids) != a["q1_evaluable_pairs"]
            or Counter(ids) != Counter(a["pair_ids_by_status"]["resolved"])
            or labels != Counter(a["q1_failure_type_counts"]) or bias != Counter(a["one_sided_bias_counts"])):
        raise ValueError(f"Stage 3 and Stage 6 Q1 results disagree for {row['sample_metadata']['sample_key']}")
    return entries


def context_counts(row, language=None):
    """Answers can be released even when the pair's differentiation remains pending."""
    correct = total = 0
    if row["evaluation_validity"]["statistical_eligible"]:
        for s in SIDES:
            side = row["side_level"][s]
            if language is not None and side["query_language"] != language:
                continue
            prefix = s.lower() + "_context_"
            q = side["qa_q1"]
            if q[prefix + "evaluable"] is not None:
                n = _count(q[prefix + "evaluable"], prefix)
                k = _count(q[prefix + "correct"], prefix)
                if k > n:
                    raise ValueError("Q1 context successes exceed evaluable answers")
                correct += k
                total += n
    return correct, total


def q1_summary(credits, answer_counts=None):
    """Use both sides of each common pair unless independent sample counts are supplied."""
    labels = Counter(v.label for v in credits)
    bias = Counter(v.dominant_side for v in credits if v.label == "H1")
    counts = {k: labels[k] for k in Q1_TYPES}
    directions = {k: bias[k] for k in DIRECTIONS}
    groups = {g: sum(v for k, v in counts.items() if k.startswith(g)) for g in "PHDE"}
    n = sum(groups.values())
    if sum(directions.values()) != counts["H1"]:
        raise ValueError("H1 directions do not sum to H1")
    if answer_counts is None:
        answer_counts = sum(v.correct_answers for v in credits), 2 * n
    correct, total = answer_counts
    partial = fsum(v.partial for v in credits)
    graded = fsum(v.graded for v in credits)
    return dict(
        q1_evaluable_pairs=n, q1_success_pairs=counts["P"],
        q1_paired_accuracy=_ratio(counts["P"], n),
        q1_correct_answers=correct, q1_evaluable_answers=total,
        q1_answer_accuracy=_ratio(correct, total),
        q1_partial_credit_sum=partial, q1_partial_credit_score=_ratio(partial, n),
        q1_graded_score_sum=graded, q1_graded_score=_ratio(graded, n),
        q1_failure_type_counts=counts,
        q1_group_counts=groups, q1_group_distribution=_distribution(groups),
        q1_failure_distribution=_distribution({k: v for k, v in counts.items() if k != "P"}),
        homogenization_failure_rate=_ratio(groups["H"], n),
        non_homogenization_failure_rate=_ratio(groups["D"], n),
        general_qa_failure_rate=_ratio(groups["E"], n),
        homogenization_type_distribution=_distribution({k: counts[k] for k in H_TYPES}),
        one_sided_bias_counts=directions, one_sided_bias_distribution=_distribution(directions),
    )


def q2_summary(answers, outcomes=None):
    """Answer accuracy and pair success can have different eligibility sets."""
    result = {k: answers[k] for k in Q2_COUNTS}
    total, correct = result["q2_evaluable_answers"], result["q2_correct_answers"]
    if correct + result["q2_incorrect_answers"] != total or result["q2_non_answer_answers"] > total - correct:
        raise ValueError("Inconsistent Q2 answer counts")
    result["q2_accuracy"] = _ratio(correct, total)
    if outcomes is not None:
        counts = {k: outcomes[k] for k in Q2_RESOLVED}
        n = sum(counts.values())
        success = counts["both_correct_consistent"]
        result.update(q2_pair_status_counts=counts, q2_pair_status_distribution=_distribution(counts),
                      q2_pair_success_numerator=success, q2_pair_success_denominator=n,
                      q2_pair_success=_ratio(success, n))
    return result


def _categories(values, keys, expected, field):
    if set(values) != set(keys) or sum(_count(v, field) for v in values.values()) != _count(expected, field):
        raise ValueError(f"Inconsistent {field} counts")
    return values


def _answers(data):
    counts = Counter()
    if data["q2_evaluable_answers"] is not None:
        counts.update({k: _count(data[k], k) for k in Q2_COUNTS})
        q2_summary(counts)
    return counts


def _validate(row, experiment):
    meta = row["sample_metadata"]
    if (row["schema_version"] != QA_SCHEMA or meta["task"] != "qa"
            or any(meta[k] != v for k, v in experiment.items())):
        raise ValueError("Stage 6 experiment or schema mismatch")
    if meta["language_pair"] != [row["side_level"][s]["query_language"] for s in SIDES]:
        raise ValueError("Stage 6 language mismatch")
    validity = row["evaluation_validity"]
    if validity["statistical_eligible"] is not (validity["sample_status"] == "eligible"):
        raise ValueError("Inconsistent sample eligibility")
    if not validity["statistical_eligible"]:
        return
    a, b = row["qa_q1"], row["qa_q2"]
    if a["q1_evaluable_pairs"] is not None:
        labels = _categories(a["q1_failure_type_counts"], Q1_TYPES, a["q1_evaluable_pairs"], "Q1")
        _categories(a["one_sided_bias_counts"], DIRECTIONS, labels["H1"], "H1")
        if a["q1_success_pairs"] != labels["P"]:
            raise ValueError("Inconsistent Q1 success count")
    if b["q2_pair_success_denominator"] is not None:
        pairs = _categories(b["q2_pair_status_counts"], Q2_RESOLVED, b["q2_pair_success_denominator"], "Q2")
        if pairs["both_correct_consistent"] != b["q2_pair_success_numerator"]:
            raise ValueError("Inconsistent Q2 pair successes")
    if b["q2_evaluable_answers"] is not None:
        side_counts = sum((_answers(row["side_level"][s]["qa_q2"]) for s in SIDES), Counter())
        if side_counts != _answers(b):
            raise ValueError("Q2 side counts do not match the pooled sample")


def _coverage(data, counters, suffix):
    # Include expected/invalid/uncertain coverage even for samples outside scoring.
    for key, value in data.items():
        if key.endswith(suffix) and key not in (*Q2_COUNTS, "q1_evaluable_pairs", "q1_success_pairs"):
            counters[key] += _count(value, key)


def _pool(rows, language=None):
    credits, answers, pairs = [], Counter(), Counter()
    a_cov, b_cov, gates, failures = Counter(), Counter(), Counter(), Counter()
    context_correct = context_total = stage_errors = 0
    for row in rows:
        validity = row["evaluation_validity"]
        gates[validity["sample_status"]] += 1
        reasons = {r["code"] for r in validity["failure_reasons"]}
        stage_errors += int("stage_error" in reasons)
        if not validity["statistical_eligible"]:
            failures.update(sorted(reasons))
        a, b = row["qa_q1"], row["qa_q2"]
        _coverage(a, a_cov, "_pairs")
        sides = [side for side in row["side_level"].values()
                 if language is None or side["query_language"] == language]
        if language is None:
            _coverage(b, b_cov, "_pairs")
            _coverage(b, b_cov, "_answers")
        else:
            for side in sides:
                _coverage(side["qa_q2"], b_cov, "_answers")
        if not validity["statistical_eligible"]:
            continue
        # Stage 6 suppresses unreleased counters with null. Never use diagnostic_only.
        credits.extend(row["q1_credits"])
        correct, total = context_counts(row, language)
        context_correct += correct
        context_total += total
        if language is None and b["q2_pair_success_denominator"] is not None:
            pairs.update(b["q2_pair_status_counts"])
        for side in sides:
            if b["q2_evaluable_answers"] is not None:
                answers.update(_answers(side["qa_q2"]))
    q1 = {**a_cov, **q1_summary(credits, (context_correct, context_total))}
    q2 = {**b_cov, **q2_summary(answers, pairs if language is None else None)}
    return {
        "coverage": {"samples": len(rows), "eligible_samples": gates["eligible"],
                     "sample_status_counts": dict(gates), "excluded_reason_sample_counts": dict(failures),
                     "samples_with_stage_error": stage_errors},
        "qa_q1": q1, "qa_q2": q2,
        "context_correct": context_correct, "context_evaluable": context_total,
        "context_fit_rate": _ratio(context_correct, context_total),
    }


def aggregate(records, experiment, expected):
    """Consume Stage 6 rows joined with their atomic judgments by linked_rows."""
    rows, seen = [], set()
    languages, pairs = defaultdict(list), defaultdict(list)
    for row in records:
        _validate(row, experiment)
        meta = row["sample_metadata"]
        key = meta["sample_key"]
        if not key or key in seen:
            raise ValueError(f"Missing or duplicate sample key {key}")
        seen.add(key)
        # The global and language summaries only need compact per-pair contributions.
        credits = [v for _, _, v in scored_q1(row)]
        row = {**row, "q1_credits": credits}
        row.pop("atomic_level", None)
        rows.append(row)
        pair = tuple(sorted(meta["language_pair"]))
        pairs[pair].append(row)
        for lang in dict.fromkeys(pair):
            languages[lang].append(row)
    if not rows or len(rows) != expected:
        raise ValueError(f"Expected {expected} Stage 6 samples, got {len(rows)}")
    return {
        "schema_version": QA_SCHEMA, "task": "qa", "level": "global", "experiment": experiment,
        "aggregation": "micro", "q1_homogenization_types": dict(H_NAMES), **_pool(rows),
        "by_language": {lang: _pool(group, lang) for lang, group in sorted(languages.items())},
        "by_language_pair": [{"language_pair": list(pair), **_pool(group)}
                             for pair, group in sorted(pairs.items())],
    }


if __name__ == "__main__":
    from evaluation.stage_runner import stage_main

    stage_main(7, "qa")
