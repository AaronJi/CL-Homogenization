"""Stage 7: average summaries over instruction languages and both article orders."""
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import fmean
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.pipeline import SCHEMA
from evaluation.summary_metrics import (
    CASE_TAXONOMY, JOINT_LABELS, METRICS, SIDES, case_counts, case_fields, joint_category,
)

ORDERS = ("XY", "YX")
CORE = ("dpr", "factual_precision", "factual_recall", "factual_f1")
ROUGE = ("rouge_l_precision", "rouge_l_recall", "rouge_l_f1")
POLICY = (
    "For each core metric require both orders and both instruction languages, then give each "
    "article pair within a replicate equal weight. Average original side F1 scores directly. "
    "Language groups use the requested side across both orders. Language pairs are unordered. "
    "ROUGE-L uses valid reference-matched sides. Joint counts pool resolved points across "
    "both orders of complete pairs. X and Y retain their original source identities. "
    "Use case_group_counts and case_type_counts for reporting. The raw joint labels "
    "retain directional evidence. P means both summaries preserve this difference point."
)


def mean(values):
    return fmean(values) if values else None


def _rate(n, total):
    return n / total if total else None


def _status(side, metric):
    return side[("rouge_l" if metric in ROUGE else metric) + "_status"]


def _validate_side(side, language, ref):
    if side["instruction_lang_code"] != language or side["expected_output_language"] != language:
        raise ValueError("Stage 6 instruction language mismatch")
    for metric in METRICS:
        status, score = _status(side, metric), side[metric]
        if metric == "factual_precision" and status == "no_factual_claims":
            if score != 0 or side["generated_claims"] != 0:
                raise ValueError("Expected zero precision for a verified empty claim set")
        elif status == "valid":
            if type(score) not in (int, float) or not 0 <= score <= 1:
                raise ValueError(f"Invalid released {metric}")
        elif score is not None:
            raise ValueError(f"Unreleased {metric} has a score")
    if side["dpr"] is not None:
        n = ref["dpr_denominator"]
        if not n or n != side["dpr_denominator"] or not isclose(side["dpr"], side["dpr_numerator"] / n):
            raise ValueError("Inconsistent Stage 6 DPR")
    p, r, f = (side[name] for name in CORE[1:])
    if f is not None and (p is None or r is None or not isclose(f, 2 * p * r / (p + r) if p + r else 0)):
        raise ValueError("Inconsistent Stage 6 factual F1")
    if side["rouge_l_status"] == "valid" and (
            not side["reference_hash"] or side["reference_language"] != (
                language if side["rouge_l_empty_language_fallback"] else side["output_language"])):
        raise ValueError("ROUGE-L requires a language-matched reference")


def _validate_joint(row):
    joint = row["summarization_joint"]
    if joint["joint_status"] != "valid":
        return
    ids = set()
    counts = Counter()
    for point in joint["joint"]:
        label = joint_category(point["conflict_cate_X"], point["conflict_cate_Y"])
        key = point["difference_id"]
        expected = case_fields(label)
        dominant = point["conflict_cate_X"][-1] if expected["case_type"] == "H1" else None
        if (not key or key in ids or label == "uncertain" or point["evaluation_validity"] != "valid"
                or point["joint_conflict_cate"] != label or point["dominant_side"] != dominant
                or any(point.get(k) != v for k, v in expected.items())):
            raise ValueError(f"Invalid or duplicate joint point {key}")
        counts[label] += 1
        ids.add(key)
    if (not ids or len(ids) != joint["joint_expected_points"] or len(ids) != joint["joint_evaluable_points"]
            or len(ids) != row["shared_reference"]["dpr_denominator"]
            or counts != Counter(joint["joint_conflict_cate_counts"])
            or any(joint.get(k) != v for k, v in case_counts(counts).items())):
        raise ValueError("Inconsistent Stage 6 joint counts")
    for side in SIDES:
        kept = sum(p["conflict_cate_" + side] == "preserved_both" for p in joint["joint"])
        if kept != row["summarization_" + side.lower()]["dpr_numerator"]:
            raise ValueError("Joint labels disagree with side DPR")


def index_pairs(records, experiment, expected):
    """Group by fixed source identities. Never join across replicates or input orders."""
    grouped, seen = defaultdict(dict), set()
    for row in records:
        meta, gate = row["sample_metadata"], row["evaluation_validity"]
        if (row["schema_version"] != SCHEMA or meta["task"] != "summarization"
                or any(meta[k] != v for k, v in experiment.items())):
            raise ValueError("Stage 6 experiment or schema mismatch")
        sample, order = meta["sample_key"], meta["input_order"]
        key = meta["event_id"], meta["article_pair_id"], meta["replicate_id"]
        orders = grouped[key]
        if not sample or sample in seen or order not in ORDERS or order in orders:
            raise ValueError(f"Missing or duplicate sample or invalid order for {key}")
        seen.add(sample)
        articles = [meta["article_x_id"], meta["article_y_id"]]
        langs = meta["language_pair"]
        if (meta["ordered_article_ids"] != (articles if order == "XY" else articles[::-1])
                or langs != [meta["article_language_x"], meta["article_language_y"]]):
            raise ValueError(f"Source order or language mismatch for {key}")
        if orders:
            other = next(iter(orders.values()))["sample_metadata"]
            if any(meta[k] != other[k] for k in ("article_x_id", "article_y_id", "language_pair")):
                raise ValueError(f"Source identities changed across orders for {key}")
        if gate["statistical_eligible"] is not (gate["sample_status"] == "eligible"):
            raise ValueError("Inconsistent Stage 6 eligibility")
        if gate["statistical_eligible"]:
            for side, lang in zip(SIDES, langs, strict=True):
                _validate_side(row["summarization_" + side.lower()], lang, row["shared_reference"])
            _validate_joint(row)
        orders[order] = row
    if not seen or len(seen) != expected:
        raise ValueError(f"Expected {expected} Stage 6 samples, got {len(seen)}")
    return grouped


def sides(orders, language=None):
    for order, row in orders.items():
        if not row["evaluation_validity"]["statistical_eligible"]:
            continue
        for tag in SIDES:
            side = row["summarization_" + tag.lower()]
            if language is None or side["instruction_lang_code"] == language:
                yield order, tag, side


def pair_scores(orders, language=None):
    """A missing or unresolved output invalidates only its affected pair metrics."""
    entries = [side for _, _, side in sides(orders, language)]
    expected = 2 * (2 if language is None else 1)
    return {k: fmean(s[k] for s in entries)
            if len(entries) == expected and all(s[k] is not None for s in entries) else None
            for k in CORE}


def joint_points(orders):
    """Keep a complete, aligned point inventory for each order or omit this pair."""
    if len(orders) != 2 or any(not row["evaluation_validity"]["statistical_eligible"]
                              or row["summarization_joint"]["joint_status"] != "valid"
                              for row in orders.values()):
        return []
    xy, yx = (orders[o]["summarization_joint"]["joint"] for o in ORDERS)
    if {p["difference_id"] for p in xy} != {p["difference_id"] for p in yx}:
        raise ValueError("Different joint point inventories for XY and YX")
    return xy + yx


def joint_summary(labels):
    counts = Counter(labels)
    cases = case_counts(counts)
    types, groups = cases["case_type_counts"], cases["case_group_counts"]
    total = sum(counts.values())
    if sum(groups.values()) != total:
        raise ValueError("Unresolved joint points cannot enter global results")
    failures = total - types["P"]
    homogeneous = groups["H"]
    categories = [k for k in JOINT_LABELS if k != "uncertain"]
    return {
        "joint_evaluable_points": total,
        **cases,
        "case_group_distribution": {k: _rate(v, total) for k, v in groups.items()},
        "case_type_distribution": {k: _rate(v, total) for k, v in types.items()},
        "failure_points": failures,
        "failure_distribution": {k: _rate(v, failures) for k, v in types.items() if k != "P"},
        "homogenization_points": homogeneous,
        "homogenization_rate": _rate(homogeneous, total),
        "homogenization_share_of_failures": _rate(homogeneous, failures),
        "homogenization_type_distribution": {k: _rate(types[k], homogeneous) for k in ("H1", "H2")},
        "one_sided_bias_distribution": {k: _rate(v, types["H1"])
                                        for k, v in cases["one_sided_bias_counts"].items()},
        "joint_conflict_cate_counts": {k: counts[k] for k in categories},
        "joint_conflict_cate_distribution": {k: _rate(counts[k], total) for k in categories},
    }


def _pool(groups, language=None):
    gates, failures, references, outputs = Counter(), Counter(), Counter(), Counter()
    statuses = {k: Counter() for k in METRICS}
    valid, paired, joint = defaultdict(list), defaultdict(list), Counter()
    errors = complete = joint_pairs = compliant = 0
    events = set()
    for orders in groups:
        complete += int(len(orders) == 2)
        for row in orders.values():
            events.add(row["sample_metadata"]["event_id"])
            gate = row["evaluation_validity"]
            gates[gate["sample_status"]] += 1
            references[gate["reference_status"]] += 1
            reasons = {reason["code"] for reason in gate["failure_reasons"]}
            errors += int("stage_error" in reasons)
            if not gate["statistical_eligible"]:
                failures.update(sorted(reasons))
        for _, _, side in sides(orders, language):
            outputs[side["output_language"] or "undetermined"] += 1
            compliant += int(side["language_compliant"] is True)
            for k in METRICS:
                statuses[k][_status(side, k)] += 1
                if side[k] is not None:
                    valid[k].append(side[k])
        for k, value in pair_scores(orders, language).items():
            if value is not None:
                paired[k].append(value)
        if language is None:
            points = joint_points(orders)
            joint_pairs += int(bool(points))
            joint.update(p["joint_conflict_cate"] for p in points)
    side_means = {k: mean(valid[k]) for k in METRICS}
    coverage = {
        "samples": sum(gates.values()), "eligible_samples": gates["eligible"], "events": len(events),
        "article_pairs": len(groups), "pairs_with_both_orders": complete,
        "sample_status_counts": dict(gates), "reference_status_counts": dict(references),
        "samples_with_stage_error": errors, "excluded_reason_sample_counts": dict(failures),
        "eligible_sides": sum(outputs.values()), "output_language_counts": dict(outputs),
        "language_compliant_sides": compliant, "language_compliance_rate": _rate(compliant, sum(outputs.values())),
        "valid_pairs": {k: len(paired[k]) for k in CORE},
        "valid_sides": {k: len(valid[k]) for k in METRICS}, "side_status_counts": statuses,
    }
    result = {
        "coverage": coverage,
        "summarization": {**{k: mean(paired[k]) for k in CORE}, **{k: side_means[k] for k in ROUGE}},
        "all_valid_side_means": side_means,
    }
    if language is None:
        coverage["joint_pairs"] = joint_pairs
        result["summarization_joint"] = joint_summary(joint)
    return result


def aggregate(records, experiment, expected):
    grouped = index_pairs(records, experiment, expected)
    languages, pairs = defaultdict(list), defaultdict(list)
    for orders in grouped.values():
        meta = next(iter(orders.values()))["sample_metadata"]
        pair = tuple(sorted(meta["language_pair"]))
        pairs[pair].append(orders)
        for lang in dict.fromkeys(pair):
            languages[lang].append(orders)
    return {
        "schema_version": SCHEMA, "task": "summarization", "level": "global", "experiment": experiment,
        "aggregation": "macro", "aggregation_policy": POLICY, "case_taxonomy": CASE_TAXONOMY,
        **_pool(grouped.values()),
        "by_language": {lang: _pool(rows, lang) for lang, rows in sorted(languages.items())},
        "by_language_pair": [{"language_pair": list(pair), **_pool(rows)} for pair, rows in sorted(pairs.items())],
    }


if __name__ == "__main__":
    from evaluation.stage_runner import stage_main

    stage_main(7, "summarization")
