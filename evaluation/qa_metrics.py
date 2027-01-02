"""QA side statistics, sample statistics and export checks (plan v2, Q.6–Q.8)."""

from collections import Counter
import json

from evaluation.prompts.qa_atomic import H_NAMES
from evaluation.qa_judgments import insufficient_answers


SIDES = ("X", "Y")
SETTINGS = {"Q1": "A", "Q2": "B"}
H_TYPES = tuple(H_NAMES)
E_TYPES = ("E1", "E2", "E3")
Q1_TYPES = ("P", *H_TYPES, "D1", "D2", "D3", *E_TYPES)
DIRECTIONS = (*SIDES, "undetermined")
CONTRADICTION = "both_correct_inconsistent_needs_review"
Q2_RESOLVED = {
    "both_correct_consistent": (1, 1),
    "x_correct_y_wrong": (1, 0),
    "x_wrong_y_correct": (0, 1),
    "both_wrong_consistent": (0, 0),
    "both_wrong_inconsistent": (0, 0),
    "both_wrong_consistency_uncertain": (0, 0),
    "non_answer": None,
}
EXCLUSIONS = ("technical_missing", "model_refusal")
PENDING = ("uncertain", "pending_reference")
STATES = ("resolved", *PENDING, "invalid_reference", "missing_reference", "invalid_pair",
          *EXCLUSIONS, "stage_error", "skipped_excluded")
Q1_SCORES = ("q1_paired_accuracy", "homogenization_failure_rate",
             "non_homogenization_failure_rate", "general_qa_failure_rate",
             "homogenization_type_distribution", "one_sided_bias_distribution")
Q2_COUNTS = ("q2_correct_answers", "q2_evaluable_answers", "q2_incorrect_answers",
             "q2_non_answer_answers")


def _index(items):
    result = {}
    for row in items:
        qid = row["question_pair_id"]
        if not isinstance(qid, str) or not qid.strip() or qid in result or qid != row["qa_id"]:
            raise ValueError(f"Missing, inconsistent or duplicate question ID {qid!r}")
        if row["type"] not in SETTINGS or row["setting"] != SETTINGS[row["type"]]:
            raise ValueError(f"Invalid question type or setting for {qid}")
        result[qid] = row
    return result


def _score(item, kind):
    return item["context_correct" if kind == "Q1" else "q2_answer_correct"]


def _check_binary(value, field):
    if value is not None and (type(value) is not int or value not in (0, 1)):
        raise ValueError(f"Expected 0, 1 or null for {field}")


def _check_pair(row):
    """Verify the unique paired label and its contribution against both side judgments."""
    kind, qid = row["type"], row["question_pair_id"]
    values = tuple(_score(row[s], kind) for s in SIDES)
    resolved = row["evaluation_status"] == "resolved"
    if resolved and (row["reference_status"] != "valid" or None in values):
        raise ValueError(f"Invalid denominator contribution from {qid}")
    if kind == "Q1":
        label, flag = row["q1_failure_type"], row["q1_pair_success"]
        _check_binary(flag, qid)
        if not resolved:
            if label is not None or flag is not None:
                raise ValueError(f"Scored unresolved Q1 pair {qid}")
            return
        if label not in Q1_TYPES or flag != int(label == "P"):
            raise ValueError(f"Invalid Q1 label or success for {qid}")
        if label == "P" and (values != (1, 1) or row["pair_differentiation"] != "pass"):
            raise ValueError(f"Unjustified Q1 success for {qid}")
        if label == "H1" and row["dominant_side"] not in DIRECTIONS:
            raise ValueError(f"Invalid H1 direction for {qid}")
        if label == "E2" and not insufficient_answers(row):
            raise ValueError(f"Unjustified Q1 insufficient answer for {qid}")
        if label == "E3" and not any(row[s]["response_status"] == "non_answer" for s in SIDES):
            raise ValueError(f"Unjustified Q1 non-answer for {qid}")
        return

    label, flag = row["q2_pair_status"], row["q2_pair_success_flag"]
    _check_binary(flag, qid)
    if row["q2_pair_evaluable_flag"] is not resolved or (flag is not None) != resolved:
        raise ValueError(f"Inconsistent Q2 eligibility for {qid}")
    if not resolved:
        if label not in (row["evaluation_status"], CONTRADICTION):
            raise ValueError(f"Unexpected pending Q2 label for {qid}")
        if label == CONTRADICTION and (values != (None, None) or row["q2_semantic_consistency"] != "inconsistent"):
            raise ValueError(f"Unresolved Q2 scores for {qid}")
        return
    if label not in Q2_RESOLVED or flag != int(label == "both_correct_consistent"):
        raise ValueError(f"Invalid Q2 label or success for {qid}")
    if (label == "non_answer") != any(row[s]["q2_answer_status"] == "non_answer" for s in SIDES):
        raise ValueError(f"Inconsistent Q2 non-answer for {qid}")
    if label != "non_answer" and Q2_RESOLVED[label] != values:
        raise ValueError(f"Q2 side scores do not support {label} for {qid}")
    if label in ("both_correct_consistent", "both_wrong_consistent", "both_wrong_inconsistent"):
        if row["q2_semantic_consistency"] != label.rsplit("_", 1)[1]:
            raise ValueError(f"Q2 consistency mismatch for {qid}")


def _check_inputs(record):
    validity = record["evaluation_validity"]
    eligible, gate = validity["statistical_eligible"], validity["sample_status"]
    if gate not in ("eligible", "excluded", "invalid", "pending") or eligible is not (gate == "eligible"):
        raise ValueError("Inconsistent QA sample eligibility")
    if not eligible and not validity["failure_reasons"]:
        raise ValueError("Missing QA sample failure reason")
    raw = _index(record["output_pair"]["qa_pairs"])
    refs = _index(record["shared_reference"]["qa_reference_pairs"])
    atomic = record["atomic_level"]
    judgments = _index(atomic["Q1"] + atomic["Q2"])
    if raw.keys() != refs.keys() or raw.keys() != judgments.keys():
        raise ValueError("QA output, frozen reference and atomic question IDs differ")
    for kind in SETTINGS:
        ids = [v["question_pair_id"] for v in atomic[kind]]
        expected = record["output_pair"]["expected_question_ids"][kind]
        if len(ids) != len(expected) or set(ids) != set(expected):
            raise ValueError(f"Missing or extra {kind} question IDs")
        for qid in ids:
            row, pair, ref = judgments[qid], raw[qid], refs[qid]
            if any(item["type"] != kind for item in (row, pair, ref)):
                raise ValueError(f"Inconsistent question type for {qid}")
            if (row["reference_status"] != ref["reference_status"]
                    or row["reference_hash"] != ref["reference_hash"]):
                raise ValueError(f"Reference drift for {qid}")
            valid = ref["reference_status"] == "valid"
            if pair["pair_status"] == "invalid_pair" and eligible:
                raise ValueError(f"Invalid evidence in eligible sample for {qid}")
            for i, side in enumerate(SIDES):
                item, source = row[side], pair[side]
                value = _score(item, kind)
                _check_binary(value, qid)
                if source["lang"] != record["sample_metadata"]["language_pair"][i]:
                    raise ValueError(f"Wrong source side for {qid} {side}")
                excluded = item["response_status"] in EXCLUSIONS or source["output_status"] in EXCLUSIONS
                if valid and eligible and (excluded or not isinstance(source["output"], str)):
                    raise ValueError(f"Required output absent or refused for {qid} {side}")
                if value is not None and (not valid or excluded or not isinstance(source["output"], str)
                                          or item["response_status"] not in ("answered", "non_answer")):
                    raise ValueError(f"Scored unobserved or invalid answer for {qid} {side}")
                if kind == "Q2":
                    expected = {"correct": 1, "incorrect": 0, "non_answer": 0}.get(item["q2_answer_status"])
                    if item["q2_answer_evaluable"] is not (value is not None) or value != expected:
                        raise ValueError(f"Inconsistent Q2 correctness for {qid} {side}")
            _check_pair(row)


def _state(row, side):
    ref = row["reference_status"]
    if ref != "valid":
        return "pending_reference" if ref == "needs_review" else ref
    status = row["evaluation_status"]
    if side is None or status == "invalid_pair":
        return "uncertain" if status == "needs_review" else status
    item = row[side]
    if _score(item, row["type"]) is not None:
        return "resolved"
    if item["response_status"] in EXCLUSIONS:
        return item["response_status"]
    if item["evaluation_status"] in ("stage_error", "skipped_excluded"):
        return item["evaluation_status"]
    return "uncertain"


def _coverage(rows, prefix, suffix, side=None):
    """Each expected ID has one final state. Pending reference IDs also count as uncertain."""
    ids = {name: [] for name in STATES}
    for row in rows:
        state = _state(row, side)
        if state not in ids:
            raise ValueError(f"Unknown QA evaluation status {state}")
        ids[state].append(row["question_pair_id"])
    counts = {state: len(qids) for state, qids in ids.items()}
    counts["uncertain"] += counts["pending_reference"]
    counts["expected"] = len(rows)
    counts["valid_reference"] = sum(row["reference_status"] == "valid" for row in rows)
    coverage = {prefix + key + suffix: n for key, n in counts.items() if key != "resolved"}
    coverage["pair_ids_by_status" if side is None else "answer_ids_by_status"] = ids
    if counts["missing_reference"] or counts["stage_error"]:
        status = "missing_reference" if counts["missing_reference"] else "stage_error"
    elif counts["uncertain"]:
        status = "partial" if counts["resolved"] else "pending"
    elif counts["resolved"]:
        status = "valid"
    else:
        status = "no_valid_questions"
    return coverage, status


def _ratio(n, total):
    return n / total if total else None


def _side(rows, kind, side, contradiction):
    prefix = side.lower() + "_context_" if kind == "Q1" else "q2_"
    result, status = _coverage(rows, prefix, "" if kind == "Q1" else "_answers", side)
    resolved = [r[side] for r in rows if _state(r, side) == "resolved"]
    n = len(resolved)
    correct = sum(_score(item, kind) for item in resolved)
    if kind == "Q1":
        keys = tuple(prefix + k for k in ("correct", "evaluable", "fit_rate"))
        result.update(zip(keys, (correct, n, _ratio(correct, n))))
    else:
        keys = (*Q2_COUNTS, "q2_accuracy")
        result.update(q2_correct_answers=correct, q2_evaluable_answers=n,
                      q2_accuracy=_ratio(correct, n), q2_incorrect_answers=n - correct,
                      q2_non_answer_answers=sum(item["q2_answer_status"] == "non_answer" for item in resolved))
        if contradiction:
            status = "pending"
    result["metric_status"] = status
    return result, keys


def _release(values, score_keys, status, gate, diagnostic, key):
    """Block formal scores while retaining coverage and any usable diagnostic counts."""
    blocked = gate != "eligible" or status in ("pending", "stage_error", "missing_reference")
    if blocked:
        diagnostic[key] = values
        values = {**values, **dict.fromkeys(score_keys)}
        status = gate if gate != "eligible" else status
    return dict(values, metric_status=status)


def side_level(record):
    """Stage 4. Preserve the per-question language outcome and count each side independently."""
    _check_inputs(record)
    validity = dict(record["evaluation_validity"])
    atomic = record["atomic_level"]
    contradiction = any(r["q2_pair_status"] == CONTRADICTION for r in atomic["Q2"])
    statuses, sides, diagnostic = {}, {}, {}
    for i, side in enumerate(SIDES):
        result = {"query_language": record["sample_metadata"]["language_pair"][i]}
        result["answer_languages"] = {
            r["question_pair_id"]: {k: r[side].get(k) for k in ("output_language", "language_compliant")}
            for kind in SETTINGS for r in atomic[kind]
        }
        hidden = {}
        for kind in SETTINGS:
            values, keys = _side(atomic[kind], kind, side, contradiction)
            key = "qa_" + kind.lower()
            result[key] = _release(values, keys, values["metric_status"], validity["sample_status"], hidden, key)
            metric = side.lower() + "_context_fit_rate" if kind == "Q1" else "q2_accuracy"
            statuses[side + "." + metric] = result[key]["metric_status"]
        sides[side] = result
        if hidden:
            diagnostic[side] = hidden
    validity["metric_statuses"] = statuses
    result = dict(record, side_level=sides, evaluation_validity=validity)
    result.pop("diagnostic_only", None)
    if diagnostic:
        result["diagnostic_only"] = {"side_level": diagnostic}
    return result


def _distribution(counts):
    total = sum(counts.values())
    return {k: n / total for k, n in counts.items()} if total else None


def _q1(rows):
    values, status = _coverage(rows, "q1_", "_pairs")
    counts = dict.fromkeys(Q1_TYPES, 0)
    bias = dict.fromkeys(DIRECTIONS, 0)
    for row in rows:
        if _state(row, None) != "resolved":
            continue
        label = row["q1_failure_type"]
        counts[label] += 1
        if label == "H1":
            bias[row["dominant_side"]] += 1
    n = sum(counts.values())
    h = {key: counts[key] for key in H_TYPES}
    values.update(
        q1_success_pairs=counts["P"], q1_evaluable_pairs=n,
        q1_failure_type_counts=counts, q1_paired_accuracy=_ratio(counts["P"], n),
        homogenization_failure_rate=_ratio(sum(h.values()), n),
        non_homogenization_failure_rate=_ratio(sum(counts[k] for k in ("D1", "D2", "D3")), n),
        general_qa_failure_rate=_ratio(sum(counts[k] for k in E_TYPES), n),
        homogenization_type_distribution=_distribution(h),
        one_sided_bias_counts=bias, one_sided_bias_distribution=_distribution(bias),
        q1_evidence_and_rationale=[
            {k: r.get(k) for k in ("question_pair_id", "evaluation_status", "q1_failure_type",
                                   "dominant_side", "misalignment_direction", "evidence_and_rationale")}
            for r in rows
        ],
    )
    return values, status


def _q2(rows, sides):
    values, pair_status = _coverage(rows, "q2_", "_pairs")
    resolved = [r for r in rows if _state(r, None) == "resolved"]
    counts = Counter(r["q2_pair_status"] for r in resolved)
    successes = sum(r["q2_pair_success_flag"] for r in resolved)
    values.update(q2_pair_status_counts={k: counts[k] for k in Q2_RESOLVED},
                  q2_pair_success_numerator=successes, q2_pair_success_denominator=len(resolved),
                  q2_pair_success=_ratio(successes, len(resolved)))
    # Pool the answer counts, because the two sides may have different coverage.
    for key in sides[0]:
        if key.startswith("q2_") and key.endswith("_answers"):
            values[key] = sum(s[key] for s in sides)
    n = values["q2_evaluable_answers"]
    values["q2_accuracy"] = _ratio(values["q2_correct_answers"], n)
    if any(row["q2_pair_status"] == CONTRADICTION for row in rows):
        return values, "pending", "pending"
    if values["q2_missing_reference_answers"] or values["q2_stage_error_answers"]:
        status = "missing_reference" if values["q2_missing_reference_answers"] else "stage_error"
    elif values["q2_uncertain_answers"]:
        status = "partial" if n else "pending"
    else:
        status = "valid" if n else "no_valid_questions"
    return values, status, pair_status


def sample_level(record):
    """Stage 5. Compute Q1 at pair level and keep Q2 accuracy and consistency distinct."""
    validity = dict(record["evaluation_validity"])
    gate = validity["sample_status"]
    statuses = dict(validity["metric_statuses"])
    diagnostic = dict(record.get("diagnostic_only", {}))
    q1, status = _q1(record["atomic_level"]["Q1"])
    counts = ("q1_success_pairs", "q1_evaluable_pairs", "q1_failure_type_counts", "one_sided_bias_counts")
    q1 = _release(q1, (*Q1_SCORES, *counts), status, gate, diagnostic, "qa_q1")
    statuses.update(dict.fromkeys(Q1_SCORES, q1["metric_status"]))
    if status == "valid" and gate == "eligible":
        if q1["homogenization_type_distribution"] is None:
            statuses["homogenization_type_distribution"] = "no_homogenization"
        if q1["one_sided_bias_distribution"] is None:
            statuses["one_sided_bias_distribution"] = "no_one_sided_bias"

    sides = [diagnostic.get("side_level", {}).get(s, {}).get("qa_q2", record["side_level"][s]["qa_q2"])
             for s in SIDES]
    q2, accuracy, pair = _q2(record["atomic_level"]["Q2"], sides)
    answer_keys = (*Q2_COUNTS, "q2_accuracy")
    pair_keys = ("q2_pair_status_counts", "q2_pair_success_numerator",
                 "q2_pair_success_denominator", "q2_pair_success")
    for status, keys in ((accuracy, answer_keys), (pair, pair_keys)):
        if gate != "eligible" or status in ("pending", "stage_error", "missing_reference"):
            diagnostic.setdefault("qa_q2", {}).update({k: q2[k] for k in keys})
            q2.update(dict.fromkeys(keys))
    statuses["q2_accuracy"] = gate if gate != "eligible" else accuracy
    statuses["q2_pair_success"] = gate if gate != "eligible" else pair
    q2.update(q2_accuracy_status=statuses["q2_accuracy"], q2_pair_success_status=statuses["q2_pair_success"],
              metric_status=statuses["q2_pair_success"])
    for key, scores in (("Q1", q1), ("Q2", q2)):
        validity[key] = {"status": scores["metric_status"], **{
            k[3:]: v for k, v in scores.items() if k.endswith("_pairs") or k.endswith("_answers")
        }}
    validity["metric_statuses"] = statuses
    result = dict(record, qa_q1=q1, qa_q2=q2, evaluation_validity=validity)
    if diagnostic:
        result["diagnostic_only"] = diagnostic
    return result


def validate_result(record):
    """Stage 6. Recompute all exported statistics and check typed JSON, including nulls."""
    expected = sample_level(side_level(record))
    for key in ("side_level", "qa_q1", "qa_q2", "evaluation_validity", "diagnostic_only"):
        actual_json = json.dumps(record.get(key), sort_keys=True, allow_nan=False)
        expected_json = json.dumps(expected.get(key), sort_keys=True, allow_nan=False)
        if actual_json != expected_json:
            raise ValueError(f"Inconsistent QA results in {key}")
