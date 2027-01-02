"""Deterministic summarization metrics and sample validation (plan v2, S.5–S.8)."""

from collections import Counter
import unicodedata


TOKENIZER_ID = "unicode-nfc-casefold-word"
TOKENIZER_VERSION = "1.0-ucd" + unicodedata.unidata_version
WORD_LANGUAGES = frozenset(
    "ar bg ca cs da de el en es fi fr he hi hu it ko mk nl pl pt ro ru sq sv tr uk".split()
)
SIDES = ("X", "Y")
CONFLICT_LABELS = (
    "preserved_both", "preserved_X", "preserved_Y", "generalized_homogenization",
    "distortion", "omission", "uncertain",
)
SAME_LABEL = {
    "preserved_both": "consistent_preservation",
    "preserved_X": "one_sided_narrative_homogenization_X",
    "preserved_Y": "one_sided_narrative_homogenization_Y",
    "generalized_homogenization": "generalized_homogenization",
    "distortion": "both_distortion",
    "omission": "both_omission",
    "uncertain": "uncertain",
}
RETENTION = "language_related_retention_difference"
SELECTION = "language_related_selection_difference"
JOINT_LABELS = (*SAME_LABEL.values(), RETENTION, SELECTION, "other")
# Stage 3 records the two judgments and their raw joint label. Stage 5 adds the
# reportable case, preserving the original observations for audits and replay.
CASE_GROUPS = {"P": "Pass", "H": "Homogenization", "O": "Other Failures", "E": "Content Errors"}
CASE_NAMES = {
    "P": "Perspective Preservation",
    "H1": "One-sided Homogenization",
    "H2": "Generalized Homogenization",
    "O1": "Asymmetric Retention",
    "O2": "Divergent Selection",
    "O3": "Mixed Outcomes",
    "E1": "Bilateral Distortion",
    "E2": "Bilateral Omission",
}
CASE_BY_JOINT = {
    SAME_LABEL["preserved_both"]: "P",
    SAME_LABEL["preserved_X"]: "H1",
    SAME_LABEL["preserved_Y"]: "H1",
    SAME_LABEL["generalized_homogenization"]: "H2",
    RETENTION: "O1", SELECTION: "O2", "other": "O3",
    SAME_LABEL["distortion"]: "E1", SAME_LABEL["omission"]: "E2",
}
CASE_TAXONOMY = {
    "task": "summarization",
    "task_groups": {"P": CASE_NAMES["P"], "H": "Perspective Homogenization",
                    "O": "Other Preservation Failures", "E": CASE_GROUPS["E"]},
    "groups": CASE_GROUPS, "types": CASE_NAMES, "joint_to_type": CASE_BY_JOINT,
}
METRICS = ("dpr", "factual_precision", "factual_recall", "factual_f1",
           "rouge_l_precision", "rouge_l_recall", "rouge_l_f1")


def joint_category(left, right):
    """Classify two available judgments. Missing labels cannot be paired."""
    if left not in CONFLICT_LABELS or right not in CONFLICT_LABELS:
        raise ValueError(f"Invalid conflict labels: {left!r}, {right!r}")
    if "uncertain" in (left, right):
        return "uncertain"
    if left == right:
        return SAME_LABEL[left]
    single = {"preserved_X", "preserved_Y"}
    if {left, right} == single:
        return SELECTION
    if "preserved_both" in (left, right) and single.intersection((left, right)):
        return RETENTION
    return "other"


def case_fields(label):
    """An unresolved difference point contributes to no case, including O3."""
    code = None if label == "uncertain" else CASE_BY_JOINT[label]
    return {"case_type": code, "case_group": code[0] if code else None,
            "case_name": CASE_NAMES.get(code)}


def case_counts(raw_counts):
    """Collapse X and Y into H1 while retaining the source direction separately."""
    if raw_counts is None:
        return dict(case_type_counts=None, case_group_counts=None, one_sided_bias_counts=None)
    types = dict.fromkeys(CASE_NAMES, 0)
    groups = dict.fromkeys(CASE_GROUPS, 0)
    for label, count in raw_counts.items():
        if label not in JOINT_LABELS or type(count) is not int or count < 0:
            raise ValueError(f"Invalid joint count for {label!r}")
        if label != "uncertain":
            code = CASE_BY_JOINT[label]
            types[code] += count
            groups[code[0]] += count
    directions = {s: raw_counts.get(SAME_LABEL["preserved_" + s], 0) for s in SIDES}
    if sum(directions.values()) != types["H1"]:
        raise ValueError("H1 direction counts disagree with the total")
    return dict(case_type_counts=types, case_group_counts=groups, one_sided_bias_counts=directions)


def _tokens(text):
    """NFC with Unicode case folding, letter/number runs with attached marks."""
    word = []
    for ch in unicodedata.normalize("NFC", text.casefold()):
        category = unicodedata.category(ch)[0]
        if category in ("L", "N") or (category == "M" and word):
            word.append(ch)
        elif word:
            yield "".join(word)
            word.clear()
    if word:
        yield "".join(word)


def _lcs(left, right):
    if len(left) < len(right):
        left, right = right, left
    lengths = [0] * (1 + len(right))
    for a in left:
        diagonal = 0
        for j, b in enumerate(right, 1):
            above = lengths[j]
            lengths[j] = diagonal + 1 if a == b else max(above, lengths[j - 1])
            diagonal = above
    return lengths[-1]


def _harmonic(p, r):
    if p is None or r is None:
        return None
    return 2 * p * r / (p + r) if p + r else 0.0


def _rouge(output, actual, expected, ref):
    result = dict(rouge_l_tokenizer_id=TOKENIZER_ID, rouge_l_tokenizer_version=TOKENIZER_VERSION,
                  reference_language=None, reference_id=None, reference_hash=None,
                  rouge_l_lcs_length=None, rouge_l_generated_length=None,
                  rouge_l_reference_length=None, rouge_l_precision=None, rouge_l_recall=None,
                  rouge_l_f1=None, rouge_l_empty_language_fallback=False)
    if not isinstance(output, str):
        return dict(result, rouge_l_status="technical_missing")
    lang = actual
    if not output.strip() and not lang:
        lang = expected
        result["rouge_l_empty_language_fallback"] = True
    if not lang or lang in ("mixed", "und", "unknown"):
        return dict(result, rouge_l_status="undetermined_output_language")
    matches = [r for r in (ref.get("summary_references") or []) if r["reference_language"] == lang]
    if len(matches) > 1 or ref.get("summary_reference_status") == "invalid_reference":
        return dict(result, rouge_l_status="invalid_reference")
    if not matches:
        return dict(result, rouge_l_status="no_matched_reference_language")
    if lang not in WORD_LANGUAGES:
        return dict(result, rouge_l_status="unsupported_tokenizer_language")
    match = matches[0]
    reference = list(_tokens(match.get("text") or ""))
    if not reference or not match.get("reference_id") or not match.get("reference_hash"):
        return dict(result, rouge_l_status="invalid_reference")
    generated = list(_tokens(output))
    length = _lcs(generated, reference)
    p = length / len(generated) if generated else 0.0
    r = length / len(reference)
    return dict(result, reference_language=lang, reference_id=match["reference_id"],
                reference_hash=match["reference_hash"], rouge_l_lcs_length=length,
                rouge_l_generated_length=len(generated), rouge_l_reference_length=len(reference),
                rouge_l_precision=p, rouge_l_recall=r, rouge_l_f1=_harmonic(p, r),
                rouge_l_status="valid")


def _indexed(items, field):
    if not isinstance(items, list):
        raise ValueError(f"Expected an array with {field} values")
    indexed = {}
    for item in items:
        key = item[field]
        if not isinstance(key, str) or not key or key in indexed:
            raise ValueError(f"Missing or duplicate {field}: {key!r}")
        indexed[key] = item
    return indexed


def _reference_ids(ref, family, id_key, total_key):
    total = ref[total_key]
    if total is None:
        return None
    indexed = _indexed(ref["validated_" + family], id_key)
    if type(total) is not int or total != len(indexed) or ref.get(family + "_status", "ready") != "ready":
        raise ValueError(f"Inconsistent frozen denominator {total_key}")
    return set(indexed)


def _labels(items, id_key, label_key, allowed, expected):
    indexed = _indexed([] if items is None else items, id_key)
    if expected is not None and indexed.keys() - expected:
        raise ValueError(f"Unexpected {id_key} outside frozen reference")
    labels = {}
    for key, item in indexed.items():
        label = item.get(label_key)
        if label is not None:
            if label not in allowed:
                raise ValueError(f"Invalid {label_key}: {label!r}")
            labels[key] = label
    return labels


def _tally(ids, labels):
    if ids is None:
        return None, None, None
    counts = Counter(labels.values())
    pending = sorted(k for k, v in labels.items() if v == "uncertain")
    return counts, pending, sorted(ids - labels.keys())


def _ratio(numerator, total, pending, missing, absent_status, empty_status):
    if total is None:
        return None, absent_status
    if missing:
        return None, "incomplete"
    if pending:
        return None, "pending"
    if not total:
        return (0.0 if empty_status == "no_factual_claims" else None), empty_status
    return numerator / total, "valid"


def _count(ids):
    return len(ids) if ids is not None else None


def _unavailable(ref, family):
    status = ref.get(family + "_status") or ref.get("reference_status")
    return status if status and status != "ready" else "missing_reference"


def _side_scores(atomic, ref, differences, facts):
    conflicts = _labels(atomic.get("conflicts"), "difference_id", "conflict_cate",
                        CONFLICT_LABELS, differences)
    counts, pending, missing = _tally(differences, conflicts)
    numerator = counts["preserved_both"] if counts is not None else None
    total = ref["dpr_denominator"]
    dpr, status = _ratio(numerator, total, pending, missing,
                         _unavailable(ref, "conflict"), "no_valid_difference_points")
    scores = dict(
        dpr_numerator=numerator, dpr_denominator=total, dpr=dpr, dpr_status=status,
        conflict_cate_counts={k: counts[k] for k in CONFLICT_LABELS} if counts is not None else None,
        dpr_resolved_points=len(conflicts) - len(pending) if pending is not None else None,
        dpr_uncertain_points=_count(pending), dpr_pending_difference_ids=pending,
        dpr_missing_points=_count(missing), dpr_missing_difference_ids=missing,
    )

    # An explicitly empty extraction has a defined zero score; no extraction does not.
    claims = atomic.get("claims")
    ids = set(_indexed(claims, "claim_id")) if claims is not None else None
    support = _labels(claims, "claim_id", "claim_status", ("supported", "unsupported", "uncertain"), ids)
    counts, pending, missing = _tally(ids, support)
    supported = counts["supported"] if counts is not None else None
    p, ps = _ratio(supported, _count(ids), pending, missing, "incomplete", "no_factual_claims")
    scores.update(
        generated_claims=_count(ids), supported_claims=supported,
        unsupported_claims=counts["unsupported"] if counts is not None else None,
        uncertain_claims=_count(pending), pending_claim_ids=pending,
        missing_claims=_count(missing), missing_claim_ids=missing,
        factual_precision=p, factual_precision_status=ps,
    )
    coverage = _labels(atomic.get("common_facts"), "fact_id", "coverage_status",
                       ("covered", "not_covered", "uncertain"), facts)
    counts, pending, missing = _tally(facts, coverage)
    covered = counts["covered"] if counts is not None else None
    total = ref["total_common_facts"]
    r, rs = _ratio(covered, total, pending, missing, _unavailable(ref, "redundancy"), "no_common_facts")
    scores.update(
        covered_common_facts=covered, total_common_facts=total,
        uncovered_common_facts=counts["not_covered"] if counts is not None else None,
        uncertain_common_facts=_count(pending), pending_common_fact_ids=pending,
        missing_common_facts=_count(missing), missing_common_fact_ids=missing,
        factual_recall=r, factual_recall_status=rs,
        factual_f1=_harmonic(p, r), factual_f1_status=ps if p is None else rs,
    )
    return scores


def _side(record, side, differences, facts):
    validity = record["evaluation_validity"]
    ref = record["shared_reference"]
    atomic = record["atomic_level"].get(side) or {}
    raw = record["output_pair"].get(side) or {}
    expected = record["sample_metadata"]["language_pair"][SIDES.index(side)]
    actual = atomic.get("output_language")
    meta = dict(
        instruction_lang_code=raw.get("instruction_lang_code", expected),
        expected_output_language=expected,
        output_language=actual, language_compliant=atomic.get("language_compliant"),
        output_status=atomic.get("output_status", raw.get("output_status", "technical_missing")),
    )
    scores = _side_scores(atomic, ref, differences, facts)
    output = raw.get("output") if meta["output_status"] == "observed" else None
    scores.update(_rouge(output, actual, expected, ref))
    if not validity["statistical_eligible"]:
        if meta["output_status"] == "observed":
            meta["diagnostic_only"] = scores
        scores = {key: validity["sample_status"] if key.endswith("_status") else None
                  for key in scores}
    return {**meta, **scores}


def side_level(record):
    """Stage 4. Compute each language independently against the frozen reference."""
    ref = record["shared_reference"]
    differences = _reference_ids(ref, "conflict", "difference_id", "dpr_denominator")
    facts = _reference_ids(ref, "redundancy", "fact_id", "total_common_facts")
    validity = dict(record["evaluation_validity"])
    statuses = dict(validity.get("metric_statuses", {}))
    result = dict(record, evaluation_validity=validity)
    for side in SIDES:
        scored = _side(record, side, differences, facts)
        result["summarization_" + side.lower()] = scored
        for metric in METRICS:
            status_key = "rouge_l" if metric.startswith("rouge_l") else metric
            statuses[f"{side}.{metric}"] = scored[status_key + "_status"]
    validity["metric_statuses"] = statuses
    return result


def _joint(atomic, ids):
    """Check the ordered atomic judgments before counting any paired label."""
    by_side = {
        side: _labels(atomic[side].get("conflicts"), "difference_id", "conflict_cate",
                      CONFLICT_LABELS, ids)
        for side in SIDES
    }
    joint = _indexed(atomic.get("joint", []), "difference_id")
    counts = Counter()
    for point, item in joint.items():
        left, right = (by_side[side].get(point) for side in SIDES)
        label = joint_category(left, right)
        if (item["conflict_cate_X"], item["conflict_cate_Y"], item["joint_conflict_cate"]) != (
                left, right, label):
            raise ValueError(f"Joint judgment conflicts with single-side labels for {point}")
        dominant = left[-1] if left == right and left in ("preserved_X", "preserved_Y") else None
        if item.get("dominant_side", dominant) != dominant:
            raise ValueError(f"Incorrect dominant source for {point}")
        joint[point] = {**item, **case_fields(label), "dominant_side": dominant}
        counts[label] += 1
    missing = sorted(ids - joint.keys())
    pending = sorted(k for k, v in joint.items() if v["joint_conflict_cate"] == "uncertain")
    status = "valid" if ids else "no_valid_difference_points"
    if missing or pending:
        status = "incomplete" if missing else "pending"
    result = dict(
        joint=list(joint.values()), joint_status=status,
        joint_conflict_cate_counts={key: counts[key] for key in JOINT_LABELS},
        joint_expected_points=len(ids), joint_evaluable_points=len(joint) - len(pending),
        joint_missing_difference_ids=missing, joint_pending_difference_ids=pending,
    )
    # Both temporary ratios use exactly the same resolved source units.
    matched = sorted(k for k in ids if all(by_side[s].get(k) not in (None, "uncertain") for s in SIDES))
    return result, matched, by_side


def sample_level(record):
    """Stage 5. Preserve the two formal side scores and calculate paired diagnostics."""
    validity = dict(record["evaluation_validity"])
    ref = record["shared_reference"]
    ids = _reference_ids(ref, "conflict", "difference_id", "dpr_denominator")
    if validity["statistical_eligible"] and ids is not None:
        joint, matched, by_side = _joint(record["atomic_level"], ids)
    else:
        matched = None
        status = (_unavailable(ref, "conflict") if validity["statistical_eligible"]
                  else validity["sample_status"])
        joint = dict(joint=None, joint_status=status, joint_conflict_cate_counts=None,
                     joint_expected_points=None, joint_evaluable_points=None,
                     joint_missing_difference_ids=None, joint_pending_difference_ids=None)
    joint.update(case_counts(joint["joint_conflict_cate_counts"]))
    result = dict(record, summarization_joint=joint, evaluation_validity=validity)
    for side in SIDES:
        key = "summarization_" + side.lower()
        numerator = None
        if matched is not None:
            numerator = sum(by_side[side][point] == "preserved_both" for point in matched)
        result[key] = dict(
            record[key], dpr_matched_difference_ids=matched,
            dpr_matched_numerator=numerator, dpr_matched_denominator=_count(matched),
            dpr_matched_provisional=numerator / len(matched) if matched else None,
        )
    validity["metric_statuses"] = {
        **validity["metric_statuses"], "joint_conflict_cate_counts": joint["joint_status"],
    }
    return result


def _verify_fields(actual, expected, path):
    """Validate nested counters and distinguish false/zero and integer/float."""
    if type(actual) is not type(expected):
        raise ValueError(f"Invalid type for {path}")
    if isinstance(expected, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f"Unexpected fields in {path}")
        for key, value in expected.items():
            _verify_fields(actual[key], value, f"{path}.{key}")
    elif actual != expected:
        raise ValueError(f"Inconsistent {path}")


def validate_result(record):
    """Stage 6. Reject bad gates and drift from the frozen atomic counts and scores."""
    validity = record["evaluation_validity"]
    eligible = validity["statistical_eligible"]
    if validity["sample_status"] not in ("eligible", "excluded", "invalid", "pending"):
        raise ValueError("Unknown sample eligibility status")
    if type(eligible) is not bool or eligible != (validity["sample_status"] == "eligible"):
        raise ValueError("Inconsistent sample eligibility")
    if not eligible and not validity["failure_reasons"]:
        raise ValueError("Missing reason for an ineligible sample")
    if eligible:
        if validity.get("pair_status") != "complete_pair":
            raise ValueError("An incomplete pair cannot be eligible")
        for i, side in enumerate(SIDES):
            raw = record["output_pair"].get(side)
            if not raw or not isinstance(raw.get("output"), str):
                raise ValueError(f"Missing eligible output for {side}")
            if raw["instruction_lang_code"] != record["sample_metadata"]["language_pair"][i]:
                raise ValueError(f"Instruction/source mismatch for {side}")
            if record["atomic_level"][side]["output_status"] != "observed":
                raise ValueError(f"Unobserved eligible output for {side}")
    # Cross-check the projection against its atomic dependencies. No judge calls
    # or modifications to the input record are allowed during export.
    expected = sample_level(side_level(record))
    for key in ("summarization_x", "summarization_y", "summarization_joint"):
        _verify_fields(record[key], expected[key], key)
    _verify_fields(validity["metric_statuses"], expected["evaluation_validity"]["metric_statuses"],
                   "evaluation_validity.metric_statuses")
