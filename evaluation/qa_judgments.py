"""QA Stage 3. One independent assessment per side, then one diagnosis per question."""

from copy import deepcopy
from hashlib import sha256
import re

from evaluation.prompts.qa_atomic import H_NAMES
from evaluation.summary_atomic import SIDES, _fields, _require, _source_spans, _text


CHECKS = ("pass", "fail", "uncertain")
FOCI = ("X", "Y", "both_prioritized_for_current", "both_undifferentiated", "common_facts_only",
        "generic", "other", "none", "uncertain")
PRIORITY = ("P", *H_NAMES, "D2", "D1", "D3", "E3", "E1", "E2")
EXCLUSIONS = ("technical_missing", "model_refusal")


def _quote(span, text, optional=False):
    _require((optional and span is None) or (_text(span) and span in text), "Unmatched answer quote")


def _evidence(data, payload):
    _require(data["question_pair_id"] == payload["question_pair_id"], "Unexpected question ID")
    _require(_text(data["rationale"]), "Missing explanation")
    _require(isinstance(data["source_evidence"], list), "Expected source evidence array")
    return _source_spans(data["source_evidence"], payload["articles"])


def _check_side(data, payload, q1):
    checks = ["factual_support", "adequate_answer"]
    if q1:
        checks.append("context_fit")
    _fields(data, "question_pair_id", "side", "response_status", "output_language", "answer_span",
            "rationale", "key_points_covered", "factual_or_attribution_errors", "source_evidence",
            *checks, *(["answer_focus"] if q1 else []))
    quotes = _evidence(data, payload)
    _require(data["side"] == payload["side"], "Wrong answer side")
    _require(all(data[k] in CHECKS for k in checks), "Invalid answer check")
    _require(not q1 or data["answer_focus"] in FOCI, "Invalid focus")
    lang = data["output_language"]
    _require(lang is None or isinstance(lang, str) and re.fullmatch(r"[a-z]{2,3}|mixed", lang),
             "Invalid output language")
    response = data["response_status"]
    _require(response in ("answered", "model_refusal", "non_answer", "uncertain"), "Invalid response")
    answer = payload["answer"]
    _quote(data["answer_span"], answer)
    points, errors = data["key_points_covered"], data["factual_or_attribution_errors"]
    _require(isinstance(points, list) and isinstance(errors, list), "Expected judgment arrays")
    if response != "answered":
        _require(not points and not errors and all(data[k] == "uncertain" for k in checks),
                 "Unexpected score for non-substantive response")
        return {**data, "source_evidence": quotes}

    expected = {p["point_id"] for p in payload["required_points"]}
    _require(expected and len(points) == len(expected), "Missing or repeated point")
    for point in points:
        _fields(point, "point_id", "status", "answer_span")
        pid = point["point_id"]
        _require(_text(pid) and pid in expected and point["status"] in CHECKS, "Invalid point")
        expected.remove(pid)
        _quote(point["answer_span"], answer, optional=point["status"] != "pass")
    for error in errors:
        _fields(error, "answer_span", "reason")
        _quote(error["answer_span"], answer)
        _require(_text(error["reason"]), "Missing factual error explanation")
    _require(bool(errors) == (data["factual_support"] == "fail"), "Inconsistent factual judgment")
    _require(data["factual_support"] != "pass" or quotes, "Missing support evidence")
    _require(data["adequate_answer"] != "pass" or all(p["status"] == "pass" for p in points),
             "An adequate answer must address all required points")
    return {**data, "source_evidence": quotes}


def _correctness(side, q1):
    if side["response_status"] == "non_answer":
        return 0
    if side["response_status"] != "answered":
        return None
    checks = [side["factual_support"], side["adequate_answer"]]
    if q1:
        checks.append(side["context_fit"])
    checks.extend(p["status"] for p in side["key_points_covered"])
    return 0 if "fail" in checks else None if "uncertain" in checks else 1


def _query(raw):
    return {k: raw[k] for k in ("lang", "context", "question")}


def _side_payload(articles, ref, side, raw):
    q1 = ref["type"] == "Q1"
    frozen = ref[side]
    keys = ["silver_answer", "evidence", "acceptable_alternatives"]
    if q1:
        keys += ["context_evidence", "misaligned_focus"]
    payload = {"question_pair_id": ref["question_pair_id"], "articles": articles,
               "side": side, "query": _query(raw), "answer": raw["output"],
               "reference": {k: frozen[k] for k in keys}}
    if q1:
        payload["required_points"] = frozen["required_focus_points"]
        payload["acceptable_shared_content"] = ref["acceptable_shared_content"]
    else:
        payload["required_points"] = [{"point_id": p["fact_id"], "point": p["point"],
                                       "evidence": p["evidence"]} for p in ref["required_fact_points"]]
    return payload


def _single(pair, ref, articles, side, skipped, judge):
    raw = pair[side]
    q1 = pair["type"] == "Q1"
    text = raw.get("output")
    status = raw["output_status"]
    result = {
        "side": side, "raw_locator": raw["raw_locator"], "question": raw.get("question"),
        "context": raw.get("context"), "query_language": raw["lang"],
        "expected_output_language": raw["expected_output_language"],
        "output_hash": sha256(text.encode("utf-8")).hexdigest() if isinstance(text, str) else None,
        "output_language": None, "response_status": None, "evaluation_status": skipped or status,
        "answer_span": None, "source_evidence": [], "factual_or_attribution_errors": [],
        "key_points_covered": [], "factual_support": None, "adequate_answer": None,
        "rationale": skipped or status,
    }
    if q1:
        result.update(context_fit=None, answer_focus=None)
    if not skipped:
        if status != "observed":
            result["response_status"] = status if status in EXCLUSIONS else "uncertain"
        elif not text.strip():
            # Stage 1 requires finish_reason=stop and refusal=False for an observed blank.
            result.update(response_status="non_answer", rationale="Confirmed empty non-refusal.")
        else:
            payload = _side_payload(articles, ref, side, raw)
            result["required_point_ids"] = [p["point_id"] for p in payload["required_points"]]
            try:
                result.update(judge("qa_q1_judge_side" if q1 else "qa_q2_judge_side", payload,
                                    lambda data: _check_side(data, payload, q1)))
            except ValueError as exc:
                result.update(response_status="uncertain", evaluation_status="stage_error",
                              rationale=str(exc))
    value = _correctness(result, q1)
    status = result["response_status"]
    if result["evaluation_status"] == "observed":
        if status == "model_refusal":
            result["evaluation_status"] = status
        else:
            result["evaluation_status"] = "resolved" if value is not None else "uncertain"
    lang = result["output_language"]
    result["language_compliant"] = None if lang is None else lang == result["expected_output_language"]
    if q1:
        result["context_correct"] = value
    else:
        verdict = "uncertain" if status in ("answered", "uncertain") else None
        if value is not None:
            verdict = "non_answer" if status == "non_answer" else "correct" if value else "incorrect"
        result.update(q2_answer_correct=value, q2_answer_evaluable=value is not None,
                      q2_answer_status=verdict)
    return result


def _pair_payload(pair, row, ref, shared, articles):
    sides = {s: {"query": _query(pair[s]), "answer": pair[s]["output"]} for s in SIDES}
    payload = {"articles": articles, "question_pair_id": row["question_pair_id"], "sides": sides}
    if row["type"] == "Q2":
        payload["required_facts"] = ref["required_fact_points"]
        return payload
    # No raw input wrappers, model identity, other questions or review metadata.
    for s in SIDES:
        sides[s]["judgment"] = {k: row[s][k] for k in (
            "response_status", "context_fit", "adequate_answer", "factual_support", "answer_focus",
            "factual_or_attribution_errors", "key_points_covered", "rationale")}
        sides[s]["reference"] = ref[s]
    for k in ("expected_differentiation", "acceptable_shared_content", "difference_refs"):
        payload[k] = ref[k]
    for k in ("validated_kis", "validated_kis_clp", "validated_conflict", "validated_redundancy"):
        payload[k] = shared[k]
    return payload


def _check_pair(data, payload, row):
    q1 = row["type"] == "Q1"
    extra = ("pair_differentiation", "candidates", "dominant_side", "misalignment_direction",
             "shared_or_generic_content") if q1 else ("q2_semantic_consistency",)
    _fields(data, "question_pair_id", "answer_spans", "source_evidence", "rationale", *extra)
    quotes = _evidence(data, payload)
    _fields(data["answer_spans"], *SIDES)
    for s in SIDES:
        answer = payload["sides"][s]["answer"]
        _quote(data["answer_spans"][s], answer, optional=not answer.strip())
    if q1:
        label = _primary(data, row)
        if label and label[0] in "PHD":
            _require(quotes, "Missing Q1 source evidence")
        data = {**data, "q1_failure_type": label}
    else:
        _require(data["q2_semantic_consistency"] in ("consistent", "inconsistent", "uncertain"),
                 "Invalid Q2 consistency")
    return {**data, "source_evidence": quotes}


def insufficient_answers(row):
    """Evidence for E2, applicable only in the absence of a higher-priority diagnosis."""
    sides = [row[s] for s in SIDES]
    return (
        all(v["response_status"] == "answered" and v["evaluation_status"] == "resolved"
            and v["factual_support"] == v["context_fit"] == "pass"
            and not v["factual_or_attribution_errors"]
            and v["adequate_answer"] in ("pass", "fail") for v in sides)
        and any(v["adequate_answer"] == "fail" for v in sides)
    )


def _primary(data, row):
    """Derive the one Q1 class from compatible evidence, never a judge's numeric vote."""
    diff, candidates = data["pair_differentiation"], data["candidates"]
    _require(diff in CHECKS and isinstance(candidates, list), "Invalid differentiation")
    _require(all(c in PRIORITY for c in candidates) and len(set(candidates)) == len(candidates),
             "Invalid candidate labels")
    _require(sum(c.startswith("H") for c in candidates) <= 1, "H types are mutually exclusive")
    _require(data["shared_or_generic_content"] is None or _text(data["shared_or_generic_content"]),
             "Expected shared content explanation")
    label = next((c for c in PRIORITY if c in candidates), None)
    dominant, direction = data["dominant_side"], data["misalignment_direction"]
    _require(dominant in (*SIDES, "undetermined") if label == "H1" else dominant is None,
             "Invalid H1 direction")
    _require(direction == "both_swapped" if label == "D2" else direction in (None, "X_to_Y", "Y_to_X"),
             "Invalid context direction")
    if label is None:
        _require(diff == "uncertain", "Missing resolved label")
        return None
    # A confirmed omission can settle Q1 success without settling differentiation.
    _require(diff != "uncertain" or label == "E2", "Unresolved differentiation")
    sides = [row[s] for s in SIDES]
    error = any(v["factual_or_attribution_errors"] for v in sides)
    empty = any(v["response_status"] == "non_answer" for v in sides)
    _require(("E1" in candidates) == error and ("E3" in candidates) == empty,
             "Error candidates disagree with independent evidence")
    if "E2" in candidates:
        _require(candidates == ["E2"] and insufficient_answers(row),
                 "E2 requires an isolated adequacy failure")
    success = all(v["context_correct"] == 1 for v in sides) and diff == "pass"
    _require((label == "P") == success, "Inconsistent success and side judgments")
    if label == "P":
        _require(candidates == ["P"] and direction is None, "Contradictory P")
    if label[0] in "HD":
        _require(diff == "fail", "H/D require a differentiation failure")
        _require(not empty or label == "D3", "H/D1/D2 require two substantive answers")
    fits = [v["context_fit"] for v in sides]
    if label == "D1":
        _require("pass" in fits and "fail" in fits, "D1 requires one-sided contextual failure")
    if label == "D2":
        _require(fits == ["fail", "fail"], "D2 requires two misaligned contexts")
    if label == "D3":
        _require("fail" in fits, "D3 requires positive contextual failure evidence")
    return label



def _diagnose_q2(row, semantic):
    x, y = row["X"], row["Y"]
    if "non_answer" in (x["response_status"], y["response_status"]):
        return "non_answer"
    a, b = x["q2_answer_correct"], y["q2_answer_correct"]
    if a != b:
        return "x_correct_y_wrong" if a else "x_wrong_y_correct"
    if not a:
        return "both_wrong_" + ("consistency_uncertain" if semantic == "uncertain" else semantic)
    if semantic == "inconsistent":
        # Suspend both contributions. Keep the original independent verdicts for audit.
        for side in (x, y):
            side["independent_judgment"] = {k: side[k] for k in (
                "q2_answer_status", "q2_answer_evaluable", "q2_answer_correct", "evaluation_status")}
            side.update(q2_answer_status="uncertain", q2_answer_evaluable=False,
                        q2_answer_correct=None, evaluation_status="needs_review")
        return "both_correct_inconsistent_needs_review"
    return "both_correct_consistent" if semantic == "consistent" else "uncertain"


def _issue(validity, row, code, reason, side=None):
    validity["failure_reasons"].append({
        "stage": 3, "task": "qa", "type": row["type"], "question_pair_id": row["question_pair_id"],
        "code": code, "reason": reason, "side": side,
        "raw_locator": row[side]["raw_locator"] if side else {s: row[s]["raw_locator"] for s in SIDES},
    })


def _joint(pair, row, ref, shared, articles, validity, judge):
    q1 = row["type"] == "Q1"
    if q1:
        row.update(q1_failure_type=None, q1_pair_success=None, dominant_side=None,
                   misalignment_direction=None, pair_differentiation=None, secondary_tags=[])
    else:
        row.update(q2_pair_status=row["evaluation_status"], q2_pair_success_flag=None,
                   q2_pair_evaluable_flag=False, q2_semantic_consistency="not_applicable")
    if row["evaluation_status"] != "resolved":
        row["evidence_and_rationale"] = {
            "rationale": "Pair judgment unavailable: " + row["evaluation_status"]}
        return

    checks = [row[s] for s in SIDES]
    if not q1 and ("non_answer" in [v["response_status"] for v in checks]
                   or checks[0]["q2_answer_correct"] != checks[1]["q2_answer_correct"]):
        result = {"rationale": "Independent failures determine pair failure.",
                  "q2_semantic_consistency": "not_applicable"}
    elif q1 and any(v["response_status"] == "non_answer" for v in checks) and not any(
            v["context_fit"] == "fail" for v in checks):
        # A verified blank or wholly unrelated answer cannot be H or D on its own.
        other_error = any(v["factual_or_attribution_errors"] for v in checks)
        result = {"rationale": "Confirmed non-answer without independent contextual failure.",
                  "pair_differentiation": "fail", "q1_failure_type": "E3",
                  "dominant_side": None, "misalignment_direction": None,
                  "shared_or_generic_content": None, "candidates": ["E3", "E1"] if other_error else ["E3"]}
    else:
        payload = _pair_payload(pair, row, ref, shared, articles)
        try:
            result = judge("qa_q1_judge_pair" if q1 else "qa_q2_judge_pair_consistency",
                           payload, lambda data: _check_pair(data, payload, row))
        except ValueError as exc:
            _issue(validity, row, "stage_error", str(exc))
            result = {"rationale": str(exc), "q2_semantic_consistency": "uncertain"}
            if q1 or checks[0]["q2_answer_correct"]:
                row.update(evaluation_status="stage_error", evidence_and_rationale={"rationale": str(exc)})
                if not q1:
                    row.update(q2_pair_status="stage_error", q2_semantic_consistency="uncertain")
                return
    row["evidence_and_rationale"] = result
    if q1:
        for key in ("q1_failure_type", "pair_differentiation", "dominant_side",
                    "misalignment_direction", "shared_or_generic_content"):
            row[key] = result[key]
        label = result["q1_failure_type"]
        row["secondary_tags"] = [c for c in result["candidates"] if c != label]
        if label is None:
            row["evaluation_status"] = "uncertain"
        else:
            row["q1_pair_success"] = int(label == "P")
    else:
        semantic = row["q2_semantic_consistency"] = result["q2_semantic_consistency"]
        label = row["q2_pair_status"] = _diagnose_q2(row, semantic)
        if label in ("both_correct_inconsistent_needs_review", "uncertain"):
            row["evaluation_status"] = "uncertain" if label == "uncertain" else "needs_review"
        else:
            row.update(q2_pair_evaluable_flag=True, q2_pair_success_flag=int(label == "both_correct_consistent"))
            if label == "both_wrong_consistency_uncertain":
                _issue(validity, row, "uncertain", result["rationale"])
    if row["evaluation_status"] != "resolved":
        _issue(validity, row, row["evaluation_status"], result["rationale"])


def atomic(record, judge):
    """Join by question ID, assess valid outputs, and gate required answers at sample level."""
    shared = record["shared_reference"]
    pairs = record["output_pair"]["qa_pairs"]
    frozen = shared["qa_reference_pairs"]
    refs = {r["question_pair_id"]: r for r in frozen}
    _require(len(frozen) == len(refs) == len(pairs)
             and refs.keys() == {p["question_pair_id"] for p in pairs}, "Question inventory mismatch")
    articles = {s: {k: record["article_pair"][s][k] for k in ("article_id", "lang", "article")}
                for s in SIDES}
    validity = deepcopy(record["evaluation_validity"])
    results = {"Q1": [], "Q2": []}
    gates = {"eligible"}
    for pair in pairs:
        row = {k: pair[k] for k in ("question_pair_id", "qa_id", "type", "setting")}
        ref = refs[row["question_pair_id"]]
        _require(all(ref[k] == value for k, value in row.items()), "Question reference mismatch")
        status = row["reference_status"] = ref["reference_status"]
        row["reference_hash"] = ref["reference_hash"]
        skipped = status if status != "valid" else None
        if pair["pair_status"] == "invalid_pair":
            skipped = "invalid_pair"
            gates.add("invalid")
        for side in SIDES:
            out = row[side] = _single(pair, ref, articles, side, skipped, judge)
            if skipped:
                # Missing or refused answers to invalid questions are not required.
                if skipped in ("needs_review", "stage_error", "missing_reference"):
                    gates.add("pending")
                continue
            if out["response_status"] in EXCLUSIONS:
                gates.add("excluded")
            elif out["response_status"] == "uncertain":
                gates.add("pending")  # even refusal vs. answer is not established
            if out["evaluation_status"] != "resolved":
                _issue(validity, row, out["evaluation_status"], out["rationale"], side)
        side_states = {row[s]["evaluation_status"] for s in SIDES}
        row["evaluation_status"] = skipped or next(
            k for k in (*EXCLUSIONS, "stage_error", "needs_review", "uncertain", "resolved") if k in side_states)
        if skipped:
            _issue(validity, row, skipped, "Input mismatch." if skipped == "invalid_pair" else ref["rationale"])
        _joint(pair, row, ref, shared, articles, validity, judge)
        results[row["type"]].append(row)
    gate = next(s for s in ("invalid", "excluded", "pending", "eligible") if s in gates)
    validity.update(sample_status=gate, statistical_eligible=gate == "eligible")
    return {**record, "evaluation_validity": validity, "atomic_level": results}
