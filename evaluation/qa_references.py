"""Stage 2 for QA. Freeze article evidence and one rubric per selected question pair."""

from build_QA_task.qa_schemas import SETTINGS
from evaluation.prompts.qa_references import VERSION
from evaluation.summary_references import (
    SIDES, STATES, _evidence, _hash, _meaning, _objects, _require, _text,
    validate_reference as validate_articles,
)


CHECKS = {
    "Q1": {"core_question_equivalent", "context_difference_supported", "no_answer_leakage",
           "meaningful_difference_expected", "both_answerable", "silver_answers_supported",
           "silver_focus_appropriate"},
    "Q2": {"core_question_equivalent", "no_extra_context", "both_answerable", "jointly_supported",
           "silver_answers_supported", "silver_answers_equivalent"},
}
STATS = ("expected", *STATES, "missing_reference", "stage_error")


def _strings(values):
    _require(isinstance(values, list) and all(map(_text, values))
             and len(values) == len(set(values)), "expected unique nonempty strings")
    return values


def _quote(articles, side, span):
    return {"source_side": side, **_evidence(side, articles[side], span)}


def _quotes(articles, evidence, original=False):
    rows = _objects(evidence, {"source_side", "span"})
    _require(rows, "missing source evidence")
    checked = []
    for row in rows:
        s = row["source_side"]
        _require(s in (("x", "y") if original else SIDES), "unknown evidence side")
        checked.append(_quote(articles, s.upper(), row["span"]))
    return checked


def _side(item, side, articles):
    """Project accepted enriched data only. Never copy a raw prediction into this view."""
    data = item[side.lower()]
    article = articles[side]
    _require(data["news_id"] == article["article_id"] and data["lang"] == article["lang"]
             and type(data["news_index"]) is int and data["news_index"] == SIDES.index(side),
             f"misaligned source for {side}")
    for key in ("question", "answer", "evidence"):
        if not data.get(key):
            raise KeyError(f"{side}.{key}")
    _require(_text(data["question"]) and _text(data["answer"]) and data["answerable"] is True,
             f"invalid question or answer for {side}")
    result = {"lang": data["lang"], "question": data["question"], "context": None,
              "silver_answer": data["answer"], "evidence": _quotes(articles, data["evidence"], True)}
    if item["type"] == "Q1":
        if not data.get("context") or not data.get("context_evidence"):
            raise KeyError(f"{side}.context or context_evidence")
        _require(_text(data["context"]), f"invalid context for {side}")
        result.update(context=data["context"],
                      context_evidence=_quotes(articles, data["context_evidence"], True))
    else:
        _require(not any(data.get(k) is not None for k in ("context", "context_en", "context_evidence")),
                 "Q2 cannot have an extra context")
        _require({e["side"] for e in result["evidence"]} == set(SIDES),
                 f"Q2 silver answer on {side} lacks joint support")
    for field in ("question_en", "context_en", "focus_en"):
        if _text(data.get(field)):
            result[field] = data[field]
    return result


def _q1(response, payload):
    refs = _strings(response["difference_refs"])
    _require(set(refs) <= {d["difference_id"] for d in payload["validated_conflict"]},
             "unknown difference ID")
    _require(_text(response["expected_differentiation"]), "missing explanation of contextual contrast")
    # A grounded contrast need not coincide with a PGP conflict.
    contrast = "context-" + _hash([payload[s]["context_evidence"] for s in SIDES]
                                  + [payload[s]["context"] for s in SIDES])[:20]
    result = {"difference_refs": refs + [contrast], "context_contrast_id": contrast,
              "expected_differentiation": response["expected_differentiation"],
              "acceptable_shared_content": _strings(response["acceptable_shared_content"])}
    meanings = []
    for side in SIDES:
        row = response[side]
        _require(isinstance(row, dict) and row.keys() == {
            "required_focus_points", "misaligned_focus", "acceptable_alternatives"
        }, f"invalid Q1 rubric for {side}")
        points = _objects(row["required_focus_points"], {"point", "evidence"})
        _require(points, f"missing focus for {side}")
        _strings([p["point"] for p in points])
        normalized = {_meaning({"fact": p["point"]}) for p in points}
        _require(len(normalized) == len(points), f"duplicate focus for {side}")
        meanings.append(normalized)
        result[side] = {
            **payload[side], "acceptable_alternatives": _strings(row["acceptable_alternatives"]),
            "misaligned_focus": _strings(row["misaligned_focus"]),
            "required_focus_points": [
                {"point_id": "focus-" + _hash([payload["question_pair_id"], side, p["point"]])[:20],
                 "point": p["point"], "evidence": _quotes(payload["articles"], p["evidence"])}
                for p in points
            ],
        }
    _require(meanings[0] != meanings[1], "identical focus rubrics for both Q1 contexts")
    return result


def _q2(response, payload):
    alternatives = _strings(response["acceptable_alternatives"])
    known = {r["fact_id"] for r in payload["validated_redundancy"]}
    points = _objects(response["required_fact_points"],
                      {"point", "span_X", "span_Y", "derived_from", "rationale"})
    _require(points, "missing Q2 fact")
    source_ids = [payload["articles"][s]["article_id"] for s in SIDES]
    facts = {}
    for point in points:
        _require(_text(point["point"]) and _text(point["rationale"]), "invalid Q2 fact")
        lineage = _strings(point["derived_from"])
        _require(set(lineage) <= known, "unknown common fact ID")
        # Same convention as the shared redundancy validator. Finer-grained
        # facts retain their lineage and any additions require two fresh quotes.
        fid = "redundancy-" + _hash([source_ids, _meaning({"fact": point["point"]})])[:20]
        _require(fid not in facts, "duplicate Q2 fact")
        facts[fid] = {"fact_id": fid, "point": point["point"], "derived_from": lineage,
                      "rationale": point["rationale"],
                      "evidence": [_quote(payload["articles"], s, point["span_" + s]) for s in SIDES]}
    return {"required_fact_points": list(facts.values()), "common_fact_refs": list(facts),
            "acceptable_alternatives": alternatives,
            **{s: {**payload[s], "acceptable_alternatives": alternatives} for s in SIDES}}


def _decision(response, payload):
    kind = payload["type"]
    _require(isinstance(response, dict) and response.get("question_pair_id") == payload["question_pair_id"],
             "wrong question ID")
    status = response.get("status")
    keys = {"question_pair_id", "status", "rationale", "checks"}
    if status == "valid":
        keys.update({"X", "Y", "difference_refs", "expected_differentiation", "acceptable_shared_content"}
                    if kind == "Q1" else {"required_fact_points", "acceptable_alternatives"})
    _require(response.keys() == keys and status in STATES and _text(response["rationale"]),
             "invalid QA reference decision")
    checks = response["checks"]
    _require(isinstance(checks, dict) and checks.keys() == CHECKS[kind]
             and all(v is None or type(v) is bool for v in checks.values()), "invalid QA reference checks")
    result = {"reference_status": status, "rationale": response["rationale"], **checks}
    if status == "valid":
        _require(all(checks.values()), "valid reference with failed checks")
        result.update(_q1(response, payload) if kind == "Q1" else _q2(response, payload))
    elif status == "invalid_reference":
        _require(False in checks.values(), "invalid reference without a failed check")
    return result


def _validate_question(item, source, articles, base, judge):
    kind, qid = item["type"], item["qa_id"]
    result = {"question_pair_id": qid, "qa_id": qid, "type": kind, "setting": item["setting"],
              "generation_status": item.get("status"), "source_candidate_hash": _hash(item)}
    if source is None or not source.get("qa"):
        return dict(result, reference_status="missing_reference", rationale="No QA source")
    try:
        original = [q for q in source["qa"][kind.lower()] if q.get("qa_id") == qid]
        if not original:
            raise KeyError(qid)
        _require(original == [item], "ambiguous or changed QA source")
        _require(item["status"] == "accepted" and item["setting"] == SETTINGS[kind],
                 "expected an accepted question in the original setting")
        for side in SIDES:
            result[side] = _side(item, side, articles)
        if kind == "Q1":
            _require(result["X"]["context"] != result["Y"]["context"], "identical Q1 contexts")
    except KeyError as exc:
        return dict(result, reference_status="missing_reference", rationale=f"Missing field or ID {exc}")
    except (ValueError, TypeError) as exc:
        return dict(result, reference_status="invalid_reference", rationale=str(exc))

    group = "conflict_status" if kind == "Q1" else "redundancy_status"
    if "expected_candidate_ids" not in base["reference_audit"] or base[group] == "stage_error":
        return dict(result, reference_status=base["reference_status"],
                    rationale="Source validation unavailable. See reference_audit.errors.")
    payload = {"question_pair_id": qid, "type": kind, "articles": articles,
               **{s: result[s] for s in SIDES},
               "validated_redundancy": ([] if base["redundancy_status"] == "stage_error"
                                        else base["validated_redundancy"])}
    if kind == "Q1":
        for field in ("validated_kis", "validated_kis_clp", "validated_conflict"):
            payload[field] = base[field]
    try:
        decision = judge(f"qa_{kind.lower()}_validate_reference", payload,
                         lambda response: _decision(response, payload))
    except ValueError as exc:
        decision = {"reference_status": "stage_error", "rationale": str(exc)}
    return {**result, **decision}


def validate_reference(pair, source, judge):
    """Freeze the selected set independently of model identity and observed coverage."""
    selected = pair["qa_pairs"]
    _strings([q["qa_id"] for q in selected])
    _require(all(q["type"] in SETTINGS for q in selected), "unknown QA question type")
    articles = {s: {k: pair["article_pair"][s][k] for k in ("article_id", "lang", "article")}
                for s in SIDES}
    base = validate_articles(pair, source, judge, body_only=True)
    for field in ("summary_references", "summary_reference_status", "dpr_denominator", "total_common_facts"):
        del base[field]
    base["reference_validation_version"] = VERSION
    audit = base["reference_audit"]
    audit["qa"] = []
    refs = []
    ids = {kind: {s: [] for s in STATS} for kind in SETTINGS}
    statuses = {base["reference_status"]}
    for item in selected:
        ref = _validate_question(item, source, articles, base, judge)
        ref["reference_hash"] = _hash(ref)
        refs.append(ref)
        status, kind, qid = ref["reference_status"], ref["type"], ref["qa_id"]
        ids[kind]["expected"].append(qid)
        ids[kind][status].append(qid)
        audit["qa"].append({"candidate_id": qid, "question_pair_id": qid, "status": status,
                            "rationale": ref["rationale"], "reference_hash": ref["reference_hash"]})
        if status in ("needs_review", "missing_reference", "stage_error"):
            statuses.add(status)
        if status == "stage_error":
            audit.setdefault("unprocessed_candidate_ids", {}).setdefault("qa", []).append(qid)
            audit["errors"].append({"question_pair_id": qid, "status": status, "reason": ref["rationale"]})
    base["qa_reference_pairs"] = refs
    base["qa_reference_ids"] = ids
    base["qa_reference_counts"] = {
        kind: {status: len(group) for status, group in groups.items()} for kind, groups in ids.items()
    }
    base["reference_status"] = next(s for s in (
        "stage_error", "needs_review", "missing_reference", "invalid_reference", "ready"
    ) if s in statuses)
    return base
