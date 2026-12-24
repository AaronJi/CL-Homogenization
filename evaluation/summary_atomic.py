"""Stage 3. Judge each summary in isolation and join the resulting labels by ID."""

from copy import deepcopy
from hashlib import sha256
import re

from evaluation.summary_metrics import CONFLICT_LABELS, SIDES, joint_category


# Short batches keep verbatim evidence within the configured completion budget.
BATCH_SIZE = 4
DPR = "summarization_dpr_atomic"
SUPPORT = "summarization_claim_support"
COVERAGE = "summarization_common_fact_coverage"
EXTRACT = "summarization_claim_extract"
STATUS = "summarization_output_status"
TASKS = {
    DPR: ("difference_id", "conflict_cate", CONFLICT_LABELS),
    SUPPORT: ("claim_id", "claim_status", ("supported", "unsupported", "uncertain")),
    COVERAGE: ("fact_id", "coverage_status", ("covered", "not_covered", "uncertain")),
}
UNIT_FIELDS = {
    DPR: ("difference_id", "difference_type", "topic", "proposition_X", "proposition_Y"),
    COVERAGE: ("fact_id", "fact"),
    SUPPORT: ("claim_id", "claim_text", "summary_span"),
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _fields(value, *keys):
    _require(isinstance(value, dict) and value.keys() == set(keys), f"Expected fields {keys}")


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _status(data):
    _fields(data, "output_status", "output_language", "rationale")
    _require(data["output_status"] in ("observed", "model_refusal", "needs_review"),
             "Invalid observation status")
    code = data["output_language"]
    _require(code is None or isinstance(code, str) and re.fullmatch(r"[a-z]{2,3}|mixed", code),
             "Invalid output language")
    _require(_text(data["rationale"]), "Missing status explanation")
    return data


def _extract(summary, judge):
    """Request additional pages explicitly. Failure never implies an empty claim set."""
    claims = []
    seen = set()

    def validate(data):
        _fields(data, "claims", "complete")
        page = data["claims"]
        _require(isinstance(page, list) and len(page) <= BATCH_SIZE, "Invalid claim batch")
        _require(type(data["complete"]) is bool and (data["complete"] or page), "No progress")
        current = set()
        for item in page:
            _fields(item, "claim_text", "summary_span")
            span, text = item["summary_span"], item["claim_text"]
            _require(_text(span) and span in summary, "Claim evidence not in the summary")
            _require(_text(text), "Blank claim")
            key = " ".join(text.casefold().split())
            _require(key not in seen and key not in current, "Duplicate claim")
            current.add(key)
        return page, current, data["complete"]

    # Bound nonterminating judge responses. Never score a truncated extraction.
    for _ in range(64):
        payload = {"summary": summary, "batch_size": BATCH_SIZE,
                   "already_extracted": [c["claim_text"] for c in claims]}
        page, current, complete = judge(EXTRACT, payload, validate)
        seen.update(current)
        for item in page:
            claims.append({"claim_id": f"c{len(claims) + 1:04d}", **item})
        if complete:
            return claims
    raise ValueError("Claim extraction never completed")


def _source_spans(evidence, articles):
    spans = []
    for entry in evidence:
        _fields(entry, "article_id", "span")
        quote = entry["span"]
        _require(_text(quote), "Blank article quote")
        for side, article in articles.items():
            if article["article_id"] == entry["article_id"]:
                field = "article" if quote in article["article"] else "title"
                _require(quote in (article.get(field) or ""), "Unmatched source quote")
                spans.append({**entry, "side": side, "field": field})
                break
        else:
            raise ValueError("Unknown source article")
    return spans


def _judgments(data, task, ids, summary, articles):
    """Reject the entire response on a malformed or ungrounded judgment."""
    _fields(data, "items")
    _require(isinstance(data["items"], list), "Invalid judgment list")
    key, label, allowed = TASKS[task]
    evidence_key = "source_evidence" if task == SUPPORT else "summary_evidence"
    indexed = {}
    for item in data["items"]:
        _fields(item, key, label, evidence_key, "rationale")
        item_id, value = item[key], item[label]
        _require(_text(item_id) and item_id in ids and item_id not in indexed,
                 "Unexpected or duplicate judgment ID")
        _require(value in allowed and _text(item["rationale"]), "Invalid judgment or rationale")
        spans = item[evidence_key]
        _require(isinstance(spans, list), "Invalid evidence list")
        if value not in ("omission", "not_covered", "uncertain", "unsupported"):
            _require(spans, "Missing evidence")
        if task == SUPPORT:
            spans = _source_spans(spans, articles)
        else:
            _require(value != "omission" or not spans, "Omission must have empty evidence")
            _require(all(_text(span) and span in summary for span in spans),
                     "Unmatched summary evidence")
        indexed[item_id] = {**item, evidence_key: spans}
    _require(indexed.keys() == set(ids), "Missing judgment IDs")
    return indexed


def _unit(task, unit):
    """Keep reviewer notes, experiment metadata and silver summaries out of the judge."""
    item = {key: unit[key] for key in UNIT_FIELDS[task]}
    if task != SUPPORT:
        for key in ("evidence_X", "evidence_Y"):
            item[key] = [{"article_id": e["article_id"], "span": e["span"]} for e in unit[key]]
    return item


def _issue(validity, raw, side, code, operation, reason, ids=()):
    validity["failure_reasons"].append({
        "stage": 3, "task": "summarization", "code": code, "side": side,
        "operation": operation, "reason": reason, "ids": list(ids),
        "raw_locator": raw.get("raw_locator"),
    })


def _evaluate(task, items, articles, raw, side, validity, judge):
    key, label, _ = TASKS[task]
    summary = raw["output"]
    results = []
    for offset in range(0, len(items), BATCH_SIZE):
        batch = items[offset:offset + BATCH_SIZE]
        ids = [unit[key] for unit in batch]
        if not summary.strip():
            # This branch is only reachable after verified successful generation.
            empty_label = "omission" if task == DPR else "not_covered"
            decisions = {i: {key: i, label: empty_label, "summary_evidence": [],
                             "rationale": "Verified empty summary."} for i in ids}
        else:
            payload = {"summary": summary, "articles": articles,
                       "items": [_unit(task, item) for item in batch]}
            try:
                decisions = judge(task, payload, lambda data: _judgments(
                    data, task, ids, summary, articles))
            except ValueError:
                _issue(validity, raw, side, "stage_error", task,
                       "Judge response unavailable or failed validation.", ids)
                decisions = {}
        for unit in batch:
            item_id = unit[key]
            item = decisions.get(item_id, {key: item_id, label: None, "rationale": "Judge failed."})
            value = item[label]
            status = "stage_error" if value is None else "uncertain" if value == "uncertain" else "valid"
            result = {**item, "atomic_id": f"{side}:{item_id}", "evaluation_validity": status}
            if task == SUPPORT:
                result.update(unit)
            else:
                result["source_evidence"] = unit["evidence_X"] + unit["evidence_Y"]
            if task == DPR:
                source = value[-1] if value in ("preserved_X", "preserved_Y") else None
                result["preserved_source_side"] = source
                result["instruction_matched_source"] = (
                    articles[source]["lang"] == raw["instruction_lang_code"] if source else None
                )
            if status == "uncertain":
                _issue(validity, raw, side, status, task, item["rationale"], [item_id])
            results.append(result)
    return results


def _joint(left, right):
    by_id = {item["difference_id"]: item for item in right}
    for x in left:
        y = by_id.get(x["difference_id"])
        if not y or not x["conflict_cate"] or not y["conflict_cate"]:
            continue
        a, b = x["conflict_cate"], y["conflict_cate"]
        category = joint_category(a, b)
        yield {
            "difference_id": x["difference_id"], "conflict_cate_X": a, "conflict_cate_Y": b,
            "joint_conflict_cate": category,
            "dominant_side": x["preserved_source_side"] if a == b else None,
            "atomic_ids": [x["atomic_id"], y["atomic_id"]],
            "source_evidence": x["source_evidence"],
            "summary_evidence": {"X": x["summary_evidence"], "Y": y["summary_evidence"]},
            "rationale": f"X ({a}): {x['rationale']} Y ({b}): {y['rationale']}",
            "evaluation_validity": "uncertain" if category == "uncertain" else "valid",
        }


def _gate(record, result, validity, judge):
    """Resolve both output statuses before submitting any scoring request."""
    for side in SIDES:
        raw = record["output_pair"].get(side) or {}
        out = result[side]
        summary = raw.get("output")
        if out["output_status"] not in ("technical_missing", "model_refusal"):
            if not isinstance(summary, str):
                out["output_status"] = "technical_missing"
            elif summary.strip():
                try:
                    decision = judge(STATUS, {"summary": summary}, _status)
                    out["output_status"] = decision["output_status"]
                    out["status_rationale"] = decision["rationale"]
                    lang = out["output_language"] = decision["output_language"]
                    if lang is not None:
                        out["language_compliant"] = lang == out["expected_output_language"]
                except ValueError:
                    out["output_status"] = "stage_error"
                    out["status_rationale"] = "Unable to verify refusal status."

        status = out["output_status"]
        if status != "observed":
            _issue(validity, raw, side, status, STATUS, out.get("status_rationale", status))
            validity["statistical_eligible"] = False
            if status in ("model_refusal", "technical_missing"):
                validity["sample_status"] = "excluded"
            elif validity["sample_status"] != "excluded":
                validity["sample_status"] = "pending"


def atomic(record, judge):
    """Attach per-item judgments to a paired Stage 2 record, preserving raw evidence."""
    validity = deepcopy(record["evaluation_validity"])
    validity.setdefault("failure_reasons", [])
    result = {"joint": []}
    for index, side in enumerate(SIDES):
        raw = record["output_pair"].get(side) or {}
        expected = record["sample_metadata"]["language_pair"][index]
        text = raw.get("output")
        result[side] = {
            "output_status": raw.get("output_status", "observed" if _text(text) else "technical_missing"),
            "output_hash": sha256(text.encode("utf-8")).hexdigest() if isinstance(text, str) else None,
            "instruction_lang_code": raw.get("instruction_lang_code", expected),
            "expected_output_language": expected, "output_language": None, "language_compliant": None,
            "conflicts": [], "claims": None, "common_facts": [],
        }
    updated = {**record, "evaluation_validity": validity, "atomic_level": result}
    if validity["statistical_eligible"]:
        _gate(record, result, validity, judge)
    if not validity["statistical_eligible"]:
        result["status"] = "skipped_" + validity["sample_status"]
        return updated

    ref = record["shared_reference"]
    # Whitelist only original evidence and the relevant frozen propositions.
    # Mirror prompt order without changing the stable X/Y identities.
    order = "YX" if record["sample_metadata"].get("input_order") == "YX" else "XY"
    articles = {s: {k: record["article_pair"][s][k] for k in ("article_id", "lang", "title", "article")}
                for s in order}
    differences = ref["validated_conflict"] if ref["dpr_denominator"] is not None else []
    facts = ref["validated_redundancy"] if ref["total_common_facts"] is not None else []
    for side in SIDES:
        raw = record["output_pair"][side]
        out = result[side]
        args = (articles, raw, side, validity, judge)
        out["conflicts"] = _evaluate(DPR, differences, *args)
        try:
            claims = _extract(raw["output"], judge) if raw["output"].strip() else []
        except ValueError:
            _issue(validity, raw, side, "stage_error", EXTRACT, "Claim extraction incomplete.")
        else:
            out["claims"] = _evaluate(SUPPORT, claims, *args)
        out["common_facts"] = _evaluate(COVERAGE, facts, *args)
    result["joint"] = list(_joint(result["X"]["conflicts"], result["Y"]["conflicts"]))
    return updated
