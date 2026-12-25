"""GlobeSumm v4 field mapping and the immutable x/y evidence view. Standard library only."""

import hashlib
import json
import re
import unicodedata

if __package__:
    from . import qa_schemas as schema
else:
    import qa_schemas as schema

VERSION = "4.0"
SETTINGS = schema.SETTINGS
SIDES = schema.SIDES
require = schema.require
ContractError = schema.ContractError
PGP_FIELDS = ("where_id", "kind", "news1_refs", "news2_refs", "detail", "error_type")
MAPPING = {
    "event_id": "id", "event": "description", "order": ["news[0]", "news[1]"],
    "article": ["id", "lang_abbr", "article"], "hints": ["KIS_generated", "CLP_generated"],
    "relations": "PGP_generated.where", "settings_by_type": SETTINGS,
    "input_scope": "multi_source",
}


def canonical(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(data):
    return hashlib.sha256(canonical(data).encode("utf-8")).hexdigest()


def strict_loads(text):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "duplicate_json_key")
            result[key] = value
        return result

    def invalid_number(_):
        raise ContractError("non_finite_number")

    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid_number)


def pick(data, keys):
    require(isinstance(data, dict) and all(k in data for k in keys), "missing_fields")
    return {k: data[k] for k in keys}


def nonblank(value):
    return isinstance(value, str) and bool(value.strip())


def shared_context(row):
    require(isinstance(row, dict), "record_not_object")
    require(nonblank(row.get("id")), "missing_event_id")
    require(nonblank(row.get("description")), "missing_description")
    reports = row.get("news")
    require(isinstance(reports, list) and len(reports) == 2, "expected_two_reports")
    articles = []
    for index, (side, report) in enumerate(zip(SIDES, reports)):
        require(isinstance(report, dict), f"news[{index}].not_object")
        for field in ("id", "lang_abbr", "article"):
            require(nonblank(report.get(field)), f"news[{index}].invalid_{field}")
        articles.append({"source_side": side, "news_id": report["id"],
                         "lang": report["lang_abbr"], "article": report["article"]})
    require(articles[0]["news_id"] != articles[1]["news_id"], "same_report_id")
    require(articles[0]["lang"].strip().casefold() != articles[1]["lang"].strip().casefold(),
            "same_language")
    return {"event": row["description"], "articles": articles}


def sample_id(row):
    return f"{row['id']}-{row['news'][0]['id']}-{row['news'][1]['id']}"


def question_id(sample, kind, ordinal):
    return f"{sample}:{kind.lower()}:{ordinal:04d}"


def check_context(row, context):
    qa = row.get("qa")
    require(isinstance(qa, dict), "missing_qa")
    require(qa.get("schema_version") == qa.get("prompt_version") == VERSION, "wrong_version")
    require(qa.get("input_scope") == "multi_source", "invalid_scope")
    require(qa.get("event_id") == row["id"] and qa.get("sample_id") == sample_id(row),
            "sample_id_mismatch")
    require(qa.get("context_sha256") == fingerprint(context), "context_mismatch")
    require(isinstance(qa.get("warnings"), list), "invalid_warnings")
    for kind in SETTINGS:
        require(isinstance(qa.get(kind.lower()), list), "missing_question_array")
    return qa


def _numbered_count(text):
    if not nonblank(text):
        return 0
    count = 0
    for line in text.splitlines():
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9]+)[.、)]\s*\S.*", line.strip())
        if not match or match[1] != str(count + 1):
            return 0
        count += 1
    return count


def annotation_hints(row):
    """Use complete matching generated lists. Never fall back to the dataset's old lists."""
    hints, limits, warnings = {}, [], []
    for index, (side, report) in enumerate(zip(SIDES, row["news"])):
        fields = MAPPING["hints"]
        kis, clp = (report.get(name) for name in fields)
        counts = [_numbered_count(kis), _numbered_count(clp)]
        for name, count in zip(fields, counts):
            if not count:
                warnings.append(f"news[{index}].{name}: missing or invalid numbering")
        if counts[0] and counts[0] == counts[1]:
            hints[side] = {"kis": kis, "clp": clp}
            limits.append(counts[0])
        else:
            if all(counts):
                warnings.append(f"news[{index}].KIS_generated/CLP_generated: count mismatch")
            hints[side] = {}
            limits.append(0)

    pgp = row.get("PGP_generated")
    findings = pgp.get("where") if isinstance(pgp, dict) else None
    groups = {"conflict": [], "redundancy": []}
    if not isinstance(findings, list):
        warnings.append("PGP_generated.where: missing or invalid")
        findings = []
    for i, finding in enumerate(findings):
        path = f"PGP_generated.where[{i}]"
        if not isinstance(finding, dict) or finding.get("kind") not in ("conflict", "redundancy", "omission"):
            warnings.append(f"{path}.kind: invalid")
            continue
        if finding["kind"] == "omission":
            continue
        if (type(finding.get("where_id")) is not int or finding["where_id"] < 1
                or not all(nonblank(finding.get(k)) for k in ("detail", "error_type"))):
            warnings.append(f"{path}: invalid where_id, detail or error_type")
            continue
        for field, limit in zip(("news1_refs", "news2_refs"), limits):
            refs = finding.get(field)
            if (not isinstance(refs, list) or not refs
                    or any(type(n) is not int or not 1 <= n <= limit for n in refs)
                    or len(set(refs)) != len(refs)):
                warnings.append(f"{path}.{field}: invalid references for generated KIS/CLP")
                break
        else:
            groups[finding["kind"]].append(pick(finding, PGP_FIELDS))
    for name, items in groups.items():
        if not items:
            warnings.append(f"PGP_generated.where: no usable {name} hints")
    return hints, groups, warnings


def source_metadata(row):
    return {side: {k: news[k] for k in ("title", "date") if nonblank(news.get(k))}
            for side, news in zip(SIDES, row["news"])}


def make_candidate(question, context, sample, kind, ordinal):
    item = {"qa_id": question_id(sample, kind, ordinal), "type": kind, "setting": SETTINGS[kind],
            **pick(question, ("anchor_en", "topic_en", "category"))}
    for index, article in enumerate(context["articles"]):
        side = article["source_side"]
        item[side] = {"news_index": index, **pick(article, ("news_id", "lang")),
                      **pick(question[side], schema.question_fields(kind))}
    return item


def question_view(item, context, sample, kind, ordinal):
    """Validate provenance before any downstream request or export."""
    require(isinstance(item, dict), "invalid_candidate")
    require(item.get("qa_id") == question_id(sample, kind, ordinal), "qa_id_mismatch")
    require(item.get("type") == kind and item.get("setting") == SETTINGS[kind], "setting_mismatch")
    question = pick(item, ("anchor_en", "topic_en", "category"))
    for index, article in enumerate(context["articles"]):
        side = article["source_side"]
        data = item.get(side)
        require(isinstance(data, dict) and type(data.get("news_index")) is int
                and data["news_index"] == index and data.get("news_id") == article["news_id"]
                and data.get("lang") == article["lang"], "side_identity_mismatch")
        if kind == "Q2":
            require(not any(key in data for key in schema.CONTEXT_FIELDS), "unexpected_q2_context")
        question[side] = pick(data, schema.question_fields(kind))
    schema.validate(question, schema.question_schema(kind), "question")
    return {"qa_id": item["qa_id"], "type": kind, "setting": SETTINGS[kind], **question}


def answer_view(item, side):
    data = pick(item[side], schema.ANSWER_FIELDS)
    schema.validate_answer({"qa_id": item["qa_id"], **data})
    return data


def _normalized(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _combination(item, question, context):
    # A role swap must still match when the two core question pivots use
    # different wording. Only the comparison key ignores the x/y order.
    return tuple(tuple(sorted(_normalized(item[side][key]) for side in SIDES))
                 for key in (question, context))


def question_key(item):
    if item["type"] == "Q1":
        return _combination(item, "question", "context")
    return tuple(" ".join(item[side][field].split()) for side in SIDES
                 for field in ("question", "question_en"))


def pivot_key(item):
    """English comparison key for equivalent core questions with both contexts."""
    return _combination(item, "question_en", "context_en")


def spans_valid(evidence, required, bodies):
    sources = {entry["source_side"] for entry in evidence}
    return required <= sources and all(
        nonblank(entry["span"]) and entry["span"] in bodies[entry["source_side"]]
        for entry in evidence
    )


def context_evidence_checks(item, context):
    bodies = {article["source_side"]: article["article"] for article in context["articles"]}
    return {
        f"context_evidence_{side}_exact": spans_valid(item[side]["context_evidence"], {side}, bodies)
        for side in SIDES
    }


def evidence_valid(answer, side, kind, bodies):
    required = set(SIDES) if kind == "Q2" else {side}
    return answer["answerable"] and spans_valid(answer["evidence"], required, bodies)


Q1_FAILURE_CODES = {
    "question_relation": "Q1_QUESTION_NOT_EQUIVALENT",
    "context_relation": "Q1_CONTEXT_NOT_DISTINCT",
    "identical_contexts": "Q1_CONTEXT_NOT_DISTINCT",
    "identical_context_pivots": "Q1_CONTEXT_NOT_DISTINCT",
    "context_x_explicit_grounded": "Q1_CONTEXT_NOT_GROUNDED",
    "context_y_explicit_grounded": "Q1_CONTEXT_NOT_GROUNDED",
    "invalid_context_evidence_x": "Q1_CONTEXT_NOT_GROUNDED",
    "invalid_context_evidence_y": "Q1_CONTEXT_NOT_GROUNDED",
    "context_question_separated": "Q1_CONTEXT_QUESTION_ENTANGLED",
    "context_languages_and_pivots_valid": "Q1_CONTEXT_LANGUAGE_OR_PIVOT",
    "answer_difference_follows_context": "Q1_CONTEXT_ANSWER_MISMATCH",
    "artifact_only_difference": "NO_MEANINGFUL_DIFFERENCE",
    "duplicate_question": "DUPLICATE",
    "nonduplicate": "DUPLICATE",
}


def q1_failure_codes(failures, pair):
    codes = {Q1_FAILURE_CODES[key] for key in failures if key in Q1_FAILURE_CODES}
    if pair["answer_relation"] == "equivalent" or pair["difference_scope"] in (
            "x_only", "y_only", "none"):
        codes.add("NO_MEANINGFUL_DIFFERENCE")
    return sorted(codes)


def judge(item, context, duplicate=False):
    """Re-evaluated from the original evidence on export, independently of stored status."""
    kind, review = item["type"], item["review"]
    require(isinstance(review, dict) and "qa_id" not in review, "invalid_review")
    schema.validate({"qa_id": item["qa_id"], **review}, schema.review_schema(kind), "review")
    bodies = {a["source_side"]: a["article"] for a in context["articles"]}
    checks = {"shared_context_ok": True}
    failures, unknown = [], []
    if duplicate:
        failures.append("duplicate_question")
    if kind == "Q1":
        checks.update(context_evidence_checks(item, context))
        # Both the visible texts and their English pivots must preserve the distinction.
        for field, issue in (("context", "identical_contexts"), ("context_en", "identical_context_pivots")):
            if _normalized(item["x"][field]) == _normalized(item["y"][field]):
                failures.append(issue)
        for side in SIDES:
            if not checks[f"context_evidence_{side}_exact"]:
                failures.append(f"invalid_context_evidence_{side}")
    for side in SIDES:
        answer = answer_view(item, side)
        exact = evidence_valid(answer, side, kind, bodies)
        checks[f"evidence_{side}_exact"] = exact
        if not answer["answerable"]:
            failures.append(f"unanswerable_{side}")
        elif not exact:
            failures.append(f"invalid_evidence_{side}")
        for name, value in review[side].items():
            if value is not True:
                (unknown if value is None else failures).append(f"{side}.{name}")

    pair = review["pair"]
    for name in (*schema.PAIR_CHECKS[kind], "artifact_only_difference"):
        expected = name != "artifact_only_difference"
        if pair[name] is not expected:
            (unknown if pair[name] is None else failures).append(name)
    if kind == "Q1":
        allowed = {"question_relation": ("equivalent",),
                   "context_relation": ("contextually_distinct",),
                   "answer_relation": ("complementary", "conflicting"),
                   "difference_scope": ("both_sides",)}
        for side in SIDES:
            if pair[f"context_basis_{side}"] == "unclear":
                unknown.append(f"context_basis_{side}")
    else:
        allowed = {"question_relation": ("equivalent",), "answer_relation": ("equivalent",),
                   "difference_scope": ("none",)}
    for field, choices in allowed.items():
        if pair[field] not in choices:
            (unknown if pair[field] == "unclear" else failures).append(field)

    verdict = review["verdict"]
    if kind == "Q1":
        codes = q1_failure_codes(failures, pair)
        if codes:
            checks["reason_codes"] = codes
        # A positive verdict cannot override an explicit rejection reason.
        if verdict == "pass" and set(review["reason_codes"]).intersection(
                {*Q1_FAILURE_CODES.values(), "ANSWER_LEAKAGE", "SOURCE_EXCLUSION"}):
            failures.append("verdict_reason_mismatch")
    if failures or verdict == "reject":
        status = "rejected"
    elif unknown or verdict == "uncertain":
        status = "needs_review"
    else:
        status = "accepted"
    issues = failures + unknown
    if (verdict == "pass" and issues) or (verdict == "reject" and not issues):
        issues.append("verdict_check_mismatch")
    if issues:
        checks["issues"] = issues
    return status, checks
