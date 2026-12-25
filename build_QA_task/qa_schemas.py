"""Closed JSON schemas shared by the API, response cache and offline export."""

SETTINGS = {"Q1": "A", "Q2": "B"}
SIDES = ("x", "y")
CATEGORIES = {
    "Q1": ("impact", "stakeholder", "explanation", "concern", "dispute", "other"),
    "Q2": ("time", "place", "entity", "action", "quantity", "other"),
}
SIDE_CHECKS = (
    "question_language_ok", "question_clear", "pivot_faithful", "answer_language_ok",
    "joint_answerable", "answer_relevant", "answer_complete", "answer_faithful",
    "evidence_sufficient",
)
COMMON_CHECKS = (
    "shared_anchor_valid", "nonduplicate", "type_definition_satisfied",
    "no_source_exclusion_or_answer_leakage",
)
PAIR_CHECKS = {
    "Q1": COMMON_CHECKS + (
        "same_facet_comparable_scope", "context_x_explicit_grounded", "context_y_explicit_grounded",
        "context_question_separated", "context_languages_and_pivots_valid",
        "distinctive_answer_x_supported", "distinctive_answer_y_supported",
        "answer_difference_follows_context",
    ),
    "Q2": COMMON_CHECKS + (
        "no_extra_context_x", "no_extra_context_y",
        "answer_x_supported_by_both", "answer_y_supported_by_both",
    ),
}
CONTEXT_BASES = (
    "source_specific", "local_stakeholder", "documented_geographic_context",
    "documented_cultural_or_institutional_context", "unclear",
)
QUESTION_FIELDS = ("question", "question_en", "focus_en")
CONTEXT_FIELDS = ("context", "context_en", "context_evidence")
ANSWER_FIELDS = ("answerable", "answer", "evidence", "unanswerable_reason")
RESULT_KEYS = {"generate": "questions", "answer": "answers", "review": "reviews"}
TEXT = {"type": "string"}
OPTIONAL_TEXT = {"type": ["string", "null"]}
CHECK = {"type": ["boolean", "null"]}


class ContractError(ValueError):
    """A schema or identity violation, with no private text in its message."""


def require(condition, code):
    if not condition:
        raise ContractError(code)


def obj(**fields):
    return {
        "type": "object", "properties": fields,
        "required": list(fields), "additionalProperties": False,
    }


def array(item):
    return {"type": "array", "items": item}


def enum(*choices):
    return {"type": "string", "enum": list(choices)}


def evidence_schema():
    return array(obj(source_side=enum(*SIDES), span=TEXT))


def question_fields(kind):
    return CONTEXT_FIELDS + QUESTION_FIELDS if kind == "Q1" else QUESTION_FIELDS


def question_schema(kind):
    fields = dict.fromkeys(question_fields(kind), TEXT)
    if kind == "Q1":
        fields["context_evidence"] = evidence_schema()
    else:
        fields["focus_en"] = {"type": "null"}
    side = obj(**fields)
    return obj(anchor_en=TEXT, topic_en=TEXT, category=enum(*CATEGORIES[kind]), x=side, y=side)


def answer_schema():
    return obj(qa_id=TEXT, answerable={"type": "boolean"}, answer=OPTIONAL_TEXT,
               evidence=evidence_schema(),
               unanswerable_reason=OPTIONAL_TEXT)


def review_schema(kind):
    side = obj(**dict.fromkeys(SIDE_CHECKS, CHECK))
    pair = dict.fromkeys(PAIR_CHECKS[kind], CHECK)
    pair.update(
        question_relation=enum("equivalent", "contextually_distinct", "unrelated", "unclear"),
        answer_relation=enum("equivalent", "complementary", "conflicting", "unanswerable", "unclear"),
        difference_scope=enum("both_sides", "x_only", "y_only", "none", "unclear"),
        artifact_only_difference=CHECK, contrast_en=TEXT,
    )
    if kind == "Q1":
        pair.update(context_relation=enum("contextually_distinct", "equivalent", "unrelated", "unclear"),
                    context_basis_x=enum(*CONTEXT_BASES), context_basis_y=enum(*CONTEXT_BASES))
    return obj(qa_id=TEXT, x=side, y=side, pair=obj(**pair),
               verdict=enum("pass", "reject", "uncertain"), reason_codes=array(TEXT), reason=TEXT)


def response_schema(prompt):
    kind, action = prompt.split("_")
    kind = kind.upper()
    item = {
        "generate": lambda: question_schema(kind),
        "answer": answer_schema,
        "review": lambda: review_schema(kind),
    }[action]()
    return obj(**{RESULT_KEYS[action]: array(item)})


def validate(value, schema, path="response"):
    """Validate precisely the subset produced above, also requiring nonblank strings."""
    allowed = schema["type"]
    if isinstance(allowed, list):
        if value is None and "null" in allowed:
            return
        allowed = allowed[0]
    expected = {"object": dict, "array": list, "boolean": bool, "string": str, "null": type(None)}
    require(type(value) is expected[allowed], f"{path}.invalid_type")
    if allowed == "object":
        require(value.keys() == schema["properties"].keys(), f"{path}.wrong_fields")
        for key, child in schema["properties"].items():
            validate(value[key], child, f"{path}.{key}")
    elif allowed == "array":
        for index, child in enumerate(value):
            validate(child, schema["items"], f"{path}[{index}]")
    elif allowed == "string":
        require(value.strip(), f"{path}.empty")
        if "enum" in schema:
            require(value in schema["enum"], f"{path}.invalid_enum")


def validate_answer(item):
    validate(item, answer_schema(), "answer")
    if item["answerable"]:
        require(item["answer"] is not None and item["unanswerable_reason"] is None,
                "answer.invalid_answerable")
    else:
        require(item["answer"] is None and not item["evidence"]
                and item["unanswerable_reason"] is not None, "answer.invalid_refusal")


def response_items(prompt, data, expected_ids):
    validate(data, response_schema(prompt))
    action = prompt.split("_")[1]
    items = data[RESULT_KEYS[action]]
    if action != "generate":
        ids = [item["qa_id"] for item in items]
        require(len(set(ids)) == len(ids) == len(expected_ids)
                and set(ids) == set(expected_ids), "response.id_mismatch")
    if action == "answer":
        for item in items:
            validate_answer(item)
    return items
