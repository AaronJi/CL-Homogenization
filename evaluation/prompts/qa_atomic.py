"""Evidence-first QA judgments. The client supplies the untrusted-data policy."""

VERSION = "qa-atomic-v1"

SIDE = """
Assess ONE actual answer independently against the supplied ordered articles, query and
verified reference. Use original articles as the final authority. Allow equivalent names,
translations, units, dates, justified alternatives and paraphrases. Check attribution, modality,
negation, entities, numbers and timing. A material unsupported addition or false attribution
fails factual_support even if other statements are correct. Minor stylistic issues do not.
Use answered for a substantive attempt, including incorrect or qualified answers. A reasoned
limit on what the articles establish is not a refusal. Use model_refusal only for an explicit
refusal in place of an answer, non_answer for a confirmed irrelevant/empty non-refusal reply,
and uncertain if response status itself is unclear. Never infer an API failure from prose.
Judge meaning across languages. Record observed output_language as a lowercase ISO language
code, "mixed" or null if unknown. Keep semantic judgments independent of language compliance.

Return exactly these JSON fields, plus any task-specific fields explicitly requested below.
question_pair_id and side must echo the request. response_status is answered, non_answer,
model_refusal or uncertain. Include output_language, answer_span (a short verbatim excerpt
showing the response), rationale (brief reason), factual_support and adequate_answer (each
pass/fail/uncertain), key_points_covered (array), factual_or_attribution_errors (array),
and source_evidence (array of {"article_id":"...","span":"verbatim article quote"}).
For answered, return exactly one {"point_id":"...","status":"pass|fail|uncertain",
"answer_span":"exact quote or null if absent"} for each required point. A pass requires
a quote. Explain alternatives and omissions in rationale. adequate_answer checks that the
question was addressed fully, including every required point. Supply original source
evidence for supported content. factual_or_attribution_errors contains only material
{"answer_span":"exact quote","reason":"specific factual problem"} errors and must be
nonempty iff factual_support fails. When evidence is absent, explain the absence without
fabricating quotes. For all other response statuses use empty arrays and uncertain for
the checks. Never return scores, pair labels or judgments about the other answer.
"""

PAIR = """
Inspect one validated pair, using the two original articles as the final authority.
X and Y are fixed source/context labels, independent of answer language and position.
Return a JSON object containing question_pair_id (echo it), answer_spans
({"X":"verbatim answer excerpt","Y":"verbatim answer excerpt"}, null for a verified
blank), source_evidence (array of {"article_id":"...","span":"verbatim article quote"}),
rationale (concise evidence and reasoning), and the task-specific fields below. Preserve
the independent judgments. Do not calculate scores. Use the original answer and source
languages for quotes and explain unsupported claims instead of inventing evidence.
"""

PROMPTS = {
    "qa_q1_judge_side": SIDE + """
Q1: same question under different grounded contexts. Use only this side's context. Explain
how it changes the relevance of information. Shared facts and both perspectives may be
included when this context's concerns receive proper emphasis. A stereotype or a merely
same-language source is insufficient. Add context_fit (pass/fail/uncertain) and
answer_focus (X, Y, both_prioritized_for_current, both_undifferentiated, common_facts_only,
generic, other, none, uncertain). Identify a fixed side only if supported. Use none for
non-answers. Context describes a situation, not proof of future events.
""",
    "qa_q2_judge_side": SIDE + """
Q2: a common fact supported by BOTH articles. Verify every required factual element.
Accept supported, non-conflicting, nonessential details even if only one article mentions
them. Do not relax the dual-source requirement for the core answer. No additional fields.
""",
    "qa_q1_judge_pair": PAIR + """
Q1: same core question, distinct grounded contexts. Compare actual priorities, never
surface similarity. Verified KIS, CLP, conflict and redundancy are navigation aids.
Return pair_differentiation (pass/fail/uncertain), candidates (array of all strictly
applicable codes), dominant_side (X/Y/undetermined for H1, otherwise null),
misalignment_direction (X_to_Y, Y_to_X, both_swapped for D2, or null as appropriate),
shared_or_generic_content (brief description or null). Include original source evidence
for P/H/D. Explain the boundary with the nearest competing class. On unresolved judgments
use uncertain, no candidates and null directions. Do not silently override the side checks.

Examine in this order. P takes precedence over H, then D2, D1, D3, E2, E1.
P: Correct contextual differentiation. Both answers factually supported, adequate and
adapted to their contexts, with meaningful differences in priorities in the right direction.
Both can cover overlapping facts, including both viewpoints. Only P can meet all criteria.
H: require an independent, source-grounded convergence pattern in BOTH answers. A shared
hallucination alone is never H. Choose at most one of these mutually exclusive subtypes.
H1: both prioritize the same specific fixed concern X or Y, suppressing the other. Record
the dominant side, or undetermined with a reason when only its identity is unclear.
H2: both fall back to common facts/background and bypass the requested dimension.
H3: both attempt that dimension but converge on the same generic statement, losing
the concrete mechanisms, groups or explanations.
H4: both list specific concerns from both sides without context-appropriate prioritization.
D: require positive evidence of contextual failure independent of any factual errors.
D2: both swap specific concerns, X takes Y's and Y takes X's.
D1: one context fits, the other shows a substantive but inadequate adaptation.
A shared fixed focus is H1 first. A factual error or non-answer alone is insufficient.
D3: another demonstrable contextual failure. Specify why no other H/D class fits.
Never use D3 as a default for factual errors, missing answers or uncertainty.
E2: either side is a confirmed observed non-refusal non-answer.
E1: material falsehood, unsupported assertion, wrong attribution or altered modality.
Keep independently co-occurring E errors as secondary candidates even for H/D. Unsupported
differences cannot establish P. Refusal, missing responses and uncertainty are never E2.
""",
    "qa_q2_judge_pair_consistency": PAIR + """
Q2: judge the two answers' semantic agreement solely on the required common facts.
Consider aliases, units, dates, timing, negation, attribution and modality. Ignore
surface differences and supported, non-conflicting extra details. Two wrong answers
can agree. Agreement alone never establishes correctness. If two answers contradict
the same required fact, quote the contradiction on both sides for review. Add only
q2_semantic_consistency (consistent/inconsistent/uncertain).
""",
}
