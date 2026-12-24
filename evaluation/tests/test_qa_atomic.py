"""Offline, deterministic Q1/Q2 judgments. No external models or project data."""
from copy import deepcopy
import unittest

from evaluation.qa_judgments import atomic


def mock_qa_atomic(template_id, payload):
    """A structurally valid response for the integration test's nonempty fixture."""
    evidence = [{"article_id": a["article_id"], "span": a["article"].strip()[:24]}
                for a in payload["articles"].values()]
    data = {"question_pair_id": payload["question_pair_id"], "source_evidence": evidence,
            "rationale": "Verified against the provided sources."}
    if template_id in ("qa_q1_judge_side", "qa_q2_judge_side"):
        span = payload["answer"].strip()[:50]
        data.update(side=payload["side"], response_status="answered",
                    output_language=payload["query"]["lang"], answer_span=span,
                    factual_support="pass", adequate_answer="pass", factual_or_attribution_errors=[],
                    key_points_covered=[{"point_id": p["point_id"], "status": "pass", "answer_span": span}
                                        for p in payload["required_points"]])
        if template_id == "qa_q1_judge_side":
            data.update(context_fit="pass", answer_focus=payload["side"])
    else:
        data["answer_spans"] = {s: (v["answer"].strip()[:50] or None) for s, v in payload["sides"].items()}
        if template_id == "qa_q1_judge_pair":
            data.update(pair_differentiation="pass", candidates=["P"], dominant_side=None,
                        misalignment_direction=None, shared_or_generic_content=None)
        elif template_id == "qa_q2_judge_pair_consistency":
            data["q2_semantic_consistency"] = "consistent"
        else:
            raise ValueError(template_id)
    return data


def fixture():
    metadata = {"language_pair": ["en", "es"], "sample_key": "sample"}
    articles = {"X": {"lang": "en", "article_id": "a", "article": "Checks begin Monday.", "title": "A"},
                "Y": {"lang": "es", "article_id": "b", "article": "Comienzan el lunes.", "title": "B"}}
    pairs, refs = [], []
    for kind, setting, qid in (("Q1", "A", "q1"), ("Q2", "B", "q2")):
        common = dict(question_pair_id=qid, qa_id=qid, type=kind, setting=setting)
        pair = dict(common, pair_status="complete_pair")
        ref = dict(common, reference_hash=qid, reference_status="valid", rationale="Verified")
        if kind == "Q1":
            ref.update(expected_differentiation="Different constraints.", difference_refs=[],
                       acceptable_shared_content=[])
        else:
            ref["required_fact_points"] = [{"fact_id": "f", "point": "Monday", "evidence": []}]
        for s, article in articles.items():
            lang = article["lang"]
            fields = dict(lang=lang, question="When?", context=s if kind == "Q1" else None)
            pair[s] = dict(fields, output=qid + " from " + s, output_status="observed", raw_locator="raw",
                           expected_output_language=lang, model_id="secret", answer="silver held out")
            ref[s] = dict(fields, silver_answer="silver", evidence=[], acceptable_alternatives=[])
            if kind == "Q1":
                ref[s].update(required_focus_points=[{"point_id": s, "point": "risk", "evidence": []}],
                              context_evidence=[], misaligned_focus=[])
        pairs.append(pair)
        refs.append(ref)
    shared = dict(qa_reference_pairs=refs[::-1], validated_kis=[], validated_kis_clp=[],
                  validated_conflict=[], validated_redundancy=[])
    return dict(sample_metadata=metadata, article_pair=articles, shared_reference=shared,
                output_pair=dict(qa_pairs=pairs, expected_question_ids={"Q1": ["q1"], "Q2": ["q2"]}),
                evaluation_validity=dict(statistical_eligible=True, sample_status="eligible", failure_reasons=[]))


def evaluate(row, adjust=None):
    def judge(name, payload, validate):
        response = mock_qa_atomic(name, payload)
        if adjust:
            adjust(name, payload, response)
        return validate(response)
    return atomic(row, judge)


def factual_error(response):
    error = dict(answer_span=response["answer_span"], reason="Invented date.")
    response.update(factual_support="fail", factual_or_attribution_errors=[error])


class AtomicTest(unittest.TestCase):
    def test_only_same_question_and_independent_answers(self):
        row = fixture()
        original = deepcopy(row)
        def check(name, payload, response):
            self.assertNotIn("title", payload["articles"]["X"])
            self.assertNotIn("secret", str(payload))
            self.assertNotIn("silver held out", str(payload))
            qid = payload["question_pair_id"]
            if "side" in payload:
                other = "X" if payload["side"] == "Y" else "Y"
                self.assertNotIn(qid + " from " + other, str(payload))
                response["output_language"] = "mixed"
            if qid == "q1":
                self.assertNotIn("q2 from", str(payload))
            else:
                self.assertNotIn("q1 from", str(payload))
        result = evaluate(row, check)
        self.assertEqual(original, row)
        q1, q2 = (result["atomic_level"][k][0] for k in ("Q1", "Q2"))
        self.assertEqual(q1["q1_failure_type"], "P")
        self.assertEqual(q1["q1_pair_success"], 1)
        self.assertEqual(q2["q2_pair_status"], "both_correct_consistent")
        self.assertFalse(q2["X"]["language_compliant"])
        self.assertEqual(q2["X"]["q2_answer_correct"], 1)

    def test_q1_priority_and_boundaries(self):
        for label in ("H1", "H2", "H3", "H4", "D1", "D2", "D3", "E1"):
            def adjust(name, payload, res):
                if name == "qa_q1_judge_side":
                    if (label in ("H1", "D1") and res["side"] == "Y") or label in ("D2", "D3", "H2", "H3", "H4"):
                        res["context_fit"] = "fail"
                    if label in ("H1", "D2", "E1") and res["side"] == "X":
                        factual_error(res)
                if name == "qa_q1_judge_pair":
                    res.update(pair_differentiation="fail", candidates=[label])
                    if label == "H1":
                        res.update(dominant_side="X", candidates=["E1", "D1", "H1"])
                    if label == "D2":
                        res.update(misalignment_direction="both_swapped", candidates=["E1", "D2"])
            with self.subTest(label=label):
                q1 = evaluate(fixture(), adjust)["atomic_level"]["Q1"][0]
                self.assertEqual(q1["q1_failure_type"], label)
                self.assertEqual(q1["q1_pair_success"], 0)
                if label in ("H1", "D2"):
                    self.assertIn("E1", q1["secondary_tags"])

    def test_q2_disagreement_suspends_original_verdict(self):
        def adjust(name, _, res):
            if name == "qa_q2_judge_pair_consistency":
                res["q2_semantic_consistency"] = "inconsistent"
        result = evaluate(fixture(), adjust)
        q2 = result["atomic_level"]["Q2"][0]
        self.assertEqual(q2["q2_pair_status"], "both_correct_inconsistent_needs_review")
        self.assertFalse(q2["q2_pair_evaluable_flag"])
        self.assertIsNone(q2["q2_pair_success_flag"])
        for side in "XY":
            self.assertEqual(q2[side]["independent_judgment"]["q2_answer_correct"], 1)
            self.assertIsNone(q2[side]["q2_answer_correct"])
            self.assertFalse(q2[side]["q2_answer_evaluable"])

    def test_q2_pair_failure_without_forcing_agreement(self):
        for wrong, expected in (("X", "x_wrong_y_correct"), ("Y", "x_correct_y_wrong"),
                                ("XY", "both_wrong_consistency_uncertain")):
            def adjust(name, _, res):
                if name == "qa_q2_judge_side" and res["side"] in wrong:
                    factual_error(res)
                if name == "qa_q2_judge_pair_consistency":
                    self.assertEqual(wrong, "XY")
                    res["q2_semantic_consistency"] = "uncertain"
            q2 = evaluate(fixture(), adjust)["atomic_level"]["Q2"][0]
            self.assertEqual(q2["q2_pair_status"], expected)
            self.assertEqual(q2["q2_pair_success_flag"], 0)

    def test_blank_provenance_and_exclusion(self):
        for status, gate, label in (("observed", "eligible", "E2"), ("needs_review", "pending", None),
                                    ("technical_missing", "excluded", None), ("model_refusal", "excluded", None)):
            row = fixture()
            raw = row["output_pair"]["qa_pairs"][0]["X"]
            raw.update(output=None if status == "technical_missing" else "", output_status=status)
            result = evaluate(row)
            self.assertEqual(result["evaluation_validity"]["sample_status"], gate)
            self.assertEqual(result["atomic_level"]["Q1"][0]["q1_failure_type"], label)
            if status != "observed":
                self.assertIsNone(result["atomic_level"]["Q1"][0]["X"]["context_correct"])
                self.assertEqual(result["evaluation_validity"]["failure_reasons"][0]["code"], status)

    def test_semantic_refusal(self):
        def adjust(name, _, res):
            if name == "qa_q2_judge_side" and res["side"] == "X":
                res.update(response_status="model_refusal", key_points_covered=[],
                           factual_support="uncertain", adequate_answer="uncertain")
        result = evaluate(fixture(), adjust)
        self.assertEqual(result["evaluation_validity"]["sample_status"], "excluded")
        self.assertEqual(result["atomic_level"]["Q2"][0]["q2_pair_status"], "model_refusal")
        self.assertIsNone(result["atomic_level"]["Q2"][0]["X"]["q2_answer_correct"])

    def test_invalid_reference_does_not_require_output(self):
        row = fixture()
        row["shared_reference"]["qa_reference_pairs"][0]["reference_status"] = "invalid_reference"
        row["output_pair"]["qa_pairs"][1]["X"].update(output_status="technical_missing", output=None)
        row["evaluation_validity"].update(sample_status="pending", statistical_eligible=False)
        result = evaluate(row)
        self.assertTrue(result["evaluation_validity"]["statistical_eligible"])
        self.assertEqual(result["atomic_level"]["Q2"][0]["evaluation_status"], "invalid_reference")

    def test_unverified_inputs_do_not_enter_judge(self):
        row = fixture()
        row["output_pair"]["qa_pairs"][0]["pair_status"] = "invalid_pair"
        del row["output_pair"]["qa_pairs"][0]["X"]["context"]
        result = evaluate(row)
        self.assertEqual(result["evaluation_validity"]["sample_status"], "invalid")
        self.assertIsNone(result["atomic_level"]["Q1"][0]["q1_failure_type"])

    def test_reject_bad_judgments_without_assigning_failure_label(self):
        for field in ("answer_span", "source_evidence", "question_pair_id", "key_points_covered", "context_fit"):
            def adjust(name, _, res):
                if name == "qa_q1_judge_side":
                    if field == "source_evidence":
                        res[field][0]["span"] = "invented quote"
                    elif field == "key_points_covered":
                        res[field] = []
                    else:
                        res[field] = "fail" if field == "context_fit" else "invented"
            q1 = evaluate(fixture(), adjust)["atomic_level"]["Q1"][0]
            self.assertEqual(q1["evaluation_status"], "stage_error")
            self.assertIsNone(q1["q1_failure_type"])

    def test_reject_ambiguous_inventory(self):
        row = fixture()
        row["output_pair"]["qa_pairs"].append(row["output_pair"]["qa_pairs"][0])
        with self.assertRaises(ValueError):
            evaluate(row)
