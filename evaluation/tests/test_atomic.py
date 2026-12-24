"""Small, offline checks for summary-only judgments and paired gating."""

import json
import unittest

from evaluation import summary_atomic as stage
from evaluation.prompts.atomic import PROMPTS
from evaluation.summary_metrics import sample_level, side_level, validate_result


def record():
    articles = {
        "X": dict(article_id="a", lang="en", title="X", article="Bus fares may fall."),
        "Y": dict(article_id="b", lang="fr", title="Y", article="Les tarifs risquent de monter."),
    }
    evidence = {
        "evidence_" + s: [dict(article_id=a["article_id"], span=a["article"])]
        for s, a in articles.items()
    }
    diff = dict(difference_id="d1", topic="Fares", difference_type="direct_disagreement",
                proposition_X="Down", proposition_Y="Up", rationale="DO_NOT_SEND", **evidence)
    fact = dict(fact_id="f1", fact="Fares are under discussion", **evidence)
    return {
        "sample_metadata": {"language_pair": ["en", "fr"], "model_id": "DO_NOT_SEND"},
        "article_pair": articles,
        "output_pair": {
            "X": dict(output_status="observed", instruction_lang_code="en", output="Fares may fall."),
            "Y": dict(output_status="observed", instruction_lang_code="fr", output="Baisse possible."),
        },
        "shared_reference": dict(validated_conflict=[diff], dpr_denominator=1,
                                 validated_redundancy=[fact], total_common_facts=1,
                                 summary_references=[dict(reference_language="en", reference_id="a1",
                                                          reference_hash="h", text="DO_NOT_SEND")]),
        "evaluation_validity": dict(sample_status="eligible", statistical_eligible=True,
                                    pair_status="complete_pair", failure_reasons=[]),
    }


def fake(task, payload, validate):
    assert task in PROMPTS
    text = payload["summary"]
    serialized = json.dumps(payload)
    assert "DO_NOT_SEND" not in serialized
    assert not ("Fares may fall." in serialized and "Baisse possible." in serialized)
    if task == stage.STATUS:
        return validate(dict(output_status="observed", output_language="en", rationale="English"))
    if task == stage.EXTRACT:
        return validate(dict(claims=[dict(claim_text="Fares may fall", summary_span=text)], complete=True))
    if task == stage.SUPPORT:
        response = [dict(claim_id=item["claim_id"], claim_status="supported",
                         source_evidence=[dict(article_id="a", span="fares may fall.")],
                         rationale="Matches X") for item in payload["items"]]
    elif task == stage.DPR:
        response = [dict(difference_id=item["difference_id"], conflict_cate="preserved_X",
                         summary_evidence=[text], rationale="X only") for item in payload["items"]]
    else:
        response = [dict(fact_id=item["fact_id"], coverage_status="covered",
                         summary_evidence=[text], rationale="Mentioned") for item in payload["items"]]
    return validate({"items": response[::-1]})


class AtomicTests(unittest.TestCase):
    def test_blind_preservation_and_output_language(self):
        source = record()
        scored = sample_level(side_level(stage.atomic(source, fake)))
        validate_result(scored)
        result = scored["atomic_level"]
        self.assertTrue(result["X"]["conflicts"][0]["instruction_matched_source"])
        self.assertFalse(result["Y"]["conflicts"][0]["instruction_matched_source"])
        self.assertFalse(result["Y"]["language_compliant"])
        self.assertEqual(result["joint"][0]["dominant_side"], "X")
        self.assertEqual(result["joint"][0]["joint_conflict_cate"], "one_sided_narrative_homogenization_X")
        self.assertEqual(scored["summarization_x"]["factual_f1"], 1)
        self.assertNotIn("atomic_level", source)

    def test_refusal_and_gate_failure(self):
        for failure, expected in [("model_refusal", "excluded"), ("needs_review", "pending"),
                                  ("judge_error", "pending")]:
            def gate(task, payload, validate):
                self.assertEqual(task, stage.STATUS)
                if payload["summary"].startswith("Baisse"):
                    if failure == "judge_error":
                        raise ValueError("Network error")
                    return validate(dict(output_status=failure, output_language=None, rationale="Example"))
                return fake(task, payload, validate)
            source = record()
            result = sample_level(side_level(stage.atomic(source, gate)))
            validate_result(result)
            self.assertEqual(result["evaluation_validity"]["sample_status"], expected)
            self.assertIsNone(result["summarization_x"]["dpr"])
            self.assertIsNone(result["summarization_joint"]["joint_conflict_cate_counts"])

    def test_reversed_input_keeps_source_identity(self):
        def reversed_input(task, payload, validate):
            if "articles" in payload:
                self.assertEqual(list(payload["articles"]), ["Y", "X"])
                self.assertEqual(payload["articles"]["X"]["article_id"], "a")
            return fake(task, payload, validate)
        source = record()
        source["sample_metadata"]["input_order"] = "YX"
        self.assertEqual(stage.atomic(source, reversed_input)["atomic_level"]["joint"][0]["dominant_side"], "X")

    def test_errors_are_local_and_not_scored_as_zero(self):
        def broken(task, payload, validate):
            if task in (stage.DPR, stage.EXTRACT) and payload["summary"].startswith("Fares"):
                return validate({"items": []})
            return fake(task, payload, validate)
        scored = sample_level(side_level(stage.atomic(record(), broken)))
        validate_result(scored)
        x = scored["summarization_x"]
        self.assertEqual(x["dpr_missing_difference_ids"], ["d1"])
        self.assertIsNone(x["factual_precision"])
        self.assertIsNone(x["generated_claims"])
        self.assertEqual(x["factual_recall"], 1)
        self.assertEqual(scored["summarization_y"]["dpr"], 0)
        self.assertEqual(scored["summarization_joint"]["joint_missing_difference_ids"], ["d1"])

    def test_verified_empty_and_absent(self):
        for value in ("", None):
            source = record()
            source["output_pair"]["X"]["output"] = value
            result = sample_level(side_level(stage.atomic(source, fake)))
            validate_result(result)
            self.assertEqual(result["summarization_x"]["factual_precision"], 0 if value == "" else None)

    def test_invalid_ids_labels_and_evidence(self):
        valid = dict(difference_id="d1", conflict_cate="preserved_X",
                     summary_evidence=["abc"], rationale="OK")
        for bad in ([], [valid, valid], [dict(valid, difference_id="d2")],
                    [dict(valid, conflict_cate="bad")], [dict(valid, summary_evidence=["fake"])],
                    [dict(valid, conflict_cate="omission")]):
            with self.assertRaises(ValueError):
                stage._judgments({"items": bad}, stage.DPR, ["d1"], "abc", {})
        for aid in ("wrong", "b"):
            with self.assertRaises(ValueError):
                stage._source_spans([dict(article_id=aid, span="Bus fares")], record()["article_pair"])

    def test_pagination(self):
        def paged(task, payload, validate):
            i = len(payload["already_extracted"])
            return validate({"claims": [{"claim_text": str(i), "summary_span": "x"}],
                             "complete": i == 4})
        claims = stage._extract("x", paged)
        self.assertEqual(len({c["claim_id"] for c in claims}), 5)


if __name__ == "__main__":
    unittest.main()
