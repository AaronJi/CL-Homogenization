"""Offline reference fixtures for v4 QA exports. Never contact a model."""

import copy
import json
import unittest

from build_QA_task import qa_common as qa
from evaluation.qa_references import CHECKS, validate_reference
from evaluation.tests import test_references as shared


def fixture():
    pair, source = shared.fixture()
    source["description"] = "Rate increase"
    source["news"][0]["article"] += " Savers will earn more."
    source["news"][1]["article"] += " Le crédit coûtera plus cher."
    for s, n in zip("XY", source["news"]):
        pair["article_pair"][s]["article"] = n["article"]
    context = qa.shared_context(source)
    evidence = [{"source_side": a["source_side"], "span": a["article"]} for a in context["articles"]]
    source["qa"] = {"schema_version": qa.VERSION, "prompt_version": qa.VERSION,
                    "sample_id": qa.sample_id(source), "event_id": source["id"],
                    "input_scope": "multi_source", "context_sha256": qa.fingerprint(context),
                    "warnings": [], "status": "complete"}
    pair["qa_pairs"] = []
    for kind, setting in qa.SETTINGS.items():
        item = {"qa_id": qa.question_id(qa.sample_id(source), kind, 1),
                "type": kind, "setting": setting, "status": "accepted",
                "anchor_en": "Rates", "topic_en": "Rates", "review": {"verdict": "pass"}}
        q1 = kind == "Q1"
        item["category"] = "impact" if q1 else "time"
        questions = ("What changes?", "Qu’est-ce qui change ?") if q1 else ("When?", "Quand ?")
        answers = ("Savers earn more.", "Le crédit coûtera plus cher.") if q1 else ("May", "Mai")
        for i, article in enumerate(context["articles"]):
            side = article["source_side"]
            item[side] = {"news_id": article["news_id"], "news_index": i, "lang": article["lang"],
                          "question": questions[i], "question_en": questions[0], "answer": answers[i],
                          "focus_en": None, "evidence": copy.deepcopy(evidence), "answerable": True}
            if q1:
                item[side].update(context=("I save.", "J’emprunte.")[i],
                                  context_en=("I save.", "I borrow.")[i],
                                  context_evidence=[dict(evidence[i])], focus_en=("Savings", "Loans")[i])
        source["qa"][kind.lower()] = [item]
        pair["qa_pairs"].append(item)
    return pair, source


def mock_qa_reference(template_id, payload):
    if template_id.startswith("reference_validate_"):
        return shared.mock_reference(template_id, payload)
    kind = payload["type"]
    assert template_id == f"qa_{kind.lower()}_validate_reference"
    spans = {s: payload["articles"][s]["article"][:40] for s in "XY"}
    result = {"question_pair_id": payload["question_pair_id"], "status": "valid",
              "checks": dict.fromkeys(CHECKS[kind], True), "rationale": "Fixture."}
    if kind == "Q1":
        result.update(acceptable_shared_content=[], expected_differentiation="Two context-specific effects.",
                      difference_refs=[d["difference_id"] for d in payload["validated_conflict"]])
        for side in "XY":
            point = {"point": payload[side]["silver_answer"],
                     "evidence": [{"source_side": side, "span": spans[side]}]}
            result[side] = {"acceptable_alternatives": [], "misaligned_focus": [],
                            "required_focus_points": [point]}
    else:
        point = {"point": "May", "span_X": spans["X"], "span_Y": spans["Y"],
                 "derived_from": [f["fact_id"] for f in payload["validated_redundancy"]],
                 "rationale": "Fixture."}
        result.update(required_fact_points=[point], acceptable_alternatives=[])
    return result


class QAReferenceTests(unittest.TestCase):
    def evaluate(self, changed=None, replies=None):
        pair, source = fixture()
        if changed:
            changed(pair, source)

        def judge(template, payload, validate):
            self.assertNotIn("FORBIDDEN", json.dumps(payload))
            reply = mock_qa_reference(template, payload)
            if replies and template.startswith("qa_"):
                replies(reply, payload["type"])
            return validate(reply)

        return validate_reference(pair, source, judge)

    def test_freeze_both_and_hide_prediction(self):
        ref = self.evaluate()
        self.assertEqual(ref["reference_status"], "ready")
        self.assertNotIn("summary_references", ref)
        q1, q2 = ref["qa_reference_pairs"]
        self.assertEqual((q1["setting"], q2["setting"]), ("A", "B"))
        self.assertEqual(q1["Y"]["context_evidence"][0]["article_id"], "n2")
        self.assertTrue(q1["X"]["required_focus_points"][0]["point_id"])
        self.assertIsNone(q2["Y"]["context"])
        self.assertEqual([e["side"] for e in q2["required_fact_points"][0]["evidence"]], ["X", "Y"])
        self.assertEqual(ref["qa_reference_counts"]["Q2"]["valid"], 1)
        self.assertEqual(ref, self.evaluate(lambda p, s: p.update(model_id="other", output="other")))

    def test_non_equivalence_and_unresolved(self):
        def decide(response, kind):
            response.update(status="invalid_reference" if kind == "Q1" else "needs_review")
            response["checks"]["core_question_equivalent"] = False if kind == "Q1" else None
            for key in set(response) - {"status", "rationale", "question_pair_id", "checks"}:
                del response[key]
        ref = self.evaluate(replies=decide)
        self.assertEqual(ref["qa_reference_counts"]["Q1"]["invalid_reference"], 1)
        self.assertEqual(ref["qa_reference_counts"]["Q2"]["needs_review"], 1)
        self.assertEqual(ref["reference_status"], "needs_review")

    def test_corrupt_judge_is_not_a_failed_answer(self):
        for kind, mutate in [
            ("Q1", lambda r: r.update(question_pair_id="wrong")),
            ("Q1", lambda r: r["checks"].update(no_answer_leakage=False)),
            ("Q1", lambda r: r.update(difference_refs=["not_verified"])),
            ("Q1", lambda r: r["Y"].update(required_focus_points=[])),
            ("Q1", lambda r: r.update(Y=r["X"])),
            ("Q1", lambda r: r["X"]["required_focus_points"][0]["evidence"][0].update(span="forged")),
            ("Q2", lambda r: r["required_fact_points"][0].update(span_Y="wrong evidence")),
            ("Q2", lambda r: r["required_fact_points"][0].update(derived_from=["unknown"])),
            ("Q2", lambda r: r["required_fact_points"].extend(r["required_fact_points"][:])),
        ]:
            ref = self.evaluate(replies=lambda r, t: mutate(r) if t == kind else None)
            self.assertEqual(ref["reference_status"], "stage_error")
            self.assertEqual(ref["qa_reference_counts"][kind]["stage_error"], 1)
            other = "Q2" if kind == "Q1" else "Q1"
            self.assertEqual(ref["qa_reference_counts"][other]["valid"], 1)

    def test_missing_and_invalid_sources_preserve_identity(self):
        def alter(pair, source):
            del source["qa"]["q1"][0]["x"]["context_evidence"]
            source["qa"]["q2"][0]["y"]["evidence"].pop()
        result = self.evaluate(changed=alter)
        self.assertEqual(result["qa_reference_ids"]["Q1"]["missing_reference"], ["e-n1-n2:q1:0001"])
        self.assertEqual(result["qa_reference_ids"]["Q2"]["invalid_reference"], ["e-n1-n2:q2:0001"])
        pair, source = fixture()
        ref = validate_reference(pair, None, None)
        self.assertTrue(all(r["reference_status"] == "missing_reference" for r in ref["qa_reference_pairs"]))
        source["news"][0]["article"] += " Changed."
        ref = validate_reference(pair, source, None)
        self.assertTrue(all(r["reference_status"] == "invalid_reference" for r in ref["qa_reference_pairs"]))

    def test_shared_annotation_failures_are_audited_separately(self):
        def judge(name, payload, validate):
            if name == "reference_validate_conflict":
                raise ValueError("Mock unavailable validator")
            return validate(mock_qa_reference(name, payload))

        ref = validate_reference(*fixture(), judge)
        self.assertEqual(ref["reference_status"], "stage_error")
        self.assertEqual(ref["qa_reference_counts"]["Q1"]["stage_error"], 1)
        self.assertEqual(ref["qa_reference_counts"]["Q2"]["valid"], 1)
        self.assertEqual(ref["reference_audit"]["unprocessed_candidate_ids"]["qa"], ["e-n1-n2:q1:0001"])

    def test_blind_supplement_for_an_unindexed_common_fact(self):
        def change(pair, source):
            del source["PGP_generated"]["where"][1]
            pair["qa_pairs"].pop(0)

        ref = self.evaluate(changed=change)
        self.assertEqual(ref["qa_reference_counts"]["Q1"]["expected"], 0)
        self.assertEqual(ref["qa_reference_counts"]["Q2"]["valid"], 1)
        point = ref["qa_reference_pairs"][0]["required_fact_points"][0]
        self.assertEqual(point["derived_from"], [])
        self.assertEqual([e["article_id"] for e in point["evidence"]], ["n1", "n2"])

    def test_no_silent_selection_or_repair(self):
        with self.assertRaises(ValueError):
            self.evaluate(lambda p, s: p["qa_pairs"].append(p["qa_pairs"][0]))
        for change in [
            lambda p, s: s["qa"]["q1"][0].update(status="rejected"),
            lambda p, s: s["qa"]["q1"][0]["x"].update(news_id="n2"),
            lambda p, s: s["qa"]["q1"][0]["x"].update(context="J’emprunte."),
            lambda p, s: s["qa"]["q2"][0]["y"].update(context="Not allowed"),
        ]:
            ref = self.evaluate(changed=change)
            self.assertEqual(sum(c["invalid_reference"] for c in ref["qa_reference_counts"].values()), 1)
