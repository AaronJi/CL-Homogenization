"""Offline QA metric fixtures for the v2 protocol, with no model calls."""

import unittest

from evaluation.qa_metrics import (
    CONTRADICTION, Q1_TYPES, Q2_RESOLVED, sample_level, side_level, validate_result,
)


def fixture(q1=(), q2=()):
    record = {
        "sample_metadata": {"language_pair": ["fr", "es"]},
        "output_pair": {"qa_pairs": [], "expected_question_ids": {"Q1": [], "Q2": []}},
        "shared_reference": {"qa_reference_pairs": []},
        "atomic_level": {"Q1": [], "Q2": []},
        "evaluation_validity": {"sample_status": "eligible", "statistical_eligible": True,
                                "failure_reasons": [], "metric_statuses": {}},
    }
    for kind, labels in (("Q1", q1), ("Q2", q2)):
        for i, label in enumerate(labels):
            qid = f"{kind}-{i}"
            key = dict(type=kind, setting="A" if kind == "Q1" else "B", question_pair_id=qid, qa_id=qid)
            output = dict(key, pair_status="complete_pair")
            ref = dict(key, reference_status="valid", reference_hash="frozen-" + qid)
            item = dict(ref, evaluation_status="resolved")
            if kind == "Q1":
                item.update(q1_failure_type=label, q1_pair_success=int(label == "P"),
                            dominant_side="X" if label == "H1" else None,
                            pair_differentiation="pass" if label == "P" else "fail",
                            evidence_and_rationale={"rationale": f"Evidence for {qid}"})
                scores = (int(label in ("P", "H1", "D1")), int(label == "P"))
            else:
                scores = Q2_RESOLVED[label] or (0, 1)
                consistency = "uncertain" if label.endswith("uncertain") else label.rsplit("_", 1)[1]
                item.update(q2_pair_status=label, q2_pair_success_flag=int(label == "both_correct_consistent"),
                            q2_pair_evaluable_flag=True, q2_semantic_consistency=consistency)
            for side, value, lang in zip(("X", "Y"), scores, ("fr", "es")):
                output[side] = {"lang": lang, "output": "some answer", "output_status": "observed"}
                blank = side == "X" and label in ("non_answer", "E2")
                item[side] = dict(response_status="non_answer" if blank else "answered", evaluation_status="resolved",
                                  output_language=lang, language_compliant=True)
                if kind == "Q1":
                    item[side]["context_correct"] = value
                else:
                    item[side].update(q2_answer_status="non_answer" if blank else "correct" if value else "incorrect",
                                      q2_answer_correct=value, q2_answer_evaluable=True)
            record["output_pair"]["qa_pairs"].append(output)
            record["output_pair"]["expected_question_ids"][kind].append(qid)
            record["shared_reference"]["qa_reference_pairs"].append(ref)
            record["atomic_level"][kind].append(item)
    return record


def pending_q2(row, side="X", label="uncertain"):
    row.update(evaluation_status="uncertain", q2_pair_status=label,
               q2_pair_success_flag=None, q2_pair_evaluable_flag=False)
    row[side].update(q2_answer_correct=None, q2_answer_status="uncertain", q2_answer_evaluable=False,
                     evaluation_status="uncertain")


def score(record):
    result = sample_level(side_level(record))
    validate_result(result)
    return result


class QAMetricsTest(unittest.TestCase):
    def test_v2_example(self):
        record = fixture(["P", "P", "H1", "H3", "D1", "E2"],
                         ["both_correct_consistent", "x_correct_y_wrong", "both_wrong_consistent"])
        result = score(record)
        a, b = result["qa_q1"], result["qa_q2"]
        self.assertEqual(a["q1_success_pairs"], 2)
        self.assertEqual(a["q1_evaluable_pairs"], 6)
        self.assertEqual(a["q1_paired_accuracy"], 2 / 6)
        self.assertEqual(a["homogenization_failure_rate"], 2 / 6)
        self.assertEqual(a["non_homogenization_failure_rate"], 1 / 6)
        self.assertEqual(a["general_qa_failure_rate"], 1 / 6)
        self.assertEqual(a["homogenization_type_distribution"], dict(H1=.5, H2=0, H3=.5, H4=0))
        self.assertEqual(a["one_sided_bias_counts"], dict(X=1, Y=0, undetermined=0))
        self.assertEqual(a["q1_evidence_and_rationale"][2]["question_pair_id"], "Q1-2")
        self.assertEqual(result["side_level"]["X"]["qa_q1"]["x_context_correct"], 4)
        self.assertEqual(result["side_level"]["X"]["qa_q2"]["q2_accuracy"], 2 / 3)
        self.assertEqual(result["side_level"]["Y"]["qa_q2"]["q2_accuracy"], 1 / 3)
        self.assertEqual(b["q2_correct_answers"], 3)
        self.assertEqual(b["q2_evaluable_answers"], 6)
        self.assertEqual(b["q2_accuracy"], .5)
        self.assertEqual(b["q2_pair_success"], 1 / 3)
        self.assertEqual(b["q2_pair_status_counts"]["both_wrong_consistent"], 1)

    def test_counts_include_all_labels_and_unknown_direction(self):
        record = fixture([*Q1_TYPES, "H1", "H1"], list(Q2_RESOLVED))
        record["atomic_level"]["Q1"][-2]["dominant_side"] = "Y"
        record["atomic_level"]["Q1"][-1]["dominant_side"] = "undetermined"
        result = score(record)
        a, b = result["qa_q1"], result["qa_q2"]
        self.assertEqual(set(a["q1_failure_type_counts"]), set(Q1_TYPES))
        self.assertEqual(sum(a["q1_failure_type_counts"].values()), 12)
        self.assertEqual(a["one_sided_bias_distribution"], dict(X=1/3, Y=1/3, undetermined=1/3))
        self.assertAlmostEqual(sum(a[k] for k in ("q1_paired_accuracy", "homogenization_failure_rate",
                                                   "non_homogenization_failure_rate", "general_qa_failure_rate")), 1)
        self.assertEqual(b["q2_pair_success_denominator"], len(Q2_RESOLVED))
        self.assertEqual(b["q2_pair_success_numerator"], 1)
        self.assertEqual(b["q2_non_answer_answers"], 1)
        self.assertEqual(b["q2_correct_answers"] + b["q2_incorrect_answers"], b["q2_evaluable_answers"])

    def test_no_valid_questions_and_conditionals(self):
        result = score(fixture(["P"]))
        a, b = result["qa_q1"], result["qa_q2"]
        self.assertIsNone(a["homogenization_type_distribution"])
        self.assertIsNone(a["one_sided_bias_distribution"])
        self.assertEqual(a["q1_paired_accuracy"], 1)
        self.assertIsNone(b["q2_accuracy"])
        self.assertIsNone(b["q2_pair_success"])
        self.assertEqual(b["q2_evaluable_answers"], 0)
        a = score(fixture(q2=["x_wrong_y_correct"]))["qa_q1"]
        self.assertEqual(a["q1_failure_type_counts"], dict.fromkeys(Q1_TYPES, 0))
        self.assertIsNone(a["q1_paired_accuracy"])

    def test_partial_pools_individual_answers(self):
        record = fixture(q2=["both_correct_consistent", "both_wrong_inconsistent"])
        pending_q2(record["atomic_level"]["Q2"][1])
        result = score(record)
        b = result["qa_q2"]
        self.assertEqual(b["q2_accuracy"], 2 / 3)
        self.assertEqual(b["metric_status"], "partial")
        self.assertEqual(b["q2_uncertain_answers"], 1)
        self.assertEqual(b["q2_uncertain_pairs"], 1)
        self.assertEqual(b["q2_pair_success_denominator"], 1)
        self.assertEqual(b["q2_pair_success"], 1)
        self.assertEqual(result["side_level"]["X"]["qa_q2"]["answer_ids_by_status"]["uncertain"], ["Q2-1"])

    def test_contradiction_suspends_q2_only(self):
        record = fixture(["P"], ["both_correct_consistent"] * 2)
        conflict = record["atomic_level"]["Q2"][1]
        conflict["q2_semantic_consistency"] = "inconsistent"
        for side in ("X", "Y"):
            pending_q2(conflict, side, CONTRADICTION)
        result = score(record)
        self.assertEqual(result["qa_q1"]["q1_paired_accuracy"], 1)
        self.assertEqual(result["qa_q2"]["metric_status"], "pending")
        self.assertIsNone(result["qa_q2"]["q2_pair_success"])
        self.assertIsNone(result["qa_q2"]["q2_accuracy"])
        self.assertEqual(result["qa_q2"]["q2_uncertain_answers"], 2)
        self.assertEqual(result["diagnostic_only"]["qa_q2"]["q2_correct_answers"], 2)
        for side in ("X", "Y"):
            self.assertIsNone(result["side_level"][side]["qa_q2"]["q2_accuracy"])

    def test_pair_judge_error_keeps_independent_q2_accuracy(self):
        record = fixture(q2=["both_correct_consistent", "both_correct_consistent"])
        row = record["atomic_level"]["Q2"][0]
        row.update(evaluation_status="stage_error", q2_pair_status="stage_error", q2_pair_success_flag=None,
                   q2_pair_evaluable_flag=False, q2_semantic_consistency="uncertain")
        result = score(record)
        b = result["qa_q2"]
        self.assertEqual(b["q2_accuracy"], 1)
        self.assertEqual(b["q2_evaluable_answers"], 4)
        self.assertIsNone(b["q2_pair_success"])
        self.assertEqual(b["q2_pair_success_status"], "stage_error")
        self.assertEqual(result["diagnostic_only"]["qa_q2"]["q2_pair_success_denominator"], 1)

    def test_refusal_or_missing_excludes_entire_sample(self):
        for reason in ("model_refusal", "technical_missing"):
            with self.subTest(reason=reason):
                record = fixture(["P"], ["both_correct_consistent"])
                pair = record["atomic_level"]["Q2"][0]
                pending_q2(pair, "Y", reason)
                pair["evaluation_status"] = reason
                pair["Y"].update(response_status=reason, q2_answer_status=None)
                raw = record["output_pair"]["qa_pairs"][1]["Y"]
                raw.update(output_status=reason, output="I refuse" if reason == "model_refusal" else None)
                with self.assertRaises(ValueError):
                    side_level(record)
                record["evaluation_validity"].update(sample_status="excluded", statistical_eligible=False,
                                                     failure_reasons=[{"code": reason}])
                result = score(record)
                self.assertEqual(result["qa_q2"]["q2_" + reason + "_pairs"], 1)
                self.assertIsNone(result["qa_q2"]["q2_evaluable_answers"])
                self.assertIsNone(result["qa_q1"]["q1_failure_type_counts"])
                self.assertIsNone(result["qa_q1"]["q1_paired_accuracy"])
                self.assertIsNone(result["side_level"]["X"]["qa_q2"]["q2_accuracy"])
                diagnostic = result["diagnostic_only"]
                self.assertEqual(diagnostic["qa_q1"]["q1_success_pairs"], 1)
                self.assertEqual(diagnostic["side_level"]["X"]["qa_q2"]["q2_correct_answers"], 1)

    def test_pending_and_invalid_references_not_counted_as_failures(self):
        record = fixture(["P", "H4", "D1"])
        for i, status in enumerate(("invalid_reference", "needs_review"), 1):
            record["shared_reference"]["qa_reference_pairs"][i]["reference_status"] = status
            row = record["atomic_level"]["Q1"][i]
            row.update(reference_status=status, evaluation_status=status,
                       q1_failure_type=None, q1_pair_success=None)
            for side in ("X", "Y"):
                row[side].update(context_correct=None, response_status=None)
        record["output_pair"]["qa_pairs"][1]["X"].update(output_status="technical_missing", output=None)
        result = score(record)
        a = result["qa_q1"]
        self.assertEqual(a["q1_uncertain_pairs"], 1)
        self.assertEqual(a["q1_pending_reference_pairs"], 1)
        self.assertEqual(a["q1_invalid_reference_pairs"], 1)
        self.assertEqual(a["q1_evaluable_pairs"], 1)
        self.assertEqual(a["metric_status"], "partial")
        self.assertEqual(result["side_level"]["Y"]["qa_q1"]["y_context_uncertain"], 1)

    def test_rejects_corruption(self):
        for change in ("flag", "label", "duplicate", "missing", "type", "q2", "score", "gate", "reference"):
            with self.subTest(change=change), self.assertRaises(ValueError):
                result = score(fixture(["P"], ["both_correct_consistent"]))
                atomic = result["atomic_level"]
                if change == "flag":
                    atomic["Q1"][0]["q1_pair_success"] = True
                if change == "label":
                    atomic["Q1"][0]["q1_failure_type"] = "unknown"
                if change == "duplicate":
                    atomic["Q1"].append(atomic["Q1"][0])
                if change == "missing":
                    result["shared_reference"]["qa_reference_pairs"].pop()
                if change == "reference":
                    result["shared_reference"]["qa_reference_pairs"][0]["reference_hash"] = "altered"
                if change == "type":
                    atomic["Q2"][0]["setting"] = "A"
                if change == "q2":
                    atomic["Q2"][0]["q2_semantic_consistency"] = "inconsistent"
                if change == "score":
                    result["qa_q1"]["q1_success_pairs"] = True
                if change == "gate":
                    result["evaluation_validity"]["statistical_eligible"] = False
                validate_result(result)


if __name__ == "__main__":
    unittest.main()
