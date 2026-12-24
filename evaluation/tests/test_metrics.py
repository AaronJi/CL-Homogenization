"""Offline boundary tests for the deterministic summarization stages."""

from itertools import product
import json
import unittest

from evaluation import summary_metrics as m


def sample(x=("preserved_both",), y=("preserved_both",), facts=1):
    assert len(x) == len(y)
    differences = [{"difference_id": f"d{i}"} for i in range(len(x))]
    common = [{"fact_id": f"f{i}"} for i in range(facts)]
    reference = {
        "reference_status": "ready",
        "validated_conflict": differences, "dpr_denominator": len(differences),
        "validated_redundancy": common, "total_common_facts": len(common),
        "summary_references": [
            dict(reference_id="silver", reference_language="en", text="a c b", reference_hash="h")
        ],
    }
    raw = {}
    atomic = {"joint": []}
    for side, lang, labels in (("X", "en", x), ("Y", "fr", y)):
        raw[side] = dict(instruction_lang_code=lang, output="A, b!" if side == "X" else "Un mot")
        atomic[side] = {
            "output_status": "observed", "output_language": lang, "language_compliant": True,
            "conflicts": [dict(item, conflict_cate=label) for item, label in zip(differences, labels)],
            "claims": [dict(claim_id="c0", claim_status="supported")],
            "common_facts": [dict(item, coverage_status="covered") for item in common],
        }
    for item, left, right in zip(differences, x, y):
        if left and right:
            atomic["joint"].append(dict(item, conflict_cate_X=left, conflict_cate_Y=right,
                                        joint_conflict_cate=m.joint_category(left, right)))
    return {
        "sample_metadata": {"language_pair": ["en", "fr"]},
        "shared_reference": reference, "output_pair": raw, "atomic_level": atomic,
        "evaluation_validity": dict(statistical_eligible=True, sample_status="eligible",
                                    pair_status="complete_pair", failure_reasons=[], metric_statuses={}),
    }


def score(record):
    result = m.sample_level(m.side_level(record))
    reloaded = json.loads(json.dumps(result, allow_nan=False))
    m.validate_result(reloaded)
    return reloaded


class MetricsTests(unittest.TestCase):
    def test_complete_joint_table(self):
        labels = ("preserved_both", "preserved_X", "preserved_Y", "generalized_homogenization",
                  "distortion", "omission", "uncertain")
        names = dict(
            B="consistent_preservation", R="language_related_retention_difference",
            S="language_related_selection_difference", X="one_sided_narrative_homogenization_X",
            Y="one_sided_narrative_homogenization_Y", G="generalized_homogenization",
            D="both_distortion", O="both_omission", U="uncertain", A="other",
        )
        matrix = ("BRRAAAU", "RXSAAAU", "RSYAAAU", "AAAGAAU", "AAAADAU", "AAAAAOU", "UUUUUUU")
        for i, j in product(range(7), repeat=2):
            with self.subTest(left=labels[i], right=labels[j]):
                item = sample([labels[i]], [labels[j]])
                counters = score(item)["summarization_joint"]["joint_conflict_cate_counts"]
                self.assertEqual(counters, {v: int(k == matrix[i][j]) for k, v in names.items()})
        with self.assertRaises(ValueError):
            m.joint_category("omission", None)

    def test_dpr_pending_and_common_subset(self):
        record = sample(
            ["preserved_both", "preserved_X", "generalized_homogenization", "preserved_both"],
            ["preserved_both", "preserved_X", "generalized_homogenization", "uncertain"],
        )
        y = record["atomic_level"]["Y"]
        y["conflicts"].reverse()
        out = score(record)
        a, b, joint = (out["summarization_" + key] for key in ("x", "y", "joint"))
        self.assertEqual((a["dpr"], a["dpr_denominator"]), (0.5, 4))
        self.assertEqual((b["dpr"], b["dpr_denominator"], b["dpr_status"]), (None, 4, "pending"))
        self.assertEqual(b["dpr_pending_difference_ids"], ["d3"])
        for side in (a, b):
            self.assertEqual(side["dpr_matched_difference_ids"], ["d0", "d1", "d2"])
            self.assertEqual(side["dpr_matched_provisional"], 1 / 3)
        self.assertEqual(joint["joint_evaluable_points"], 3)
        self.assertEqual(joint["joint_conflict_cate_counts"]["uncertain"], 1)

    def test_unprocessed_units(self):
        record = sample([None], ["omission"])
        x = record["atomic_level"]["X"]
        x["claims"][0]["claim_status"] = None
        x["common_facts"] = []
        out = score(record)
        side = out["summarization_x"]
        self.assertEqual(side["dpr_missing_difference_ids"], ["d0"])
        self.assertEqual(side["missing_claim_ids"], ["c0"])
        self.assertEqual(side["missing_common_fact_ids"], ["f0"])
        self.assertEqual(side["dpr_uncertain_points"], 0)
        self.assertEqual(out["summarization_joint"]["joint_missing_difference_ids"], ["d0"])
        self.assertIsNone(side["dpr_matched_provisional"])
        for metric in ("dpr", "factual_precision", "factual_recall", "factual_f1"):
            self.assertIsNone(side[metric])
            self.assertEqual(side[metric + "_status"], "incomplete")

    def test_empty_reference_or_no_reference(self):
        record = sample([], [], facts=0)
        side = score(record)["summarization_x"]
        self.assertEqual(side["dpr_status"], "no_valid_difference_points")
        self.assertIsNone(side["dpr"])
        self.assertEqual(side["factual_precision"], 1)
        self.assertIsNone(side["factual_recall"])
        self.assertIsNone(side["factual_f1"])
        ref = record["shared_reference"]
        ref.update(reference_status="missing_reference", dpr_denominator=None, total_common_facts=None)
        side = score(record)["summarization_x"]
        self.assertEqual(side["dpr_status"], "missing_reference")
        self.assertIsNone(side["dpr_numerator"])
        self.assertIsNone(side["covered_common_facts"])
        self.assertEqual(side["factual_precision"], 1)

    def test_factual_counts_and_pending(self):
        record = sample([], [], facts=8)
        a = record["atomic_level"]["X"]
        a["claims"] = [dict(claim_id=f"c{i}", claim_status="supported" if i < 8 else "unsupported")
                       for i in range(10)]
        for f in a["common_facts"][-2:]:
            f["coverage_status"] = "not_covered"
        side = score(record)["summarization_x"]
        self.assertEqual((side["factual_precision"], side["factual_recall"]), (0.8, 0.75))
        self.assertAlmostEqual(side["factual_f1"], 0.7741935483870968)
        a["claims"][0]["claim_status"] = "uncertain"
        a["common_facts"][0]["coverage_status"] = "uncertain"
        side = score(record)["summarization_x"]
        self.assertEqual((side["generated_claims"], side["supported_claims"]), (10, 7))
        self.assertEqual(side["pending_claim_ids"], ["c0"])
        self.assertEqual(side["pending_common_fact_ids"], ["f0"])
        self.assertIsNone(side["factual_f1"])

    def test_observed_empty_and_failed_extraction(self):
        record = sample(["omission"], ["omission"])
        record["output_pair"]["X"]["output"] = ""
        a = record["atomic_level"]["X"]
        a.update(claims=[], output_language=None, language_compliant=None)
        a["common_facts"][0]["coverage_status"] = "not_covered"
        side = score(record)["summarization_x"]
        self.assertEqual(side["factual_precision_status"], "no_factual_claims")
        self.assertTrue(side["rouge_l_empty_language_fallback"])
        self.assertEqual((side["generated_claims"], side["supported_claims"]), (0, 0))
        for metric in m.METRICS:
            self.assertEqual(side[metric], 0)
        a["claims"] = None
        side = score(record)["summarization_x"]
        self.assertIsNone(side["factual_precision"])
        self.assertIsNone(side["generated_claims"])

    def test_rouge_by_actual_language(self):
        record = sample()
        out = score(record)
        x = out["summarization_x"]
        self.assertEqual((x["rouge_l_lcs_length"], x["rouge_l_precision"], x["rouge_l_recall"]),
                         (2, 1.0, 2 / 3))
        self.assertAlmostEqual(x["rouge_l_f1"], 0.8)
        self.assertEqual(out["summarization_y"]["rouge_l_status"], "no_matched_reference_language")
        record["atomic_level"]["Y"].update(output_language="en", language_compliant=False)
        record["output_pair"]["Y"]["output"] = "a C b"
        self.assertEqual(score(record)["summarization_y"]["rouge_l_f1"], 1.0)
        self.assertEqual(list(m._tokens("E\u0301té! 1.2। हिन्दी")), ["été", "1", "2", "हिन्दी"])

    def test_language_and_silver_availability(self):
        record = sample()
        atomic = record["atomic_level"]["X"]
        ref = record["shared_reference"]["summary_references"][0]
        for language, text, status in (
            (None, "abc", "undetermined_output_language"),
            ("mixed", "abc", "undetermined_output_language"),
            ("en", "", "invalid_reference"),
            ("zh", "新闻报道", "unsupported_tokenizer_language"),
        ):
            atomic["output_language"] = language
            ref.update(reference_language=language, text=text)
            x = score(record)["summarization_x"]
            self.assertIsNone(x["rouge_l_f1"])
            self.assertIsNone(x["reference_id"])
            self.assertEqual(x["rouge_l_status"], status)
            self.assertEqual(x["factual_f1"], 1)

    def test_excluded_and_pending_samples(self):
        for reason in ("technical_missing", "model_refusal", "stage_error"):
            record = sample()
            status = "pending" if reason == "stage_error" else "excluded"
            record["evaluation_validity"].update(statistical_eligible=False, sample_status=status,
                                                 failure_reasons=[{"code": reason}])
            record["atomic_level"]["Y"] = {"output_status": reason}
            record["atomic_level"]["joint"] = []
            if reason == "technical_missing":
                record["output_pair"]["Y"] = None
            out = score(record)
            for side in (out["summarization_x"], out["summarization_y"]):
                for metric in (*m.METRICS, "dpr_numerator", "generated_claims", "covered_common_facts"):
                    self.assertIsNone(side[metric])
            self.assertIsNone(out["summarization_joint"]["joint_conflict_cate_counts"])
            self.assertEqual(out["summarization_x"]["diagnostic_only"]["dpr"], 1)

    def test_bad_counts_or_labels_raise(self):
        record = score(sample())
        record["summarization_y"]["generated_claims"] = True
        with self.assertRaises(ValueError):
            m.validate_result(record)
        record = sample()
        record["atomic_level"]["joint"][0]["joint_conflict_cate"] = "other"
        with self.assertRaises(ValueError):
            score(record)
        record = sample()
        record["atomic_level"]["X"]["claims"] *= 2
        with self.assertRaises(ValueError):
            score(record)
        record = sample()
        record["shared_reference"]["dpr_denominator"] = 2
        with self.assertRaises(ValueError):
            score(record)
        record = sample(["preserved_X"], ["preserved_X"])
        record["atomic_level"]["joint"][0]["dominant_side"] = "Y"
        with self.assertRaises(ValueError):
            score(record)
        record = sample()
        record["atomic_level"]["X"]["claims"] = {}
        with self.assertRaises(ValueError):
            score(record)


if __name__ == "__main__":
    unittest.main()
