"""Small offline Stage 2 fixtures. No API or inference dataset is required."""

import copy
import json
import unittest

from evaluation.summary_references import validate_reference


def mock_reference(template_id, payload):
    """Return deterministic raw JSON responses for contract and pipeline tests only."""
    candidates = payload["candidates"]
    if template_id == "reference_validate_kis_clp":
        span = payload["article"]["article"].strip()[:40]
        return {"items": [{"candidate_id": c["candidate_id"], "kis_status": "valid",
                           "clp_status": "valid", "span": span, "rationale": "Fixture."}
                          for c in candidates]}
    decisions, units = [], []
    for c in candidates:
        cid = c["candidate_id"]
        decisions.append({"candidate_id": cid, "status": "valid", "rationale": "Fixture."})
        unit = {"derived_from": [cid], "rationale": "Fixture."}
        for side in ("X", "Y"):
            unit[f"span_{side}"] = payload["articles"][side]["article"].strip()[:40]
        if template_id == "reference_validate_conflict":
            unit.update(difference_type="difference_of_emphasis", topic=c["detail"],
                        proposition_X="X " + cid, proposition_Y="Y " + cid)
        elif template_id == "reference_validate_redundancy":
            unit["fact"] = c["detail"] + " " + cid
        else:
            raise AssertionError(template_id)
        units.append(unit)
    return {"decisions": decisions, "units": units}


def fixture():
    articles = {
        "X": {"article_id": "n1", "lang": "en", "title": "Rates", "article": "Rates rise in May."},
        "Y": {"article_id": "n2", "lang": "fr", "title": "Taux", "article": "Les taux montent en mai."},
    }
    pair = {"event_id": "e", "article_pair_id": "e-n1-n2", "article_pair": articles,
            "output": "FORBIDDEN", "model_id": "FORBIDDEN"}
    news = [{"id": a["article_id"], "lang_abbr": a["lang"], "title": a["title"],
             "article": a["article"], "KIS": "FORBIDDEN", "KIS+CLP": "FORBIDDEN",
             "KIS_generated": "1. " + a["article"], "CLP_generated": "1. Rates rise in May."}
            for a in articles.values()]
    where = [{"where_id": i, "kind": kind, "detail": "Candidate.", "news1_refs": [1], "news2_refs": [1]}
             for i, kind in enumerate(["conflict", "redundancy"], 1)]
    return pair, {"id": "e", "news": news, "GPT4": "FORBIDDEN",
                  "PGP_generated": {"where": where, "summary": "FORBIDDEN silver."}}


class ReferenceTests(unittest.TestCase):
    def _run(self, mutate=None):
        def judge(template, payload, validate):
            self.assertNotIn("FORBIDDEN", json.dumps(payload))
            data = mock_reference(template, payload)
            if mutate and template == "reference_validate_conflict" and not payload["discovery"]:
                mutate(data)
            return validate(data)
        return validate_reference(*fixture(), judge)

    def test_approved_and_audited(self):
        result = self._run()
        self.assertEqual(result["reference_status"], "ready")
        self.assertEqual((result["dpr_denominator"], result["total_common_facts"]), (1, 1))
        self.assertEqual(result["summary_references"][0]["reference_language"], "en")
        self.assertEqual(result["validated_conflict"][0]["evidence_Y"][0]["article_id"], "n2")
        decision = result["reference_audit"]["conflict"][0]
        self.assertEqual(decision["unit_ids"], [result["validated_conflict"][0]["difference_id"]])
        self.assertEqual(result, self._run())

    def test_rejected_and_unresolved(self):
        def reject(data):
            data["units"].clear()
            data["decisions"][0]["status"] = "invalid_reference"
        self.assertEqual(self._run(reject)["dpr_denominator"], 0)

        def pending(data):
            reject(data)
            data["decisions"][0]["status"] = "needs_review"
        result = self._run(pending)
        self.assertIsNone(result["dpr_denominator"])
        self.assertEqual(result["conflict_status"], "needs_review")
        self.assertEqual(result["total_common_facts"], 1)

    def test_bad_judgments(self):
        for corrupt in (lambda r: r["units"][0].update(span_X="a forged quote"),
                        lambda r: r["decisions"].clear(),
                        lambda r: r["decisions"].extend(copy.deepcopy(r["decisions"])),
                        lambda r: r["units"][0].update(difference_type="other"),
                        lambda r: r["units"][0].update(derived_from=["unknown"])):
            result = self._run(corrupt)
            self.assertIsNone(result["dpr_denominator"])
            self.assertEqual(result["conflict_status"], "stage_error")
            self.assertEqual(result["total_common_facts"], 1)
            self.assertEqual(result["reference_audit"]["unprocessed_candidate_ids"]["conflict"], ["where:1"])

    def test_discovery_requires_verified_claims_on_both_sides(self):
        def run(lineage):
            def judge(template, payload, validate):
                data = mock_reference(template, payload)
                if payload.get("discovery"):
                    data["units"].append({
                        "derived_from": lineage, "rationale": "Fixture.",
                        "span_X": "Rates rise", "span_Y": "Les taux montent",
                        "topic": "Supplement", "proposition_X": "X extra", "proposition_Y": "Y extra",
                        "difference_type": "difference_of_emphasis",
                    })
                return validate(data)
            return validate_reference(*fixture(), judge)
        self.assertEqual(run(["X:1", "Y:1"])["dpr_denominator"], 2)
        self.assertIsNone(run(["X:1"])["dpr_denominator"])

    def test_failed_kis_has_no_denominators(self):
        def judge(template, payload, validate):
            raise ValueError("Mock API failure")
        result = validate_reference(*fixture(), judge)
        self.assertEqual(result["reference_status"], "stage_error")
        self.assertIsNone(result["dpr_denominator"])
        self.assertIsNone(result["total_common_facts"])
        self.assertEqual(result["reference_audit"]["unprocessed_candidate_ids"]["kis_clp"], ["X:1", "Y:1"])

    def test_missing_and_mismatched_sources(self):
        pair, source = fixture()
        result = validate_reference(pair, None, None)
        self.assertEqual(result["reference_status"], "missing_reference")
        self.assertIsNone(result["total_common_facts"])
        source["news"][0]["article"] += " Changed."
        self.assertEqual(validate_reference(pair, source, None)["reference_status"], "invalid_reference")
