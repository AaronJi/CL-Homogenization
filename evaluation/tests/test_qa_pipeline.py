"""Exercise the real QA command chain with an isolated OpenAI test double."""
from collections import Counter
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import yaml

from build_QA_task import create_test_data as build, export_qa, qa_common as qa
from evaluation import pipeline as p, qa_pairs
from evaluation.prompts import qa_atomic, qa_references
from evaluation.tests.shell_cli import assert_chain, assert_standalone_run, run_pipeline, run_stage
from evaluation.tests.test_qa_references import fixture, mock_qa_reference


class OfflineClient:
    def __init__(self, **kwargs):
        self.chat = SimpleNamespace(completions=self)

    def create(self, messages, **kwargs):
        templates = {**qa_references.PROMPTS, **qa_atomic.PROMPTS}
        name, = [k for k, prompt in templates.items() if messages[0]["content"].endswith(prompt)]
        data = json.loads(messages[1]["content"])
        assert "FORBIDDEN" not in str(data)
        if "articles" in data:
            assert all("title" not in article for article in data["articles"].values())
        if "article" in data:
            assert "title" not in data["article"]
        if name in qa_references.PROMPTS:
            assert "prediction:" not in str(data)
            reply = mock_qa_reference(name, data)
        else:
            from evaluation.tests.test_qa_atomic import mock_qa_atomic
            reply = mock_qa_atomic(name, data)
        with Path(os.environ["CALL_LOG"]).open("a", encoding="utf-8") as log:
            log.write(name + "\n")
        return SimpleNamespace(model="offline", id="mock", choices=[
            SimpleNamespace(message=SimpleNamespace(content=json.dumps(reply)), finish_reason="stop")])

    def close(self):
        pass


def export_rows(source):
    maps = list(map(build.load_mapping, ["instructions.json", "news_tag.json", "backgrounds_tag.json"]))
    context = qa.shared_context(source)
    for item in qa_pairs.selected_items(source):
        pair = export_qa.accepted_pair(source["qa"], item, context)
        template = build.load_template("news_pair_" + item["type"] + ".txt", item["type"], item["type"] == "Q1")
        for instance in export_qa.instances(pair):
            row = build.alpaca_record(instance, template, *maps)
            row["output"] = "prediction: " + instance["answer"]
            yield instance, row


class QAPipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="qa tests ")
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.raw = self.base / "inference.jsonl"
        self.ref = self.base / "enriched.jsonl"
        self.settings = self.base / "judge.yaml"
        self.config = self.base / "config.yaml"
        self.log = self.base / "calls.log"
        self.settings.write_text(yaml.safe_dump({
            "llm": {"model": "mock", "base_url": "http://127.0.0.1:1/v1"},
            "client": {"max_retries": 0}, "generation": {}}), encoding="utf-8")
        (self.base / "openai.py").write_text(
            "from evaluation.tests.test_qa_pipeline import OfflineClient as OpenAI\n", encoding="utf-8")
        self.options = dict(data_folder=str(self.base), data_files=[self.raw.name],
                            exp_configs=["joint_input,instruction_standard,FORBIDDEN"],
                            data_format="jsonl", sample_format="alpaca", eval_result_format="jsonl",
                            eval_result_folder=str(self.base / "results"), reference_data=str(self.ref))
        self.args = ["--task", "QA", "--config", str(self.config), "--settings", str(self.settings)]
        self.save_config()
        _, self.source = fixture()
        self.instances, self.rows = map(list, zip(*export_rows(self.source)))
        p.write_rows(self.ref, [self.source])
        p.write_rows(self.raw, reversed(self.rows))
        self.job, = p.jobs(p.parser("test").parse_args(self.args))

    def save_config(self):
        self.config.write_text(yaml.safe_dump({"QA": self.options}), encoding="utf-8")

    def cli(self, *args, expect=0):
        return run_pipeline(self, *args, expect=expect)

    def prepared(self):
        return list(qa_pairs.prepare(self.job, "test", Counter()))

    def test_independent_stages(self):
        assert_standalone_run(self)

    def test_six_stage_commands_and_checksums(self):
        dry = self.cli("--dry-run", "--limit", "1")
        self.assertFalse(self.job.result_folder.exists() or self.log.exists())
        assert_chain(self, self.cli(), range(1, 7))
        for stage, name in p.QA_SCRIPTS.items():
            self.assertIn(name, dry.stdout)
            self.assertIn(self.job.stem, self.job.artifact(stage).name)
            self.assertTrue(self.job.artifact(stage).is_file())
            manifest = p.read_json(self.job.manifest(stage))
            self.assertEqual((manifest["status"], manifest["task"], manifest["records"]),
                             ("complete", "qa", 1), manifest["counts"])
        result, = p.read_rows(self.job.artifact(6))
        self.assertEqual(result["sample_metadata"]["ordered_article_ids"], ["n1", "n2"])
        self.assertEqual(result["qa_q1"]["q1_paired_accuracy"], 1)
        self.assertEqual(result["qa_q2"]["q2_accuracy"], 1)
        self.assertEqual(result["qa_q2"]["q2_pair_success"], 1)
        self.assertEqual(result["qa_q2"]["q2_evaluable_answers"], 2)
        self.assertNotIn("summarization_joint", result)
        self.assertEqual(result["shared_reference"]["artifact_ref"]["sha256"], p.file_hash(self.job.artifact(2)))
        log = self.log.read_text()
        self.assertIn("Reusing", self.cli("--resume").stdout)
        for stage in (4, 5, 6):
            run_stage(self, stage)
        self.assertEqual(log, self.log.read_text())
        self.job.artifact(2).write_text("corrupt", encoding="utf-8")
        failed = run_stage(self, 3, expect=1)
        self.assertIn("Stage 2 is missing", failed.stderr)
        assert_chain(self, failed, [3])

    def test_same_references_across_models_and_missing_outputs(self):
        # First model lacks an entire expected Q2. Second model explicitly refused a Q1.
        p.write_rows(self.raw, self.rows[:2])
        other = self.base / "other.jsonl"
        p.write_rows(other, [dict(self.rows[0], refusal=True), *self.rows[1:]])
        self.options["data_files"].append(other.name)
        self.options["exp_configs"].append("joint_input,instruction_standard,second")
        self.save_config()
        self.cli()
        refs = []
        for job, code in zip(p.jobs(p.parser("test").parse_args(self.args)), ["technical_missing", "model_refusal"]):
            record, = p.read_rows(job.artifact(6))
            refs.append(record["shared_reference"]["reference_hash"])
            self.assertEqual(record["evaluation_validity"]["sample_status"], "excluded")
            self.assertIn(code, [r["code"] for r in record["evaluation_validity"]["failure_reasons"]])
            self.assertIsNone(record["qa_q1"]["q1_paired_accuracy"])
            self.assertIsNone(record["qa_q2"]["q2_accuracy"])
            self.assertIsNone(record["qa_q2"]["q2_pair_success_denominator"])
            self.assertIn("diagnostic_only", record)
        self.assertEqual(*refs)
        self.assertEqual(self.log.read_text().count("qa_q2_validate_reference"), 1)

    def test_exact_export_multiple_questions_replicas_and_duplicates(self):
        for kind in ("q1", "q2"):
            pool = self.source["qa"][kind]
            pool.append(dict(deepcopy(pool[0]), qa_id="extra-" + kind))
        pool.append(dict(deepcopy(pool[0]), qa_id="out-of-scope"))
        pool[-1]["x"]["question_en"] = "Less reliable pivot"
        p.write_rows(self.ref, [self.source])
        rows = [row for _, row in export_rows(self.source)]
        p.write_rows(self.raw, [dict(r, seed=1) for r in reversed(rows + rows[:1])] +
                     [dict(r, seed=2) for r in rows[:-1]])
        full, partial = self.prepared()
        self.assertEqual(full["sample_metadata"]["shared_context_sha256"],
                         partial["sample_metadata"]["shared_context_sha256"])
        self.assertNotEqual(full["sample_metadata"]["sample_key"], partial["sample_metadata"]["sample_key"])
        pairs = full["output_pair"]["qa_pairs"]
        self.assertEqual(len(pairs), 4)
        self.assertNotIn("out-of-scope", [q["qa_id"] for q in pairs])
        self.assertEqual(pairs[0]["X"]["raw_locator"]["lines"], [1, 9])
        self.assertNotEqual(pairs[0]["X"]["answer"], pairs[0]["X"]["output"])
        self.assertNotEqual(pairs[0]["X"]["context"], pairs[0]["Y"]["context"])
        self.assertIsNone(pairs[-1]["Y"]["context"])
        self.assertEqual(partial["evaluation_validity"]["pair_status"], "incomplete_pair")
        self.assertIsNone(partial["output_pair"]["qa_pairs"][-1]["Y"]["raw_locator"])

    def test_strict_metadata_and_frozen_prompts(self):
        for changes in [dict(qa_id="unknown"), dict(setting="B"), dict(lang="fr"),
                        dict(ID_news1="n2", ID_news2="n1"), dict(model_id="different")]:
            p.write_rows(self.raw, [dict(self.rows[0], **changes)])
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.prepared()
        p.write_rows(self.raw, self.rows + [dict(self.rows[0], output="different")])
        with self.assertRaisesRegex(ValueError, "Conflicting predictions"):
            self.prepared()
        p.write_rows(self.raw, [dict(self.rows[0], input="stale prompt"), *self.rows[1:]])
        bad, = self.prepared()
        self.assertEqual(bad["evaluation_validity"]["sample_status"], "invalid")
        self.assertNotIn("question", bad["output_pair"]["qa_pairs"][0]["X"])
        self.assertIn("invalid_pair", self.cli("--dry-run", expect=1).stdout)
        p.write_rows(self.raw, [dict(self.rows[0], ID_news1="n2", ID_news2="n1"), *self.rows[1:]])
        self.job.limit = 1
        with self.assertRaisesRegex(ValueError, "Unexpected ordered pair"):
            self.prepared()

    def test_explicit_instances_and_strict_config(self):
        instances = self.base / "instances.jsonl"
        self.job.options["qa_instances"] = str(instances)
        p.write_rows(instances, self.instances)
        self.assertEqual(len(self.prepared()), 1)
        p.write_rows(instances, self.instances[1:])
        with self.assertRaisesRegex(ValueError, "missing qa_instances"):
            self.prepared()
        p.write_rows(instances, [dict(self.instances[0], question="stale"), *self.instances[1:]])
        with self.assertRaisesRegex(ValueError, "mismatched qa_instances"):
            self.prepared()
        self.options["exp_configs"] = ["joint_input,instruction_full,model"]
        self.save_config()
        with self.assertRaisesRegex(ValueError, "instruction mode"):
            p.jobs(p.parser("test").parse_args(self.args))
        self.config.write_text(yaml.safe_dump({"qa": self.options}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "mapping for QA"):
            p.jobs(p.parser("test").parse_args(self.args))

    def test_missing_output_and_blank_observation_policy(self):
        rows = deepcopy(self.rows)
        del rows[0]["output"]
        rows[1].update(output="")
        rows[2].update(output="", refusal=False, finish_reason="stop")
        rows[3].update(output=None, error="timeout")
        p.write_rows(self.raw, rows)
        pairs = self.prepared()[0]["output_pair"]["qa_pairs"]
        self.assertIsNone(pairs[0]["X"]["output"])
        self.assertEqual([q[s]["output_status"] for q in pairs for s in "XY"],
                         ["technical_missing", "needs_review", "observed", "technical_missing"])

    def test_review_changes_pair_consistency_only(self):
        for stage in (1, 2, 3):
            run_stage(self, stage)
        first, = p.read_rows(self.job.artifact(3))
        call, = [c for c in first["atomic_calls"] if c["template"] == "qa_q2_judge_pair_consistency"]
        original = json.loads(p.read_json(p.resolve(call["audit_file"]))["response"])
        override = dict(original, q2_semantic_consistency="inconsistent", rationale="Test contradiction")
        path = self.base / "review.jsonl"
        p.write_rows(path, [dict(stage=3, request_key=call["request_key"], reviewer="test",
                                 reason="Check contradiction policy", original_judge_label=original,
                                 final_label=override)])
        self.options["review_data"] = str(path)
        self.save_config()
        log = self.log.read_text()
        self.cli("--resume")
        self.assertEqual(log, self.log.read_text())
        record, = p.read_rows(self.job.artifact(6))
        self.assertEqual(record["qa_q1"]["q1_paired_accuracy"], 1)
        self.assertIsNone(record["qa_q2"]["q2_accuracy"])
        self.assertIsNone(record["qa_q2"]["q2_pair_success"])
        self.assertEqual(record["qa_q2"]["metric_status"], "pending")
        self.assertIsNone(record["side_level"]["X"]["qa_q2"]["q2_accuracy"])


if __name__ == "__main__":
    unittest.main()
