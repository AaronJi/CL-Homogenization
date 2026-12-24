"""Offline CLI contract tests. Only temporary fixtures and a fake OpenAI client are used."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

import yaml

from evaluation import pipeline as p, summary_pairs as pairing
from evaluation.prompts.atomic import PROMPTS as ATOMIC
from evaluation.prompts.references import PROMPTS as REFERENCES
from evaluation.tests.shell_cli import assert_chain, assert_standalone_run, run_pipeline, run_stage
from evaluation.tests.test_references import fixture, mock_reference
from evaluation.tests.test_atomic import fake as mock_atomic


class FakeOpenAI:
    def __init__(self, **options):
        self.chat = SimpleNamespace(completions=self)

    def create(self, messages, **kwargs):
        name, = [name for name, template in {**REFERENCES, **ATOMIC}.items()
                 if messages[0]["content"].endswith(template)]
        payload = json.loads(messages[1]["content"])
        assert "FORBIDDEN" not in str(payload)
        if name in REFERENCES:
            response = mock_reference(name, payload)
        else:
            response = mock_atomic(name, payload, lambda raw: raw)
        with Path(os.environ["CALL_LOG"]).open("a", encoding="utf-8") as f:
            f.write(name + "\n")
        choice = SimpleNamespace(message=SimpleNamespace(content=json.dumps(response)), finish_reason="stop")
        return SimpleNamespace(model="judge-test", id="local", choices=[choice])

    def close(self):
        pass


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="summary tests ")
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        (self.base / "openai.py").write_text(
            "from evaluation.tests.test_pipeline import FakeOpenAI as OpenAI\n", encoding="utf-8")
        self.log = self.base / "calls.log"
        self.config = self.base / "test.yaml"
        self.settings = self.base / "judge.yaml"
        self.settings.write_text(yaml.safe_dump({
            "llm": {"model": "mock", "base_url": "http://127.0.0.1:1/v1"},
            "client": {"max_retries": 0}, "generation": {}}), encoding="utf-8")
        self.raw = self.base / "input.jsonl"
        self.ref = self.base / "reference.jsonl"
        self.options = dict(data_folder=str(self.base), data_files=[self.raw.name],
                            exp_configs=["joint_input,instruction_full,FORBIDDEN"],
                            data_format="jsonl", sample_format="alpaca", eval_result_format="jsonl",
                            eval_result_folder=str(self.base / "out"), reference_data=str(self.ref))
        self.save_config()
        _, source = fixture()
        x, y = source["news"]
        # Match the fake Stage 3 judge's evidence to the synthetic article.
        x.update(id="a", article="Bus fares may fall.", KIS_generated="1. Bus fares may fall.",
                 CLP_generated="1. Bus fares may fall.")
        instructions = p.read_json(pairing.BUILD / "instructions.json")
        tags = p.read_json(pairing.BUILD / "news_tag.json")
        tpl = (pairing.BUILD / "news_pair.txt").read_text(encoding="utf-8").rstrip("\n")
        self.rows = [
            {"ID_event": "e", "ID_news1": a["id"], "ID_news2": b["id"], "instruction_lang_code": lang,
             "instruction": instructions[lang], "output": text,
             "input": tpl.format(tag=tags[lang], title1=a["title"], article1=a["article"],
                                 title2=b["title"], article2=b["article"])}
            for a, b in [(x, y), (y, x)]
            for lang, text in [("fr", "Baisse possible."), ("en", "Fares may fall.")]]
        p.write_rows(self.ref, [source])
        p.write_rows(self.raw, self.rows + [self.rows[0]])
        self.args = ["--config", str(self.config), "--settings", str(self.settings), "--task", "summarization"]
        self.job, = p.jobs(p.parser("test").parse_args(self.args))

    def save_config(self):
        self.config.write_text(yaml.safe_dump({"summarization": self.options}), encoding="utf-8")

    def run_cli(self, *options, expect=0):
        return run_pipeline(self, *options, expect=expect)

    def test_independent_stages(self):
        assert_standalone_run(self)

    def test_six_commands_and_recovery(self):
        self.run_cli("--dry-run", "--limit", "1")
        self.assertFalse(self.job.result_folder.exists())
        self.assertFalse(self.log.exists())
        result = self.run_cli()
        assert_chain(self, result, range(1, 7))
        for i, filename in p.SCRIPTS.items():
            self.assertIn(filename, result.stdout)
            self.assertIn(self.job.stem, self.job.artifact(i).name)
            self.assertEqual(p.read_json(self.job.manifest(i))["status"], "complete")
            self.assertTrue(all(r["sample_metadata"]["model_id"] == "FORBIDDEN"
                                for r in p.read_rows(self.job.artifact(i))))
        records = list(p.read_rows(self.job.artifact(6)))
        self.assertEqual([r["sample_metadata"]["input_order"] for r in records], ["XY", "YX"])
        self.assertEqual(len({r["sample_metadata"]["sample_key"] for r in records}), 2)
        self.assertEqual(len({r["sample_metadata"]["article_pair_id"] for r in records}), 1)
        self.assertEqual(p.read_json(self.job.manifest(1))["counts"]["duplicates"], 1)
        for row in records:
            self.assertEqual(row["summarization_x"]["factual_f1"], 1.0)
            self.assertEqual(row["summarization_y"]["dpr"], 0.0)
            self.assertEqual(row["summarization_joint"]["joint_evaluable_points"], 1)
        count = self.log.read_text()
        self.assertIn("Reusing", self.run_cli("--resume").stdout)
        for stage in (4, 5, 6):
            run_stage(self, stage)
        self.assertEqual(count, self.log.read_text())
        self.job.artifact(2).write_text("changed", encoding="utf-8")
        failed = run_stage(self, 3, expect=1)
        self.assertIn("Stage 2 is missing", failed.stderr)
        assert_chain(self, failed, [3])
        self.run_cli("--resume")
        self.assertEqual(count, self.log.read_text())
        self.assertEqual(records, list(p.read_rows(self.job.artifact(6))))

    def test_bad_inputs(self):
        self.options["exp_configs"].append("joint_input,instruction_full,other")
        self.save_config()
        self.assertIn("equal length", self.run_cli(expect=2).stderr)
        self.options["exp_configs"].pop()
        self.save_config()
        p.write_rows(self.raw, [self.rows[0], dict(self.rows[0], output="changed")])
        failed = self.run_cli(expect=1)
        self.assertIn("Conflicting predictions", failed.stderr)
        assert_chain(self, failed, [1])
        self.assertFalse(self.log.exists() or self.job.artifact(2).exists())
        p.write_rows(self.raw, [dict(self.rows[0], input="wrong")])
        self.assertIn("invalid_pair", self.run_cli("--dry-run", expect=1).stdout)

    def test_frozen_reference_across_models(self):
        other = self.base / "other.jsonl"
        p.write_rows(other, [dict(row, output="different prediction") for row in self.rows])
        self.options["data_files"].append(other.name)
        self.options["exp_configs"].append("joint_input,instruction_full,second")
        self.save_config()
        first, second = p.jobs(p.parser("test").parse_args(self.args))
        preview = self.run_cli("--model_name", "second", "--dry-run")
        self.assertIn(second.artifact(2).name, preview.stdout)
        self.assertNotIn(first.artifact(2).name, preview.stdout)
        for stage in (1, 2):
            run_stage(self, stage, job=first)
        self.assertFalse(first.artifact(3).exists())
        calls = self.log.read_text()
        for stage in (1, 2):
            run_stage(self, stage, job=second)
            self.assertEqual(first.artifact(stage).parent, second.artifact(stage).parent)
            self.assertNotEqual(first.manifest(stage), second.manifest(stage))
            for job in (first, second):
                manifest = p.read_json(job.manifest(stage))
                self.assertEqual(p.resolve(manifest["path"]), job.artifact(stage))
                self.assertEqual(manifest["sha256"], p.file_hash(job.artifact(stage)))
        self.assertEqual(calls, self.log.read_text())
        files = [first.artifact(2), second.artifact(2)]
        for a, b in zip(*map(p.read_rows, files), strict=True):
            self.assertNotEqual(a["sample_metadata"]["model_id"], b["sample_metadata"]["model_id"])
            self.assertEqual(a["shared_reference"], b["shared_reference"])
            self.assertEqual(a["reference_calls"], b["reference_calls"])

    def test_approval_changes_results_without_mutating_original_judgments(self):
        for stage in (1, 2, 3):
            run_stage(self, stage)
        first = next(p.read_rows(self.job.artifact(3)))
        call = next(c for c in first["atomic_calls"] if c["template"] == "summarization_dpr_atomic")
        audit = p.resolve(call["audit_file"])
        raw = p.read_json(audit)
        reviewed = json.loads(raw["response"])
        reviewed["items"][0]["conflict_cate"] = "preserved_both"
        path = self.base / "reviews.jsonl"
        p.write_rows(path, [dict(stage=3, request_key=call["request_key"], reviewer="fixture",
                                 reason="Mock adjudication", original_judge_label=json.loads(raw["response"]),
                                 final_label=reviewed)])
        self.options["review_data"] = str(path)
        self.save_config()
        calls = self.log.read_text()
        self.run_cli("--resume")
        result = next(p.read_rows(self.job.artifact(6)))
        self.assertEqual(result["summarization_x"]["dpr"], 1.0)
        self.assertEqual(raw, p.read_json(audit))
        self.assertEqual(calls, self.log.read_text())

    def test_exclusion_and_replicates(self):
        x, y = self.rows[:2]
        p.write_rows(self.raw, [dict(x, seed=1), dict(y, seed=1, output=None),
                                dict(y, seed=2), dict(y, seed=3), dict(x, seed=3, output=""),
                                dict(x, seed=4), dict(y, seed=4, status="refused")])
        self.run_cli()
        records = list(p.read_rows(self.job.artifact(6)))
        self.assertEqual([r["evaluation_validity"]["sample_status"] for r in records],
                         ["excluded", "excluded", "pending", "excluded"])
        self.assertTrue(all(r["summarization_joint"]["joint_conflict_cate_counts"] is None for r in records))
        self.assertTrue(all(r["summarization_x"]["factual_precision"] is None for r in records))
        self.assertNotIn("summarization_", self.log.read_text())


if __name__ == "__main__":
    unittest.main()
