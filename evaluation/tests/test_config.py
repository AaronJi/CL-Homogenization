"""Strict, offline checks for the evaluation YAML contract."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from evaluation import pipeline


class ConfigTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.config = self.root / "config.yaml"
        self.args = pipeline.parser("test").parse_args([
            "--task", "summarization", "--config", str(self.config),
            "--settings", str(self.root / "settings.yaml"),
        ])
        (self.root / "inputs").mkdir()
        for path in ("inputs/a.jsonl", "reference.jsonl", "review.jsonl", "settings.yaml"):
            (self.root / path).touch()
        self.section = {
            "data_format": "jsonl", "sample_format": "alpaca",
            "data_folder": str(self.root / "inputs"), "data_files": ["a.jsonl"],
            "exp_configs": ["joint_input,instruction_full,model-a"],
            "eval_result_format": "jsonl", "eval_result_folder": str(self.root / "results"),
            "reference_data": str(self.root / "reference.jsonl"),
        }

    def load(self, section):
        self.config.write_text(yaml.safe_dump({"summarization": section, "QA": {}}), encoding="utf-8")
        return pipeline.jobs(self.args)

    def test_selected_task_and_project_paths(self):
        job, = self.load(self.section)
        job.check()
        with patch.object(pipeline, "ROOT", self.root):
            relative, = self.load(dict(self.section, data_folder="inputs", reference_data="reference.jsonl",
                                       eval_result_folder="results", review_data="review.jsonl"))
            relative.check()
        self.assertEqual((job.source, job.reference, job.result_folder),
                         (relative.source, relative.reference, relative.result_folder))
        self.assertEqual(job.experiment["model_id"], "model-a")

    def test_required_fields_and_no_legacy_alias(self):
        for name in self.section:
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                self.load({k: v for k, v in self.section.items() if k != name})
        legacy = dict(self.section)
        legacy["data_foler"] = legacy.pop("data_folder")
        for invalid in (legacy, dict(self.section, data_foler="unused"), dict(self.section, typo=True)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.load(invalid)

    def test_duplicate_keys_and_unspaced_yaml_lists(self):
        original = yaml.safe_dump({"summarization": self.section})
        scalar = original.replace("- joint_input,", "  -joint_input,")
        self.assertIsInstance(yaml.safe_load(scalar)["summarization"]["exp_configs"], str)
        for bad in (original + "  sample_format: alpaca\n", original + original, scalar):
            self.assertNotEqual(bad, original)
            self.config.write_text(bad, encoding="utf-8")
            with self.subTest(bad=bad), self.assertRaises((ValueError, yaml.YAMLError)):
                pipeline.jobs(self.args)

    def test_formats_paths_and_experiment_shape(self):
        cases = {
            "data_format": ["json", None], "sample_format": ["chatml"],
            "eval_result_format": ["csv"], "reference_data": ["ref.json", ""],
            "data_folder": [None, " "], "eval_result_folder": [42],
            "data_files": ["a.jsonl", [], ["a.json"], ["a.jsonl", "b.jsonl"], ["../a.jsonl"]],
            "exp_configs": ["-joint_input,instruction_full,m", [], ["joint_input,m"],
                            ["joint_input,,m"], ["joint_input,instruction_full,m,extra"],
                            ["joint_input,instruction_full,m.json"], ["single_input,instruction_full,m"]],
        }
        for key, invalid in cases.items():
            for value in invalid:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    self.load({**self.section, key: value})

    def test_missing_input_and_pairing_by_position(self):
        jobs = self.load(dict(self.section, data_files=["a.jsonl", "missing.jsonl"],
                              exp_configs=self.section["exp_configs"] + ["joint_input,instruction_full,model-b"]))
        self.assertEqual([(j.source.name, j.experiment["model_id"]) for j in jobs],
                         [("a.jsonl", "model-a"), ("missing.jsonl", "model-b")])
        jobs[0].check()
        with self.assertRaisesRegex(ValueError, "missing.jsonl"):
            jobs[1].check()


if __name__ == "__main__":
    unittest.main()
