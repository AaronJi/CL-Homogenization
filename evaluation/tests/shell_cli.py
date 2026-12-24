"""Run the Bash entry points and individual Python stages against offline fixtures."""
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import unittest

from evaluation import pipeline as p


def bash_path():
    # On Windows, prefer Git Bash over the WSL launcher in System32.
    if os.name == "nt":
        git = shutil.which("git")
        root = Path(git).parent.parent if git else Path("C:/Program Files/Git")
        candidate = root / "bin" / "bash.exe"
        if candidate.is_file():
            return str(candidate)
    bash = shutil.which("bash")
    if not bash:
        raise unittest.SkipTest("Bash is required for evaluation CLI tests")
    return bash


def _run(test, cmd, cwd, expect):
    env = dict(os.environ, PYTHON=Path(sys.executable).as_posix(),
               PYTHONPATH=os.pathsep.join([str(test.base), str(p.ROOT)]),
               LLM_API_KEY="not-a-real-key", CALL_LOG=str(test.log))
    env.pop("BASH_ENV", None)
    run = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, encoding="utf-8")
    test.assertEqual(run.returncode, expect, run.stdout + run.stderr)
    return run


def run_pipeline(test, *args, expect=0):
    script = p.HERE / f"run_{test.job.task}.sh"
    cmd = [bash_path(), "--noprofile", "--norc", script.as_posix(),
           "--config", test.config.as_posix(), "--settings", test.settings.as_posix(), *args]
    return _run(test, cmd, test.base, expect)


def run_stage(test, stage, *, job=None, expect=0):
    """Execute one standalone stage, with no macro runner to select its inputs."""
    job = job or test.job
    argv = p.stage_command(job, stage)
    test.assertEqual(argv[0], "python")
    check_command(test, job, stage, argv)
    cmd = [sys.executable, "-B", "-X", "utf8", *argv[1:]]
    return _run(test, cmd, p.ROOT, expect)


def check_command(test, job, stage, argv):
    test.assertEqual(Path(argv[1]).name, job.scripts[stage])
    # The default full run has exactly the arguments used by this stage.
    flags = {"--input", "--output_folder", "--output_name", "--input_mode",
             "--instruction_mode", "--model_name"}
    if stage in (1, 2):
        flags.update(("--task", "--reference_data"))
    if stage in (2, 3):
        flags.add("--settings")
    test.assertCountEqual(argv[2::2], flags)
    values = dict(zip(argv[2::2], argv[3::2], strict=True))
    test.assertEqual(values["--input_mode"], job.experiment["input_mode"])
    test.assertEqual(values["--instruction_mode"], job.experiment["instruction_mode"])
    test.assertEqual(values["--model_name"], job.experiment["model_id"])
    if stage in (1, 2):
        test.assertEqual(values["--task"].lower(), job.task)
        test.assertEqual(p.resolve(values["--reference_data"]), job.reference)
    if stage in (2, 3):
        test.assertEqual(p.resolve(values["--settings"]), job.settings)
    source = job.source if stage == 1 else job.artifact(stage - 1)
    target = job.artifact(stage)
    test.assertEqual(p.resolve(values["--input"]), source)
    test.assertEqual(p.resolve(values["--output_folder"]), job.result_folder / f"stage-{stage}")
    test.assertEqual(values["--output_name"], target.name)
    test.assertEqual(target.name, f"{job.stem}.jsonl")
    test.assertEqual(job.manifest(stage), target.with_suffix(".manifest.json"))


def assert_chain(test, run, stages):
    """Check the executed commands, including the exact handoff between stages."""
    commands = [shlex.split(line) for line in run.stdout.splitlines() if " --input " in line]
    test.assertEqual(len(commands), len(stages), run.stdout)
    for stage, argv in zip(stages, commands):
        check_command(test, test.job, stage, argv)


def assert_standalone_run(test):
    """Planning is complete. Only the reference and atomic judges need their YAML."""
    test.config.unlink()
    settings = test.settings.read_bytes()
    test.settings.unlink()
    run_stage(test, 1)
    test.assertFalse(test.log.exists())
    test.settings.write_bytes(settings)
    run_stage(test, 2)
    run_stage(test, 3)
    calls = test.log.read_text()
    test.settings.unlink()
    for stage in (4, 5, 6):
        run_stage(test, stage)
    test.assertEqual(calls, test.log.read_text())
    test.assertEqual(p.read_json(test.job.manifest(6))["status"], "complete")
    test.assertTrue(test.job.artifact(6).is_file())
