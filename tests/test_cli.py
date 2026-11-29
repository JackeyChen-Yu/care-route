import json
import subprocess
import sys

import pytest

from care_route.cli import main


def arguments(fixture_file):
    return ["validate-data", "--data", str(fixture_file)]


def test_cli_json_fixture_report(fixture_file, capsys):
    assert main(arguments(fixture_file) + ["--fixture-mode", "--format", "json"]) == 0
    output = capsys.readouterr()
    report = json.loads(output.out)
    assert report["valid"] and report["mode"] == "synthetic_fixture"
    assert report["official_evaluation_ready"] is False
    assert not output.err


def test_cli_strict_by_default(fixture_file, capsys):
    assert main(arguments(fixture_file) + ["--format", "json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "combined"
    assert any("expected exactly 40" in error for error in report["errors"])


def test_cli_readable_errors(fixture_file, capsys):
    assert main(arguments(fixture_file)) == 1
    output = capsys.readouterr()
    assert "FAIL" in output.out and "PENDING_HUMAN_REVIEW" in output.out
    assert "ERROR:" in output.err


def test_cli_missing_file(fixture_file, tmp_path, capsys):
    args = arguments(fixture_file)
    args[2] = str(tmp_path / "missing.json")
    assert main(args + ["--format", "json"]) == 1
    assert any("cannot read" in e.lower() for e in json.loads(capsys.readouterr().out)["errors"])


@pytest.mark.parametrize("fixture,code", [(True, 0), (False, 1)])
def test_module_entrypoint(fixture_file, tmp_path, fixture, code):
    args = arguments(fixture_file) + ["--format", "json"]
    if fixture:
        args += ["--fixture-mode"]
    # Installed src package must work outside the repository without PYTHONPATH.
    result = subprocess.run([sys.executable, "-m", "care_route.cli", *args], cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == code, result.stderr
    assert json.loads(result.stdout)["valid"] is fixture


def test_evaluate_requires_explicit_config_and_output(tmp_path):
    result = subprocess.run([sys.executable, "-m", "care_route.cli", "evaluate", "--split", "test"], cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 2
    assert "--config, --output-dir" in result.stderr
    assert not list(tmp_path.iterdir())


def test_run_refuses_test_before_model_or_data_access(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(SystemExit) as exc:
        main(["run", "--method", "b2", "--k", "3", "--split", "test",
              "--llm-backend", "deepseek", "--output", "run.jsonl"])
    assert exc.value.code == 2
    assert not list(tmp_path.iterdir())


def test_validate_defaults_to_the_merged_catalog(capsys):
    assert main(["validate-data", "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["counts"]["test"] == 168
