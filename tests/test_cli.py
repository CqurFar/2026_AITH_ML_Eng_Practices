import sys
from pathlib import Path

import pytest
from src import main as cli
from src.models import model_building, model_evaluation

SINGLE_STAGES = {
    "download": "src.data.get_data",
    "prepare": "src.data.prepare_data",
    "bake": "src.preprocessing.bake",
    "train": "src.models.model_building",
    "evaluate": "src.models.model_evaluation",
    "predict": "src.models.model_prediction",
    "experiments": "src.experiments.runner",
}
EDA_MODULES = [
    "src.visualization.integrity",
    "src.visualization.metadata",
    "src.visualization.labels",
    "src.visualization.galleries",
    "src.visualization.duplicates",
    "src.visualization.consistency",
]
RUN_ALL_MODULES = [
    SINGLE_STAGES["download"],
    SINGLE_STAGES["prepare"],
    *EDA_MODULES,
    SINGLE_STAGES["bake"],
    SINGLE_STAGES["train"],
    SINGLE_STAGES["evaluate"],
    SINGLE_STAGES["predict"],
]


@pytest.mark.parametrize(("command", "module"), SINGLE_STAGES.items())
def test_stage_routes_to_module_and_passes_args_unchanged(
    command: str, module: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    monkeypatch.setattr(cli, "run_module", lambda name, args=None: calls.append((name, args)))
    stage_args = ["--help", "--data-dir", "custom data", "--flag=value", "--", "tail"]

    assert cli.main([command, *stage_args]) == 0

    assert calls == [(module, stage_args)]


def test_stage_preserves_leading_option_terminator(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(cli, "run_module", lambda name, args=None: calls.append((name, args)))
    stage_args = ["--", "--flag", "value"]

    assert cli.main(["predict", *stage_args]) == 0

    assert calls == [("src.models.model_prediction", stage_args)]


def test_eda_runs_visualization_modules_in_order_and_passes_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    monkeypatch.setattr(cli, "run_module", lambda name, args=None: calls.append((name, args)))
    stage_args = ["--example", "value"]

    assert cli.main(["eda", *stage_args]) == 0

    assert calls == [(module, stage_args) for module in EDA_MODULES]


def test_run_all_runs_pipeline_in_order_and_passes_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    monkeypatch.setattr(cli, "run_module", lambda name, args=None: calls.append((name, args)))
    stage_args = ["--example", "value"]

    assert cli.main(["run-all", *stage_args]) == 0

    assert calls == [(module, stage_args) for module in RUN_ALL_MODULES]


def test_help_lists_every_subcommand(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["--help"])

    assert exc_info.value.code == 0
    output = capsys.readouterr().out
    for command in (*SINGLE_STAGES, "eda", "run-all"):
        assert command in output


def test_main_defaults_to_process_argv(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(sys, "argv", ["main.py", "predict", "--output", "submission.csv"])
    monkeypatch.setattr(cli, "run_module", lambda name, args=None: calls.append((name, args)))

    assert cli.main() == 0

    assert calls == [("src.models.model_prediction", ["--output", "submission.csv"])]


def test_train_cli_reports_clean_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise ValueError("epochs must be positive")

    monkeypatch.setattr(sys, "argv", ["train"])
    monkeypatch.setattr(model_building, "load_splits", lambda *_args: [])
    monkeypatch.setattr(model_building, "train", fail)

    with pytest.raises(SystemExit) as exc_info:
        model_building.main()

    captured = capsys.readouterr()
    assert exc_info.value.code == 1
    assert "ERROR: epochs must be positive" in captured.err
    assert "Traceback" not in captured.out + captured.err


def test_evaluate_cli_reports_clean_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "missing_oof.json"
    monkeypatch.setattr(sys, "argv", ["validate", "--predictions", str(missing)])

    with pytest.raises(SystemExit) as exc_info:
        model_evaluation.main()

    captured = capsys.readouterr()
    assert exc_info.value.code == 1
    assert "ERROR:" in captured.err
    assert "missing_oof.json" in captured.err
    assert "Traceback" not in captured.out + captured.err
