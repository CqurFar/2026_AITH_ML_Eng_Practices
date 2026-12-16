from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _pipeline() -> dict:
    return yaml.safe_load((REPO_ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8"))


def test_pipeline_declares_lint_test_and_smoke_train_jobs() -> None:
    pipeline = _pipeline()

    assert pipeline["stages"] == ["lint", "test", "smoke-train"]
    assert {"lint", "test", "smoke-train"} <= set(pipeline)


def test_jobs_use_same_commands_as_local_runs() -> None:
    pipeline = _pipeline()

    assert pipeline["default"]["before_script"] == ["uv sync --locked"]
    assert pipeline["lint"]["script"] == [
        "uv run --locked ruff check src tests",
        "uv run --locked ruff format --check src tests",
    ]
    assert pipeline["test"]["script"] == ["uv run --locked python -m pytest -q"]
    assert pipeline["smoke-train"]["script"] == ["uv run --locked python -m src.smoke_train"]


def test_smoke_train_runs_only_after_lint_and_test() -> None:
    pipeline = _pipeline()

    assert pipeline["test"]["needs"] == ["lint"]
    assert pipeline["smoke-train"]["needs"] == ["lint", "test"]
    assert pipeline["lint"]["stage"] == "lint"
    assert pipeline["test"]["stage"] == "test"
    assert pipeline["smoke-train"]["stage"] == "smoke-train"


def test_smoke_train_saves_metrics_artifact() -> None:
    pipeline = _pipeline()

    assert pipeline["smoke-train"]["artifacts"]["paths"] == ["artifacts/hw5/metrics.json"]


def test_pipeline_keeps_tokens_in_ci_variables() -> None:
    text = (REPO_ROOT / ".gitlab-ci.yml").read_text(encoding="utf-8")

    assert "MLFLOW_TRACKING_TOKEN" not in text
    assert "MLFLOW_TRACKING_URI" not in text
    assert "glpat-" not in text
