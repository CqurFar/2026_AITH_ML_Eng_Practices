from pathlib import Path
from types import SimpleNamespace

import pytest
from mlflow.exceptions import MlflowException
from src.experiments.gitlab_tracking import (
    ci_job_tags,
    configure_smoke_tracking,
    git_tags,
    register_model_version,
)


def test_ci_job_tags_returns_gitlab_tag_only_with_job_id() -> None:
    assert ci_job_tags({}) == {}
    assert ci_job_tags({"CI_JOB_ID": "12345", "GITLAB_CI": "true"}) == {"gitlab.CI_JOB_ID": "12345"}


def test_git_tags_uses_gitlab_commit_when_available() -> None:
    assert git_tags({"CI_COMMIT_SHA": "abc123"}) == {
        "git.commit": "abc123",
        "git.dirty": "false",
    }


def test_configure_smoke_tracking_requires_gitlab_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GITLAB_CI", "true")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_TOKEN", raising=False)

    with pytest.raises(RuntimeError, match="MLFLOW_TRACKING_URI"):
        configure_smoke_tracking()

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://gitlab.example/api/v4/projects/1/ml/mlflow")
    with pytest.raises(RuntimeError, match="MLFLOW_TRACKING_TOKEN"):
        configure_smoke_tracking()


def test_configure_smoke_tracking_creates_missing_gitlab_experiment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = []
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://gitlab.example/api/v4/projects/1/ml/mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "token")
    monkeypatch.setenv("GITLAB_CI", "true")
    monkeypatch.setattr(
        "src.experiments.gitlab_tracking.mlflow.create_experiment",
        lambda *, name: events.append(("create", name)),
    )
    monkeypatch.setattr(
        "src.experiments.gitlab_tracking.mlflow.set_experiment",
        lambda name: events.append(("set", name)) or SimpleNamespace(experiment_id="1"),
    )

    assert configure_smoke_tracking("hw5") == "1"
    assert events == [("create", "hw5"), ("set", "hw5")]


def test_configure_smoke_tracking_accepts_existing_gitlab_experiment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def already_exists(*, name: str) -> None:
        raise MlflowException("RESOURCE_ALREADY_EXISTS: experiment exists")

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://gitlab.example/api/v4/projects/1/ml/mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "token")
    monkeypatch.setenv("GITLAB_CI", "true")
    monkeypatch.setattr("src.experiments.gitlab_tracking.mlflow.create_experiment", already_exists)
    monkeypatch.setattr(
        "src.experiments.gitlab_tracking.mlflow.set_experiment",
        lambda name: SimpleNamespace(experiment_id="1"),
    )

    assert configure_smoke_tracking("hw5") == "1"


def test_configure_smoke_tracking_surfaces_experiment_creation_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*, name: str) -> None:
        raise MlflowException("PERMISSION_DENIED: invalid token")

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://gitlab.example/api/v4/projects/1/ml/mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_TOKEN", "token")
    monkeypatch.setenv("GITLAB_CI", "true")
    monkeypatch.setattr("src.experiments.gitlab_tracking.mlflow.create_experiment", forbidden)

    with pytest.raises(RuntimeError, match="Failed to create MLflow experiment"):
        configure_smoke_tracking("hw5")


class FakeRegistryClient:
    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []

    def get_registered_model(self, name: str) -> object:
        self.calls.append(("get_registered_model", name))
        raise MlflowException("RESOURCE_DOES_NOT_EXIST: model not found")

    def create_registered_model(self, name: str, *, description: str) -> object:
        self.calls.append(("create_registered_model", name, description))
        return SimpleNamespace(name=name)

    def update_registered_model(self, name: str, *, description: str) -> object:
        self.calls.append(("update_registered_model", name, description))
        return SimpleNamespace(name=name)

    def create_model_version(
        self, name: str, source: str, *, description: str, tags: dict[str, str]
    ) -> object:
        self.calls.append(("create_model_version", name, source, description, tags))
        return SimpleNamespace(version="0.1.0", run_id="model-version-run")

    def get_model_version(self, name: str, version: str) -> object:
        self.calls.append(("get_model_version", name, version))
        raise MlflowException("RESOURCE_DOES_NOT_EXIST: model version not found")

    def log_param(self, run_id: str, key: str, value: str) -> None:
        self.calls.append(("log_param", run_id, key, value))

    def log_metric(self, run_id: str, key: str, value: float) -> None:
        self.calls.append(("log_metric", run_id, key, value))

    def log_artifact(self, run_id: str, local_path: str, artifact_path: str = "") -> None:
        self.calls.append(("log_artifact", run_id, local_path, artifact_path))


def test_register_model_version_logs_metrics_artifacts_and_ci_job(tmp_path: Path) -> None:
    model_file = tmp_path / "model.pkl"
    model_file.write_bytes(b"model")
    metrics_file = tmp_path / "metrics.json"
    metrics_file.write_text("{}", encoding="utf-8")
    client = FakeRegistryClient()

    version = register_model_version(
        {"config.epochs": "1"},
        {"map_at_5": 0.5, "samples": 8},
        [model_file, metrics_file],
        client=client,  # type: ignore[arg-type]
        environ={"CI_JOB_ID": "777", "GITLAB_CI": "true"},
    )

    assert version == "0.1.0"
    create_version = next(c for c in client.calls if c[0] == "create_model_version")
    assert create_version[1] == "humpback-whale-hw5"
    assert create_version[4]["gitlab.version"] == "0.1.0"
    assert create_version[4]["gitlab.CI_JOB_ID"] == "777"
    assert "humpback-whale-identification" in create_version[3]
    assert "MAP@5=0.5000" in create_version[3]
    assert ("log_metric", "model-version-run", "map_at_5", 0.5) in client.calls
    assert ("log_param", "model-version-run", "config.epochs", "1") in client.calls
    assert ("log_artifact", "model-version-run", str(model_file), "") in client.calls
    assert ("log_artifact", "model-version-run", str(metrics_file), "") in client.calls


class ExistingVersionClient(FakeRegistryClient):
    def get_registered_model(self, name: str) -> object:
        self.calls.append(("get_registered_model", name))
        return SimpleNamespace(name=name)

    def get_model_version(self, name: str, version: str) -> object:
        self.calls.append(("get_model_version", name, version))
        return SimpleNamespace(version=version, run_id="model-version-run")


def test_register_model_version_is_idempotent_for_existing_version(tmp_path: Path) -> None:
    client = ExistingVersionClient()

    version = register_model_version(
        {"config.epochs": "1"},
        {"map_at_5": 0.5},
        [tmp_path / "missing.pkl"],
        client=client,  # type: ignore[arg-type]
        environ={"CI_JOB_ID": "777", "GITLAB_CI": "true"},
    )

    assert version == "0.1.0"
    assert ("get_model_version", "humpback-whale-hw5", "0.1.0") in client.calls
    assert not any(call[0] in {"log_metric", "log_param", "log_artifact"} for call in client.calls)


class PlainNotFoundClient(FakeRegistryClient):
    def get_registered_model(self, name: str) -> object:
        self.calls.append(("get_registered_model", name))
        raise MlflowException(f"Registered Model with name={name} not found")

    def get_model_version(self, name: str, version: str) -> object:
        self.calls.append(("get_model_version", name, version))
        raise MlflowException(f"Model version with name={name} and version={version} not found")


def test_register_model_version_handles_local_file_store_not_found_message(
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "model.pkl"
    model_file.write_bytes(b"model")
    client = PlainNotFoundClient()

    version = register_model_version(
        {"config.epochs": "1"},
        {"map_at_5": 0.5},
        [model_file],
        client=client,  # type: ignore[arg-type]
    )

    assert version == "0.1.0"
    assert (
        "create_registered_model",
        "humpback-whale-hw5",
        "HW-5 smoke model on humpback-whale-identification (data-v2 format) MAP@5=0.5000.",
    ) in client.calls
    assert any(call[0] == "create_model_version" for call in client.calls)
