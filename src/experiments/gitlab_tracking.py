from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol

import mlflow
from mlflow.exceptions import MlflowException

from src.config import COMPETITION, TrainingConfig
from src.experiments.runner import data_version
from src.experiments.tracking import (
    configure_tracking,
    flatten,
    log_artifact,
    log_metrics,
    log_params,
    log_tags,
    sanitize_key,
    to_metric_value,
    verify_run_record,
)
from src.models.model_building import code_version, git_dirty

SMOKE_MODEL_NAME = "humpback-whale-hw5"
SMOKE_MODEL_VERSION = "0.1.0"


class ModelRegistryClient(Protocol):
    def get_registered_model(self, name: str) -> Any: ...
    def create_registered_model(self, name: str, *, description: str) -> Any: ...
    def update_registered_model(self, name: str, *, description: str) -> Any: ...
    def create_model_version(
        self, name: str, source: str, *, description: str, tags: dict[str, str]
    ) -> Any: ...
    def get_model_version(self, name: str, version: str) -> Any: ...
    def log_param(self, run_id: str, key: str, value: str) -> None: ...
    def log_metric(self, run_id: str, key: str, value: float) -> None: ...
    def log_artifact(self, run_id: str, local_path: str, artifact_path: str = "") -> None: ...


def ci_job_tags(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    env = os.environ if environ is None else environ
    job_id = env.get("CI_JOB_ID")
    return {"gitlab.CI_JOB_ID": job_id} if job_id else {}


def git_tags(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    env = os.environ if environ is None else environ
    if env.get("CI_COMMIT_SHA"):
        return {"git.commit": env["CI_COMMIT_SHA"], "git.dirty": "false"}
    dirty = git_dirty()
    return {
        "git.commit": code_version() or "unknown",
        "git.dirty": "unknown" if dirty is None else str(dirty).lower(),
    }


def _missing_resource_error(exc: MlflowException) -> bool:
    text = str(exc)
    return (
        getattr(exc, "error_code", None) == "RESOURCE_DOES_NOT_EXIST"
        or "RESOURCE_DOES_NOT_EXIST" in text
        or "not found" in text.lower()
    )


def _missing_version_error(exc: MlflowException) -> bool:
    return _missing_resource_error(exc) or "must be an integer" in str(exc)


def configure_smoke_tracking(
    experiment_name: str = "hw5", tracking_dir: Path = Path("mlruns")
) -> str:
    if os.environ.get("MLFLOW_TRACKING_URI"):
        if os.environ.get("GITLAB_CI") and not os.environ.get("MLFLOW_TRACKING_TOKEN"):
            raise RuntimeError("MLFLOW_TRACKING_TOKEN CI variable is not set")
        try:
            mlflow.create_experiment(name=experiment_name)
        except MlflowException as exc:
            if "RESOURCE_ALREADY_EXISTS" not in str(exc):
                raise RuntimeError(
                    f"Failed to create MLflow experiment '{experiment_name}': {exc}"
                ) from exc
        experiment = mlflow.set_experiment(experiment_name)
        return str(experiment.experiment_id)
    if os.environ.get("GITLAB_CI"):
        raise RuntimeError("MLFLOW_TRACKING_URI CI variable is not set")
    return configure_tracking(tracking_dir, experiment_name)


def smoke_params(config: TrainingConfig, metrics: Mapping[str, object]) -> dict[str, object]:
    return {
        **flatten("config", asdict(config)),
        "protocol": metrics["protocol"],
        "run_id": metrics["run_id"],
    }


def log_smoke_run(
    config: TrainingConfig,
    metrics: Mapping[str, object],
    artifacts: Sequence[Path],
    *,
    tracking_dir: Path = Path("mlruns"),
) -> str:
    configure_smoke_tracking("hw5", tracking_dir)
    tags: dict[str, str] = {
        **data_version(config),
        **ci_job_tags(),
        "variant": "smoke",
        "dataset": COMPETITION,
        **git_tags(),
    }
    artifacts = list(artifacts)
    with mlflow.start_run(run_name="smoke-train") as run:
        log_tags(tags)
        params = smoke_params(config, metrics)
        log_params(params)
        log_metrics(metrics)
        for entry in metrics.get("final_history", []):
            log_metrics(
                {f"epoch.{key}": value for key, value in entry.items() if key != "epoch"},
                step=int(entry["epoch"]),
            )
        for path in artifacts:
            log_artifact(path, "")
        numeric = {
            key: value for key, value in metrics.items() if to_metric_value(value) is not None
        }
        verify_run_record(tags=tags, params=params, metrics=numeric, artifacts=artifacts)
        return str(run.info.run_id)


def _version_description(description: str, metrics: Mapping[str, object]) -> str:
    map_at_5 = to_metric_value(metrics.get("map_at_5"))
    suffix = f" MAP@5={map_at_5:.4f}." if map_at_5 is not None else ""
    return f"{description}{suffix}"


def register_model_version(
    params: Mapping[str, object],
    metrics: Mapping[str, object],
    artifacts: Sequence[Path],
    *,
    model_name: str = SMOKE_MODEL_NAME,
    version: str = SMOKE_MODEL_VERSION,
    description: str = "HW-5 smoke model on humpback-whale-identification (data-v2 format)",
    client: ModelRegistryClient | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    if client is None:
        from mlflow import MlflowClient

        client = MlflowClient()
    version_tags = {"gitlab.version": version, **ci_job_tags(environ)}
    full_description = _version_description(description, metrics)
    try:
        client.get_registered_model(model_name)
    except MlflowException as exc:
        if not _missing_resource_error(exc):
            raise
        client.create_registered_model(model_name, description=full_description)
    else:
        client.update_registered_model(model_name, description=full_description)
    try:
        model_version = client.get_model_version(model_name, version)
        created = False
    except MlflowException as exc:
        if not _missing_version_error(exc):
            raise
        model_version = client.create_model_version(
            model_name,
            source="",
            description=full_description,
            tags=version_tags,
        )
        created = True
    run_id = getattr(model_version, "run_id", None)
    if created and run_id:
        for key, value in params.items():
            client.log_param(run_id, sanitize_key(key), str(value))
        for key, value in metrics.items():
            numeric = to_metric_value(value)
            if numeric is not None:
                client.log_metric(run_id, sanitize_key(key), numeric)
        for path in artifacts:
            client.log_artifact(run_id, str(path), artifact_path="")
    return version
