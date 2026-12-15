import math
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import mlflow

MAX_KEY_LENGTH = 250
MAX_PARAM_VALUE = 5000
MAX_TAG_VALUE = 5000
PARAM_BATCH = 100
REQUIRED_TAGS = ("variant", "git.commit", "data.version")

_INVALID_KEY = re.compile(r"[^A-Za-z0-9_.\-/]")


def sanitize_key(key: str) -> str:
    return _INVALID_KEY.sub("_", key)[:MAX_KEY_LENGTH]


def flatten(prefix: str, value: object) -> dict[str, object]:
    if isinstance(value, Mapping):
        result: dict[str, object] = {}
        for child_key, child in value.items():
            child_prefix = f"{prefix}.{child_key}" if prefix else str(child_key)
            result.update(flatten(child_prefix, child))
        return result
    if isinstance(value, (list, tuple)):
        result = {}
        for index, child in enumerate(value):
            result.update(flatten(f"{prefix}.{index}", child))
        return result
    return {prefix: value}


def to_metric_value(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def configure_tracking(tracking_dir: Path, experiment_name: str) -> str:
    # MLflow 3.18 gates the local file store behind this flag.
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    tracking_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(tracking_dir.resolve().as_uri())
    experiment = mlflow.set_experiment(experiment_name)
    return str(experiment.experiment_id)


def log_tags(tags: Mapping[str, object]) -> None:
    mlflow.set_tags(
        {
            sanitize_key(key): str(value)[:MAX_TAG_VALUE]
            for key, value in tags.items()
            if value is not None
        }
    )


def log_params(params: Mapping[str, object]) -> None:
    items = [(sanitize_key(key), str(value)[:MAX_PARAM_VALUE]) for key, value in params.items()]
    for start in range(0, len(items), PARAM_BATCH):
        mlflow.log_params(dict(items[start : start + PARAM_BATCH]))


def log_metrics(metrics: Mapping[str, object], step: int | None = None) -> None:
    values = {
        sanitize_key(key): number
        for key, value in metrics.items()
        if (number := to_metric_value(value)) is not None
    }
    if not values:
        return
    kwargs: dict[str, Any] = {} if step is None else {"step": step}
    for start in range(0, len(values), PARAM_BATCH):
        chunk = dict(list(values.items())[start : start + PARAM_BATCH])
        mlflow.log_metrics(chunk, **kwargs)


def log_artifact(path: Path, artifact_path: str = "") -> None:
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"artifact is missing or empty: {path}")
    if artifact_path:
        mlflow.log_artifact(str(path), artifact_path=artifact_path)
    else:
        mlflow.log_artifact(str(path))


def verify_run_record(
    *,
    tags: Mapping[str, str],
    params: Mapping[str, str],
    metrics: Mapping[str, float],
    artifacts: list[Path],
) -> None:
    missing = [tag for tag in REQUIRED_TAGS if not tags.get(tag)]
    if missing:
        raise ValueError(f"missing required tags: {missing}")
    if not params:
        raise ValueError("run has no params")
    if not metrics:
        raise ValueError("run has no metrics")
    if not artifacts:
        raise ValueError("run has no artifacts")


def param_delta(a: Mapping[str, str], b: Mapping[str, str]) -> set[str]:
    return {key for key in set(a) | set(b) if a.get(key) != b.get(key)}


def shared_data_tags(tags: Mapping[str, str]) -> dict[str, str]:
    return {key: value for key, value in tags.items() if key.startswith("data.")}


def latest_finished_runs(client: mlflow.MlflowClient, experiment_id: str) -> dict[str, Any]:
    """Newest finished run per variant; retries cannot shadow an older model."""
    runs = client.search_runs([experiment_id], order_by=["attributes.start_time DESC"])
    latest: dict[str, Any] = {}
    for run in runs:
        variant = run.data.tags.get("variant")
        if variant and run.info.status == "FINISHED" and variant not in latest:
            latest[variant] = run
    return latest
