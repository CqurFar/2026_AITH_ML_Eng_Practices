from pathlib import Path
from types import SimpleNamespace

import mlflow
import pytest
from mlflow.tracking import MlflowClient
from src.experiments.tracking import (
    configure_tracking,
    flatten,
    latest_finished_runs,
    log_artifact,
    log_metrics,
    log_params,
    log_tags,
    param_delta,
    sanitize_key,
    shared_data_tags,
    to_metric_value,
    verify_run_record,
)


def test_flatten_nested_mapping_and_list_of_mappings() -> None:
    flat = flatten("config", {"a": {"b": 1}, "folds": [{"map_at_5": 0.5}]})

    assert flat["config.a.b"] == 1
    assert flat["config.folds.0.map_at_5"] == 0.5


def test_sanitize_key_replaces_invalid_characters() -> None:
    assert sanitize_key("config.head scale%") == "config.head_scale_"


def test_to_metric_value_skips_non_numeric_bool_and_non_finite() -> None:
    assert to_metric_value(True) is None
    assert to_metric_value(None) is None
    assert to_metric_value(float("nan")) is None
    assert to_metric_value(float("inf")) is None
    assert to_metric_value(0.5) == 0.5


def test_configure_tracking_creates_local_experiment(tmp_path: Path) -> None:
    experiment_id = configure_tracking(tmp_path / "mlruns", "hw3-test")

    assert experiment_id
    assert (tmp_path / "mlruns" / experiment_id / "meta.yaml").exists()


def test_logging_helpers_write_a_complete_run(tmp_path: Path) -> None:
    configure_tracking(tmp_path / "mlruns", "hw3-test")
    artifact = tmp_path / "model.pkl"
    artifact.write_bytes(b"model")

    with mlflow.start_run() as run:
        log_tags({"variant": "baseline", "git.commit": "abc", "data.version": "v2"})
        log_params({"config.head": "linear"})
        log_metrics({"map_at_5": 0.5, "ignored": None, "flag": True})
        log_artifact(artifact, "model")
        verify_run_record(
            tags={"variant": "baseline", "git.commit": "abc", "data.version": "v2"},
            params={"config.head": "linear"},
            metrics={"map_at_5": 0.5},
            artifacts=[artifact],
        )

    stored = MlflowClient().get_run(run.info.run_id).data
    assert stored.tags["git.commit"] == "abc"
    assert stored.params["config.head"] == "linear"
    assert stored.metrics["map_at_5"] == 0.5
    assert "ignored" not in stored.metrics
    assert "flag" not in stored.metrics


def test_verify_run_record_reports_missing_requirements() -> None:
    with pytest.raises(ValueError, match="git.commit"):
        verify_run_record(tags={}, params={}, metrics={}, artifacts=[])


def test_param_delta_returns_changed_and_missing_keys() -> None:
    assert param_delta({"a": "1", "b": "2"}, {"a": "1", "b": "3", "c": "4"}) == {"b", "c"}


def test_shared_data_tags_filters_by_prefix() -> None:
    tags = {"data.version": "v2", "git.commit": "abc", "data.seed": "42"}

    assert shared_data_tags(tags) == {"data.version": "v2", "data.seed": "42"}


def test_latest_finished_runs_keeps_newest_finished_per_variant() -> None:
    def run(variant: str, status: str, start_time: int) -> SimpleNamespace:
        return SimpleNamespace(
            info=SimpleNamespace(status=status, start_time=start_time),
            data=SimpleNamespace(tags={"variant": variant}),
        )

    class FakeClient:
        def search_runs(self, experiment_ids, order_by):
            assert order_by == ["attributes.start_time DESC"]
            return [
                run("baseline", "FINISHED", 3),
                run("baseline", "FAILED", 2),
                run("cosine_head", "FINISHED", 1),
            ]

    latest = latest_finished_runs(FakeClient(), "1")

    assert set(latest) == {"baseline", "cosine_head"}
    assert latest["baseline"].info.start_time == 3
