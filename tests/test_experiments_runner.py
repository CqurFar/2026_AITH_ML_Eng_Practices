import hashlib
import json
import runpy
import sys
from pathlib import Path

import pytest
import yaml
from mlflow.tracking import MlflowClient
from src.config import training_config
from src.data import Record
from src.experiments import runner
from src.utils import fingerprint


def _config(tmp_path: Path):
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "train.csv").write_text(
        "Image,Id\nfirst.png,whale_a\nsecond.png,whale_b\n", encoding="utf-8"
    )
    processed = tmp_path / "processed"
    processed.mkdir()
    (processed / "splits_manifest.json").write_text(
        json.dumps({"version": 2, "fingerprint": "fp", "seed": 42, "n_folds": 3}),
        encoding="utf-8",
    )
    (processed / "audit_report.json").write_text(
        json.dumps({"pixel_sha256": {}, "sha256": {}, "issues": []}), encoding="utf-8"
    )
    return training_config(
        data_dir=raw, processed_dir=processed, artifacts_dir=tmp_path / "artifacts"
    )


def _write_manifest_fingerprint(config, fingerprint: str) -> None:
    path = config.processed_dir / "splits_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["fingerprint"] = fingerprint
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_load_or_build_splits_uses_manifest_without_prepare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    sentinel = ["split"]
    record = Record("first.png", "whale_a", tmp_path / "first.png", "digest")
    expected = fingerprint({"labels": [("first.png", "whale_a")], "sha256": {}})
    _write_manifest_fingerprint(config, expected)

    def unexpected_prepare(*_args):
        raise AssertionError("prepare must not run")

    monkeypatch.setattr(runner, "prepare", unexpected_prepare)
    monkeypatch.setattr(runner, "load_records", lambda *_args: [record])
    monkeypatch.setattr(runner, "build_folds", lambda *_args: (sentinel, {}, []))

    assert runner.load_or_build_splits(config) is sentinel


def test_load_or_build_splits_rejects_stale_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    record = Record("first.png", "whale_a", tmp_path / "first.png", "digest")
    monkeypatch.setattr(runner, "load_records", lambda *_args: [record])

    with pytest.raises(ValueError, match="stale"):
        runner.load_or_build_splits(config)


def test_load_or_build_splits_rejects_manifest_mismatch(tmp_path: Path) -> None:
    config = _config(tmp_path)
    manifest_path = config.processed_dir / "splits_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["seed"] = 1
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="seed/n_folds"):
        runner.load_or_build_splits(config)


def test_data_version_reads_manifest_and_dvc_lock(tmp_path: Path) -> None:
    config = _config(tmp_path)
    lock = tmp_path / "dvc.lock"
    lock.write_text(
        yaml.safe_dump({"stages": {"prepare": {"outs": [{"path": "processed", "md5": "abc"}]}}}),
        encoding="utf-8",
    )

    tags = runner.data_version(config, dvc_lock=lock)

    assert tags["data.version"] == "data-v2"
    assert tags["data.fingerprint"] == "fp"
    assert tags["data.dvc_md5"] == "abc"
    assert (
        tags["data.train_csv_sha256"]
        == hashlib.sha256((config.data_dir / "train.csv").read_bytes()).hexdigest()
    )


def test_data_version_omits_missing_dvc_md5(tmp_path: Path) -> None:
    config = _config(tmp_path)

    tags = runner.data_version(config, dvc_lock=tmp_path / "missing.lock")

    assert "data.dvc_md5" not in tags
    assert tags["data.fingerprint"] == "fp"


def test_run_experiments_logs_three_complete_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    split = object()
    monkeypatch.setattr(runner, "load_or_build_splits", lambda _config: [split])
    monkeypatch.setattr(runner, "code_version", lambda: "abc123")
    monkeypatch.setattr(runner, "git_dirty", lambda: False)

    seen_epochs = []

    def fake_train(variant_config, splits):
        assert splits == [split]
        seen_epochs.append(variant_config.epochs)
        run_id = f"{variant_config.head}-{variant_config.sampler}-{variant_config.unfrozen_blocks}"
        run_dir = variant_config.artifacts_dir / "runs" / run_id
        run_dir.mkdir(parents=True)
        for name in ("model.pkl", "metrics.json", "splits_manifest.json"):
            (run_dir / name).write_bytes(b"payload")
        return {
            "run_id": run_id,
            "map_at_5": 0.5,
            "threshold": 0.4,
            "runtime_seconds": 1.0,
            "environment": {"device": "cpu", "git_commit": "abc123"},
            "protocol": "test",
            "final_history": [{"epoch": 1.0, "loss": 1.0, "head_lr": 0.001}],
        }

    monkeypatch.setattr(runner, "train", fake_train)

    records = runner.run_experiments(base_config=config, tracking_dir=tmp_path / "mlruns", epochs=1)

    assert seen_epochs == [1, 1, 1]

    assert [record["variant"] for record in records] == [
        "baseline",
        "cosine_head",
        "unfrozen_blocks",
    ]
    client = MlflowClient()
    experiment = client.get_experiment_by_name("hw3")
    assert experiment is not None
    assert len(client.search_runs([experiment.experiment_id])) == 3
    runs = [client.get_run(record["mlflow_run_id"]) for record in records]
    for run in runs:
        assert run.data.tags["variant"] in {"baseline", "cosine_head", "unfrozen_blocks"}
        assert run.data.tags["git.commit"] == "abc123"
        assert run.data.tags["data.version"] == "data-v2"
        assert run.data.tags["data.fingerprint"] == "fp"
        assert run.data.params["config.seed"] == "42"
        assert "run_id" not in run.data.params
        assert "runtime_seconds" not in run.data.params
        assert run.data.tags["training.run_id"].startswith(run.data.params["config.head"])
        assert run.data.params["config.epochs"] == "1"
        assert run.data.metrics["map_at_5"] == 0.5
        assert [artifact.path for artifact in client.list_artifacts(run.info.run_id, "model")] == [
            "model/model.pkl"
        ]
    assert {run.data.tags["data.fingerprint"] for run in runs} == {"fp"}
    baseline, cosine, unfrozen = [run.data.params for run in runs]
    assert baseline["config.head"] == "linear"
    assert cosine["config.head"] == "cosine"
    assert baseline["config.unfrozen_blocks"] == "3"
    assert unfrozen["config.unfrozen_blocks"] == "6"


def test_config_param_delta_ignores_paths_and_run_metadata() -> None:
    baseline = {"config.head": "linear", "config.artifacts_dir": "a", "run_id": "1"}
    variant = {"config.head": "cosine", "config.artifacts_dir": "b", "run_id": "2"}

    assert runner.config_param_delta(baseline, variant) == {"config.head"}


def test_runner_module_entrypoint_prints_help(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["runner", "--help"])

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_module("src.experiments.runner", run_name="__main__")

    assert exc_info.value.code == 0
    assert "--variants" in capsys.readouterr().out
