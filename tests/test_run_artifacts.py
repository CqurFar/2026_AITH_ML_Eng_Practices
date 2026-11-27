import hashlib
import json
import logging
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from src import utils
from src.config import training_config
from src.data import Record, Split
from src.models import model_building
from torch import nn

from tests.helpers.synthetic_data import make_synthetic_dataset


def _stub_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "train.csv").write_text("Image,Id\ntrain.png,whale_a\n", encoding="utf-8")
    config = training_config(
        data_dir=raw_dir,
        processed_dir=tmp_path / "processed",
        artifacts_dir=tmp_path / "artifacts",
    )
    config.processed_dir.mkdir(parents=True, exist_ok=True)
    (config.processed_dir / "splits_manifest.json").write_text(
        json.dumps({"fingerprint": "stub-dataset"}), encoding="utf-8"
    )
    record = Record("train.png", "whale_a", raw_dir / "train" / "train.png", "digest")
    split = Split(train=[record], known=[], unseen=[], excluded=[])
    prediction = {
        "image": record.image,
        "cohort": "known",
        "target": record.identity,
        "candidates": [record.identity],
    }
    monkeypatch.setattr(model_building, "prepare", lambda *_args: [split])
    monkeypatch.setattr(model_building, "CUDAConfig", lambda: SimpleNamespace(device="cpu"))
    monkeypatch.setattr(model_building, "_file_logger", lambda *_args: logging.getLogger(__name__))
    monkeypatch.setattr(
        model_building,
        "evaluate_fold",
        lambda *_args: ([prediction], {"map_at_5": 1.0, "calibration_samples": 0}, 0.5),
    )
    monkeypatch.setattr(
        model_building, "fit_model", lambda *_args, **_kwargs: (nn.Linear(1, 1), [])
    )
    return config


def _files(directory: Path) -> dict[Path, bytes]:
    return {
        path.relative_to(directory): path.read_bytes()
        for path in directory.rglob("*")
        if path.is_file()
    }


def test_train_publishes_hashed_run_and_updates_latest_last(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _stub_training(tmp_path, monkeypatch)
    real_replace = Path.replace
    replacements = []

    def tracked_replace(source, target):
        target = Path(target)
        if target.name == "latest.json":
            run_dir = next((config.artifacts_dir / "runs").iterdir())
            assert (run_dir / "manifest.json").is_file()
            for filename in ("model.pkl", "metrics.json", "oof.json"):
                assert (config.artifacts_dir / filename).read_bytes() == (
                    run_dir / filename
                ).read_bytes()
        replacements.append(target)
        return real_replace(source, target)

    monkeypatch.setattr(Path, "replace", tracked_replace)
    metrics = model_building.train(config)
    run_dir = config.artifacts_dir / "runs" / metrics["run_id"]

    assert replacements[-1] == config.artifacts_dir / "latest.json"
    assert {path.name for path in run_dir.iterdir()} == {
        "model.pkl",
        "metrics.json",
        "oof.json",
        "environment.json",
        "splits_manifest.json",
        "manifest.json",
    }
    manifest_bytes = (run_dir / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    assert manifest["run_id"] == metrics["run_id"]
    for filename in (
        "model.pkl",
        "metrics.json",
        "oof.json",
        "environment.json",
        "splits_manifest.json",
    ):
        assert (
            manifest["files"][filename]
            == hashlib.sha256((run_dir / filename).read_bytes()).hexdigest()
        )
    assert (run_dir / "splits_manifest.json").read_bytes() == (
        config.processed_dir / "splits_manifest.json"
    ).read_bytes()
    assert metrics["dataset_fingerprint"] == "stub-dataset"
    artifact = torch.load(run_dir / "model.pkl", map_location="cpu", weights_only=True)
    assert artifact["dataset_fingerprint"] == metrics["dataset_fingerprint"]
    assert (
        json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))
        == artifact["environment"]
    )
    latest = json.loads((config.artifacts_dir / "latest.json").read_text(encoding="utf-8"))
    assert latest["run_id"] == metrics["run_id"]
    assert latest["manifest_sha256"] == hashlib.sha256(manifest_bytes).hexdigest()
    for filename in ("model.pkl", "metrics.json", "oof.json"):
        assert (config.artifacts_dir / filename).read_bytes() == (run_dir / filename).read_bytes()


def test_publish_run_fsyncs_every_staged_file_before_hashing_and_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _stub_training(tmp_path, monkeypatch)
    run_id = "20261126T120000000000Z"
    run_dir = config.artifacts_dir / "runs" / run_id
    staged_files = {
        "model.pkl",
        "metrics.json",
        "oof.json",
        "environment.json",
        "splits_manifest.json",
        "manifest.json",
    }
    durable: set[Path] = set()
    real_fsync_file = utils.fsync_file
    real_sha256_file = model_building.sha256_file
    real_replace = Path.replace

    def tracked_fsync(path: Path) -> None:
        path = Path(path)
        real_fsync_file(path)
        durable.add(path)

    def tracked_sha256(path: Path, *args, **kwargs):
        path = Path(path)
        assert path in durable, f"hashed before fsync: {path.name}"
        return real_sha256_file(path, *args, **kwargs)

    def tracked_replace(source, target):
        source, target = Path(source), Path(target)
        if source in durable:
            durable.add(target)
        if target == run_dir:
            missing = sorted(
                filename for filename in staged_files if source / filename not in durable
            )
            assert not missing, f"published before fsync: {missing}"
            durable.update(target / filename for filename in staged_files)
        return real_replace(source, target)

    monkeypatch.setattr(utils, "fsync_file", tracked_fsync)
    monkeypatch.setattr(model_building, "fsync_file", tracked_fsync)
    monkeypatch.setattr(model_building, "sha256_file", tracked_sha256)
    monkeypatch.setattr(Path, "replace", tracked_replace)

    published_dir, manifest_sha256 = model_building._publish_run(
        config, run_id, {"environment": {}}, {}, []
    )

    assert published_dir == run_dir
    assert manifest_sha256 == hashlib.sha256((run_dir / "manifest.json").read_bytes()).hexdigest()


def test_publish_compatibility_fsyncs_each_copy_before_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _stub_training(tmp_path, monkeypatch)
    run_dir = config.artifacts_dir / "runs" / "run"
    run_dir.mkdir(parents=True)
    contents = {"model.pkl": b"model", "metrics.json": b"metrics", "oof.json": b"oof"}
    for filename, content in contents.items():
        (run_dir / filename).write_bytes(content)
    events: list[tuple[str, str]] = []
    real_fsync_file = model_building.fsync_file
    real_replace = Path.replace

    def tracked_fsync(path: Path) -> None:
        real_fsync_file(path)
        events.append(("fsync", path.name))

    def tracked_replace(source, target):
        events.append(("replace", Path(target).name))
        return real_replace(source, target)

    monkeypatch.setattr(model_building, "fsync_file", tracked_fsync)
    monkeypatch.setattr(Path, "replace", tracked_replace)

    model_building._publish_compatibility(config, run_dir)

    assert events == [
        ("fsync", "model.pkl"),
        ("replace", "model.pkl"),
        ("fsync", "metrics.json"),
        ("replace", "metrics.json"),
        ("fsync", "oof.json"),
        ("replace", "oof.json"),
    ]
    assert {filename: (config.artifacts_dir / filename).read_bytes() for filename in contents} == (
        contents
    )


def test_image_digest_change_changes_published_dataset_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_dir = make_synthetic_dataset(tmp_path / "raw", n_identities=2, images_per_identity=2)
    config = training_config(
        data_dir=raw_dir,
        processed_dir=tmp_path / "processed",
        artifacts_dir=tmp_path / "artifacts",
    )
    prediction = {
        "image": "whale_0_0.png",
        "cohort": "known",
        "target": "whale_0",
        "candidates": ["whale_0"],
    }
    monkeypatch.setattr(model_building, "CUDAConfig", lambda: SimpleNamespace(device="cpu"))
    monkeypatch.setattr(model_building, "_file_logger", lambda *_args: logging.getLogger(__name__))
    monkeypatch.setattr(
        model_building,
        "evaluate_fold",
        lambda *_args: ([prediction], {"map_at_5": 1.0, "calibration_samples": 0}, 0.5),
    )
    monkeypatch.setattr(
        model_building, "fit_model", lambda *_args, **_kwargs: (nn.Linear(1, 1), [])
    )

    first = model_building.train(config)
    first_manifest = (config.processed_dir / "splits_manifest.json").read_bytes()
    Image.new("RGB", (24, 16), color=(255, 0, 0)).save(raw_dir / "train" / "whale_0_0.png")
    second = model_building.train(config)
    second_manifest = (config.processed_dir / "splits_manifest.json").read_bytes()

    assert first["train_csv_sha256"] == second["train_csv_sha256"]
    assert first["dataset_fingerprint"] != second["dataset_fingerprint"]
    for metrics, expected_manifest in ((first, first_manifest), (second, second_manifest)):
        run_dir = config.artifacts_dir / "runs" / metrics["run_id"]
        artifact = torch.load(run_dir / "model.pkl", map_location="cpu", weights_only=True)
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        assert artifact["dataset_fingerprint"] == metrics["dataset_fingerprint"]
        assert (run_dir / "splits_manifest.json").read_bytes() == expected_manifest
        assert (
            manifest["files"]["splits_manifest.json"]
            == hashlib.sha256((run_dir / "splits_manifest.json").read_bytes()).hexdigest()
        )


def test_train_metrics_report_coverage_and_custom_open_set_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _stub_training(tmp_path, monkeypatch)

    def record(image: str, identity: str, digest: str) -> Record:
        return Record(image, identity, config.data_dir / "train" / image, digest)

    singleton_train = [
        record("singleton_a_1.png", "singleton_a", "singleton-a"),
        record("singleton_a_2.png", "singleton_a", "singleton-a"),
        record("singleton_b.png", "singleton_b", "singleton-b"),
        record("whale_train.png", "whale_a", "whale-train"),
    ]
    known = [
        record("known_1.png", "whale_a", "known-1"),
        record("known_2.png", "whale_a", "known-2"),
    ]
    shared_excluded = record("shared_excluded.png", "conflict", "conflict-shared")
    splits = [
        Split(
            train=singleton_train,
            known=[known[0]],
            unseen=[],
            excluded=[shared_excluded, record("excluded_a.png", "conflict", "conflict-a")],
        ),
        Split(
            train=singleton_train,
            known=[known[1]],
            unseen=[],
            excluded=[shared_excluded, record("excluded_b.png", "conflict", "conflict-b")],
        ),
    ]
    calibration_sizes = {1: 2, 2: 3}
    monkeypatch.setattr(model_building, "prepare", lambda *_args: splits)

    def fake_evaluate_fold(_split, fold, *_args):
        prediction = {
            "image": known[fold - 1].image,
            "cohort": "known",
            "target": "whale_a",
            "candidates": ["whale_a"],
        }
        return [prediction], {"map_at_5": 1.0, "calibration_samples": calibration_sizes[fold]}, 0.5

    monkeypatch.setattr(model_building, "evaluate_fold", fake_evaluate_fold)

    metrics = model_building.train(config)

    assert metrics["evaluated_samples"] == 2
    assert metrics["calibration_samples"] == 5
    assert metrics["excluded_samples"] == 3
    assert metrics["singleton_train_only"] == 2
    assert metrics["protocol"] == (
        "custom open-set assignment: digest-grouped CV folds, identity-grouped calibration, "
        "digest-grouped new_whale"
    )


def test_train_metrics_record_environment_and_git_dirty_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _stub_training(tmp_path, monkeypatch)

    def fake_git(command, **_kwargs):
        output = {
            ("git", "rev-parse", "HEAD"): "abc123\n",
            ("git", "status", "--porcelain"): " M src/models/model_building.py\n",
        }[tuple(command)]
        return subprocess.CompletedProcess(command, 0, stdout=output, stderr="")

    monkeypatch.setattr(model_building.subprocess, "run", fake_git)

    metrics = model_building.train(config)

    assert metrics["git_commit"] == "abc123"
    assert metrics["git_dirty"] is True
    assert metrics["environment"]["git_commit"] == "abc123"
    assert metrics["environment"]["git_dirty"] is True
    assert {
        "platform",
        "python",
        "torch",
        "torchvision",
        "cuda",
        "device",
        "git_commit",
        "git_dirty",
    } <= metrics["environment"].keys()


def test_train_keeps_previous_runs_immutable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _stub_training(tmp_path, monkeypatch)
    first = model_building.train(config)
    first_dir = config.artifacts_dir / "runs" / first["run_id"]
    first_files = _files(first_dir)

    second = model_building.train(config)
    second_dir = config.artifacts_dir / "runs" / second["run_id"]

    assert second_dir.is_dir()
    assert first["run_id"] != second["run_id"]
    assert _files(first_dir) == first_files
    latest = json.loads((config.artifacts_dir / "latest.json").read_text(encoding="utf-8"))
    assert latest["run_id"] == second["run_id"]


def test_failed_run_publication_preserves_latest_and_compatibility_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _stub_training(tmp_path, monkeypatch)
    model_building.train(config)
    before = _files(config.artifacts_dir)
    real_replace = Path.replace

    def failing_replace(source, target):
        if Path(target).parent.name == "runs":
            raise OSError("publication failed")
        return real_replace(source, target)

    monkeypatch.setattr(Path, "replace", failing_replace)
    with pytest.raises(OSError, match="publication failed"):
        model_building.train(config)

    assert _files(config.artifacts_dir) == before


def test_existing_run_is_never_overwritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = _stub_training(tmp_path, monkeypatch)

    monkeypatch.setattr(model_building, "utc_run_id", lambda: "20261125T120000000000Z")
    first = model_building.train(config)
    run_dir = config.artifacts_dir / "runs" / first["run_id"]
    sentinel = run_dir / "foreign.txt"
    sentinel.write_text("keep me", encoding="utf-8")
    before = _files(config.artifacts_dir)

    with pytest.raises(FileExistsError):
        model_building.train(config)

    assert _files(config.artifacts_dir) == before
    assert sentinel.read_text(encoding="utf-8") == "keep me"
