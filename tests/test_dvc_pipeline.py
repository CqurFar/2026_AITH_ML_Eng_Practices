from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DVC_FILE = REPO_ROOT / "dvc.yaml"


def _stages() -> dict:
    payload = yaml.safe_load(DVC_FILE.read_text(encoding="utf-8"))
    return payload["stages"]


def _out_paths(stage: dict) -> set[str]:
    return {entry["path"] if isinstance(entry, dict) else entry for entry in stage["outs"]}


def _dep_paths(stage: dict) -> set[str]:
    return {entry["path"] if isinstance(entry, dict) else entry for entry in stage.get("deps", [])}


def test_pipeline_declares_prepare_train_evaluate() -> None:
    stages = _stages()

    assert {"get_data", "prepare", "train", "evaluate"} <= set(stages)


def test_train_depends_on_prepare_output_and_reads_training_params() -> None:
    train = _stages()["train"]

    assert "data/processed/humpback-whale-identification" in _dep_paths(train)
    assert train["params"] == [{"config.yaml": ["training"]}]


def test_train_outputs_model_metrics_and_oof() -> None:
    assert {
        "artifacts/hw4/model.pkl",
        "artifacts/hw4/metrics.json",
        "artifacts/hw4/oof.json",
    } <= _out_paths(_stages()["train"])


def test_evaluate_consumes_train_oof_and_writes_eval() -> None:
    evaluate = _stages()["evaluate"]

    assert _dep_paths(evaluate) == {"artifacts/hw4/oof.json", "src"}
    assert _out_paths(evaluate) == {"artifacts/hw4/eval.json"}


def test_training_param_change_does_not_touch_data_stages() -> None:
    stages = _stages()

    assert "config.yaml" not in _dep_paths(stages["get_data"])
    assert "config.yaml" not in _dep_paths(stages["prepare"])
    assert "src" not in _dep_paths(stages["get_data"])
    assert _stages()["prepare"]["params"] == [{"config.yaml": ["audit", "preprocessing"]}]
    assert "config.yaml" not in _dep_paths(stages["train"])
    assert stages["train"]["params"] == [{"config.yaml": ["training"]}]


def test_evaluate_reruns_when_evaluation_code_changes() -> None:
    assert "src" in _dep_paths(_stages()["evaluate"])


def test_train_cmd_does_not_override_epochs_or_folds() -> None:
    train = _stages()["train"]

    assert "--epochs" not in train["cmd"]
    assert "--folds" not in train["cmd"]
    assert "--artifacts-dir artifacts/hw4" in train["cmd"]
