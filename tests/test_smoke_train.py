from pathlib import Path

from src import smoke_train


def test_run_smoke_trains_model_and_records_artifacts(tmp_path: Path, monkeypatch) -> None:
    calls: dict[str, object] = {}

    def fake_log(config, metrics, artifacts, tracking_dir=None):
        calls["run"] = (config, metrics, list(artifacts))
        return "run-id"

    def fake_register(params, metrics, artifacts):
        calls["version"] = (params, metrics, list(artifacts))
        return "0.1.0"

    monkeypatch.setattr(smoke_train, "log_smoke_run", fake_log)
    monkeypatch.setattr(smoke_train, "register_model_version", fake_register)

    result = smoke_train.run_smoke(tmp_path / "artifacts")

    assert result["model_version"] == "0.1.0"
    assert result["map_at_5"] > 0
    assert (tmp_path / "artifacts" / "metrics.json").is_file()
    assert (tmp_path / "artifacts" / "model.pkl").is_file()
    config, metrics, artifacts = calls["run"]
    assert config.epochs == 1
    assert config.pretrained is False
    assert "known_map_at_5" in metrics
    assert any(path.name == "model.pkl" for path in artifacts)
