import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

import mlflow
import yaml

from src.config import COMPETITION, TrainingConfig, training_config
from src.data import Split
from src.data.data import build_folds, load_records
from src.data.prepare_data import prepare
from src.experiments.tracking import (
    configure_tracking,
    flatten,
    log_artifact,
    log_metrics,
    log_params,
    log_tags,
    to_metric_value,
    verify_run_record,
)
from src.experiments.variants import VARIANTS, Variant, variant_config
from src.models.model_building import code_version, git_dirty, train
from src.steps import step
from src.utils import fingerprint, sha256_file

_REPO_ROOT = Path(__file__).resolve().parents[2]


def load_or_build_splits(config: TrainingConfig) -> list[Split]:
    manifest_path = config.processed_dir / "splits_manifest.json"
    report_path = config.processed_dir / "audit_report.json"
    if not manifest_path.is_file() or not report_path.is_file():
        return prepare(config.data_dir, config.processed_dir, config.seed, config.n_folds)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("seed") != config.seed or manifest.get("n_folds") != config.n_folds:
        raise ValueError("splits manifest does not match config seed/n_folds")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    records = load_records(config.data_dir, report)
    expected = fingerprint(
        {
            "labels": sorted((record.image, record.identity) for record in records),
            "sha256": report["sha256"],
        }
    )
    if manifest.get("fingerprint") != expected:
        raise ValueError("splits manifest is stale: it does not match the current data")
    splits, _conflicts, _unknown = build_folds(records, config.seed, config.n_folds)
    return splits


def data_version(config: TrainingConfig, dvc_lock: Path | None = None) -> dict[str, str]:
    manifest = json.loads(
        (config.processed_dir / "splits_manifest.json").read_text(encoding="utf-8")
    )
    version = manifest.get("version")
    tags = {
        "data.version": f"data-v{version}" if version is not None else "unknown",
        "data.fingerprint": str(manifest.get("fingerprint", "unknown")),
        "data.content_fingerprint": str(manifest.get("content_fingerprint", "unknown")),
        "data.class_map_hash": str(manifest.get("class_map_hash", "unknown")),
        "data.seed": str(manifest.get("seed")),
        "data.n_folds": str(manifest.get("n_folds")),
        "data.train_csv_sha256": sha256_file(config.data_dir / "train.csv"),
    }
    lock = dvc_lock if dvc_lock is not None else _REPO_ROOT / "dvc.lock"
    if lock.is_file():
        payload = yaml.safe_load(lock.read_text(encoding="utf-8")) or {}
        for output in payload.get("stages", {}).get("prepare", {}).get("outs", []):
            path = output.get("path")
            if path and (lock.parent / str(path)).resolve() == config.processed_dir.resolve():
                if output.get("md5"):
                    tags["data.dvc_md5"] = str(output["md5"])
                break
    return tags


def run_experiment(
    variant: Variant,
    *,
    base_config: TrainingConfig,
    splits: Sequence[Split],
    data_tags: dict[str, str],
) -> dict[str, object]:
    config = variant_config(variant, base_config)
    with mlflow.start_run(run_name=variant.name) as run:
        tags = {
            **data_tags,
            "variant": variant.name,
            "variant.description": variant.description,
            "variant.overrides": json.dumps(dict(variant.overrides), sort_keys=True),
            "git.commit": code_version() or "unknown",
            "git.dirty": str(git_dirty()).lower(),
            "dataset": COMPETITION,
        }
        log_tags(tags)
        metrics = train(config, list(splits))
        tags["training.run_id"] = str(metrics["run_id"])
        log_tags({"training.run_id": tags["training.run_id"]})
        params = {
            **flatten("config", asdict(config)),
            **flatten("environment", metrics["environment"]),
            "protocol": metrics["protocol"],
        }
        log_params(params)
        log_metrics(metrics)
        for entry in metrics["final_history"]:
            log_metrics(
                {f"epoch.{key}": value for key, value in entry.items() if key != "epoch"},
                step=int(entry["epoch"]),
            )
        run_dir = config.artifacts_dir / "runs" / str(metrics["run_id"])
        artifacts = [
            run_dir / "model.pkl",
            run_dir / "metrics.json",
            run_dir / "splits_manifest.json",
        ]
        log_artifact(artifacts[0], "model")
        log_artifact(artifacts[1], "metrics")
        log_artifact(artifacts[2], "data")
        numeric = {
            key: value for key, value in metrics.items() if to_metric_value(value) is not None
        }
        verify_run_record(tags=tags, params=params, metrics=numeric, artifacts=artifacts)
        return {
            "variant": variant.name,
            "mlflow_run_id": run.info.run_id,
            "metrics": metrics,
        }


PATH_PARAMS = frozenset({"artifacts_dir", "checkpoints_dir", "logs_dir", "train_dir"})


def config_param_delta(a: dict[str, str], b: dict[str, str]) -> set[str]:
    keys = {key for key in set(a) | set(b) if key.startswith("config.")}
    return {
        key for key in keys if key.split(".", 1)[1] not in PATH_PARAMS and a.get(key) != b.get(key)
    }


def verify_declared_deltas(records: Sequence[dict[str, object]]) -> None:
    """Read the persisted runs back and check they differ only by declared overrides."""
    client = mlflow.MlflowClient()
    params = {
        str(record["variant"]): client.get_run(str(record["mlflow_run_id"])).data.params
        for record in records
    }
    if "baseline" not in params:
        return
    for variant in VARIANTS:
        if variant.name == "baseline" or variant.name not in params:
            continue
        actual = config_param_delta(params["baseline"], params[variant.name])
        expected = {f"config.{field}" for field in variant.overrides}
        if actual != expected:
            raise ValueError(
                f"{variant.name} differs from baseline in {sorted(actual)}, "
                f"expected {sorted(expected)}"
            )


def run_experiments(
    base_config: TrainingConfig | None = None,
    tracking_dir: Path | None = None,
    variants: Sequence[Variant] = VARIANTS,
    epochs: int | None = None,
) -> list[dict[str, object]]:
    base = base_config or training_config()
    if epochs is not None:
        base = replace(base, epochs=epochs)
    # HW-3 artifacts live next to the baseline artifacts root, never inside it.
    base = replace(base, artifacts_dir=base.artifacts_dir.parent / "hw3")
    splits = load_or_build_splits(base)
    configure_tracking(tracking_dir or Path("mlruns"), "hw3")
    data_tags = data_version(base)
    records = [
        run_experiment(variant, base_config=base, splits=splits, data_tags=data_tags)
        for variant in variants
    ]
    verify_declared_deltas(records)
    return records


@step("experiments")
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", help="comma-separated variant names")
    parser.add_argument("--tracking-dir", type=Path, default=Path("mlruns"))
    parser.add_argument("--epochs", type=int, help="override epochs for every variant")
    args = parser.parse_args()
    names = set(args.variants.split(",")) if args.variants else None
    known = {variant.name for variant in VARIANTS}
    if names is not None and names - known:
        raise SystemExit(f"unknown variants: {sorted(names - known)}")
    variants = tuple(v for v in VARIANTS if names is None or v.name in names)
    for record in run_experiments(
        tracking_dir=args.tracking_dir, variants=variants, epochs=args.epochs
    ):
        print(record["variant"], record["mlflow_run_id"], flush=True)


if __name__ == "__main__":
    main()
