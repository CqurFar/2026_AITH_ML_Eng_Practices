from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from src.config import training_config
from src.experiments.tracking import configure_tracking, latest_finished_runs
from src.experiments.variants import VARIANTS, Variant

REGISTRY_NAME = "humpback-whale-hw3"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_MODEL_FILE = _REPO_ROOT / "src" / "experiments" / "whale_model.py"


def version_description(variant: Variant, run, metrics: dict[str, float]) -> str:
    return (
        f"HW-3 {variant.name}: {variant.description}. "
        f"MAP@5={metrics.get('map_at_5', 0):.4f}, "
        f"known={metrics.get('known_map_at_5', 0):.4f}, "
        f"new_whale={metrics.get('new_whale_map_at_5', 0):.4f}. "
        f"data={run.data.tags.get('data.version')} "
        f"git={run.data.tags.get('git.commit', '')[:7]} "
        f"epochs={run.data.params.get('config.epochs')}"
    )


def register_run(
    client: MlflowClient,
    run_id: str,
    variant: Variant,
    model_uri: str,
    sample_image: Path,
    registry_name: str = REGISTRY_NAME,
) -> str:
    run = client.get_run(run_id)
    input_example = pd.DataFrame({"image": [str(sample_image)]})
    output_example = pd.DataFrame(
        {"image": [str(sample_image)], "top1": ["new_whale"], "top5": ["new_whale"]}
    )
    signature = infer_signature(input_example, output_example)
    with mlflow.start_run(run_id=run_id):
        model_info = mlflow.pyfunc.log_model(
            name="pyfunc",
            python_model=str(_MODEL_FILE),
            # MLflow parses a bare Windows path as a "c:" URI scheme.
            artifacts={"model": model_uri},
            signature=signature,
            input_example=input_example,
            registered_model_name=registry_name,
            code_paths=[str(_REPO_ROOT / "src")],
            metadata={
                "variant": variant.name,
                "description": variant.description,
                "data.version": run.data.tags.get("data.version", "unknown"),
                "git.commit": run.data.tags.get("git.commit", "unknown"),
            },
        )
    model_version = next(
        (
            item
            for item in client.search_model_versions(f"name='{registry_name}'")
            if item.run_id == run_id
        ),
        None,
    )
    if model_version is None:
        raise ValueError(f"Registered version for run {run_id} not found: {registry_name}")
    metrics = {
        key: value
        for key in ("map_at_5", "known_map_at_5", "new_whale_map_at_5")
        if (value := run.data.metrics.get(key)) is not None
    }
    version = model_version.version
    client.update_model_version(registry_name, version, version_description(variant, run, metrics))
    for key, value in {
        "variant": variant.name,
        "map_at_5": metrics.get("map_at_5"),
        "data.version": run.data.tags.get("data.version"),
        "git.commit": run.data.tags.get("git.commit"),
        "mlflow.run_id": run_id,
        "model_uri": model_info.model_uri,
    }.items():
        if value is not None:
            client.set_model_version_tag(registry_name, version, key, str(value))
    return version


def main(tracking_dir: Path = Path("mlruns")) -> None:
    configure_tracking(tracking_dir, "hw3")
    client = MlflowClient()
    experiment = client.get_experiment_by_name("hw3")
    if experiment is None:
        raise ValueError("MLflow experiment 'hw3' not found")
    runs = latest_finished_runs(client, experiment.experiment_id)
    train_dir = training_config().data_dir / "train"
    sample_image = next(path for path in sorted(train_dir.iterdir()) if path.is_file())
    if not client.search_registered_models(f"name='{REGISTRY_NAME}'"):
        client.create_registered_model(
            REGISTRY_NAME,
            description=(
                "HW-3 humpback whale identification: MobileNetV3-Small baseline and two "
                "single-axis changes (cosine head, extra unfrozen blocks)."
            ),
        )
    for variant in VARIANTS:
        run = runs.get(variant.name)
        if run is None:
            raise ValueError(f"No finished MLflow run for variant: {variant.name}")
        # The run already stores the trained model under the "model" artifact path.
        model_path = f"{run.info.artifact_uri}/model/model.pkl"
        version = register_run(client, run.info.run_id, variant, model_path, sample_image)
        print(f"{variant.name}: version {version}", flush=True)


if __name__ == "__main__":
    main()
