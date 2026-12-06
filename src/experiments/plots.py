from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mlflow.tracking import MlflowClient

from src.config import training_config
from src.experiments.tracking import latest_finished_runs
from src.experiments.variants import VARIANTS

COLORS = ("#8c8c8c", "#4c78a8", "#f58518", "#54a24b")
DISPLAY_NAMES = {variant.name: f"model {index:02d}" for index, variant in enumerate(VARIANTS, 1)}


def display_name(variant: str) -> str:
    return DISPLAY_NAMES.get(variant, variant)


def plot_loss_curves(histories: dict[str, list[tuple[int, float]]], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "loss_curves.png"
    _, axis = plt.subplots(figsize=(8, 5))
    for index, (name, history) in enumerate(histories.items()):
        axis.plot(
            [step for step, _ in history],
            [loss for _, loss in history],
            marker="o",
            label=name,
            color=COLORS[index % len(COLORS)],
        )
    axis.set_xlabel("epoch")
    axis.set_ylabel("train loss")
    axis.set_title("HW-3 training loss")
    axis.grid(alpha=0.3)
    axis.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_per_model_loss(histories: dict[str, list[tuple[int, float]]], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "loss_curves_per_model.png"
    _, axes = plt.subplots(1, len(histories), figsize=(4 * len(histories), 4), sharey=True)
    axes = list(axes) if len(histories) > 1 else [axes]
    for axis, (name, history), color in zip(axes, histories.items(), COLORS):
        axis.plot(
            [step for step, _ in history],
            [loss for _, loss in history],
            marker="o",
            color=color,
        )
        axis.set_title(name)
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("train loss")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_metric_comparison(values: dict[str, float], metric: str, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"{metric}.png"
    _, axis = plt.subplots(figsize=(7, 4))
    bars = axis.bar(list(values), list(values.values()), color=COLORS)
    axis.bar_label(bars, fmt="%.4f")
    axis.set_title(f"HW-3 {metric}")
    axis.set_ylim(0, max(values.values()) * 1.25 if values else 1)
    axis.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def log_plots(client: MlflowClient, run_ids: list[str], paths: list[Path]) -> None:
    for run_id in run_ids:
        for path in paths:
            client.log_artifact(run_id, str(path), artifact_path="plots")


def main(tracking_dir: Path = Path("mlruns"), output_dir: Path | None = None) -> list[Path]:
    client = MlflowClient(tracking_uri=tracking_dir.resolve().as_uri())
    experiment = client.get_experiment_by_name("hw3")
    if experiment is None:
        raise ValueError("MLflow experiment 'hw3' not found")
    runs = list(latest_finished_runs(client, experiment.experiment_id).values())
    histories = {
        display_name(run.data.tags["variant"]): sorted(
            (entry.step, entry.value)
            for entry in client.get_metric_history(run.info.run_id, "epoch.loss")
        )
        for run in runs
    }
    destination = output_dir or training_config().artifacts_dir.parent / "hw3" / "plots"
    paths = [plot_loss_curves(histories, destination), plot_per_model_loss(histories, destination)]
    for metric in ("map_at_5", "known_map_at_5"):
        values = {
            display_name(run.data.tags["variant"]): run.data.metrics[metric]
            for run in runs
            if metric in run.data.metrics
        }
        if values:
            paths.append(plot_metric_comparison(values, metric, destination))
    log_plots(client, [run.info.run_id for run in runs], paths)
    return paths


if __name__ == "__main__":
    for path in main():
        print(path, flush=True)
