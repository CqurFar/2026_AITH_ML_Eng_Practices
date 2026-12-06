from pathlib import Path

from src.experiments.plots import (
    display_name,
    plot_loss_curves,
    plot_metric_comparison,
    plot_per_model_loss,
)

HISTORIES = {
    "baseline": [(1, 2.1), (2, 1.7), (3, 1.5)],
    "cosine_head": [(1, 2.0), (2, 1.6), (3, 1.3)],
    "pk_triplet": [(1, 1.9), (2, 1.5), (3, 1.1)],
}


def test_variants_are_displayed_as_numbered_models() -> None:
    assert [
        display_name(variant) for variant in ("baseline", "cosine_head", "unfrozen_blocks")
    ] == [
        "model 01",
        "model 02",
        "model 03",
    ]


def test_plots_are_written_for_all_models(tmp_path: Path) -> None:
    paths = [
        plot_loss_curves(HISTORIES, tmp_path),
        plot_per_model_loss(HISTORIES, tmp_path),
        plot_metric_comparison({"baseline": 0.54, "pk_triplet": 0.32}, "map_at_5", tmp_path),
    ]

    assert [path.name for path in paths] == [
        "loss_curves.png",
        "loss_curves_per_model.png",
        "map_at_5.png",
    ]
    assert all(path.stat().st_size > 0 for path in paths)
