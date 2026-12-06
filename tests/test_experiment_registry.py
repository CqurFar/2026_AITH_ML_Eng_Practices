from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
from PIL import Image
from src.config import PreprocessingConfig
from src.experiments.registry import version_description
from src.experiments.variants import VARIANTS
from src.experiments.whale_model import WhaleClassifier
from src.models.model_building import make_model


def _artifact(tmp_path: Path, classes: list[str]) -> Path:
    model = make_model(len(classes), pretrained=False, dropout=0.0)
    path = tmp_path / "model.pkl"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": classes,
            "threshold": 0.5,
            "preprocessing": PreprocessingConfig.from_dict(
                {
                    "target_height": 32,
                    "target_width": 48,
                    "interpolation": "bilinear",
                    "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225],
                }
            ).to_dict(),
            "architecture": {"name": "mobilenet_v3_small", "head": "linear"},
        },
        path,
    )
    return path


def test_pyfunc_wrapper_predicts_top_candidates(tmp_path: Path) -> None:
    artifact = _artifact(tmp_path, ["whale_a", "whale_b"])
    image = tmp_path / "sample.png"
    Image.new("RGB", (60, 40), color=(10, 20, 30)).save(image)
    classifier = WhaleClassifier()
    classifier.load_context(SimpleNamespace(artifacts={"model": str(artifact)}))

    output = classifier.predict(None, pd.DataFrame({"image": [str(image)]}))

    assert list(output.columns) == ["image", "top1", "top5"]
    assert output.loc[0, "image"] == str(image)
    assert output.loc[0, "top1"] in {"whale_a", "whale_b", "new_whale"}
    assert len(output.loc[0, "top5"].split()) <= 3


def test_version_description_includes_variant_metrics_and_provenance() -> None:
    run = SimpleNamespace(
        data=SimpleNamespace(
            tags={"data.version": "data-v2", "git.commit": "abc123"},
            params={"config.epochs": "5"},
        )
    )

    description = version_description(VARIANTS[0], run, {"map_at_5": 0.5973})

    assert "baseline" in description
    assert "MAP@5=0.5973" in description
    assert "data=data-v2" in description
    assert "git=abc123" in description
    assert "epochs=5" in description
