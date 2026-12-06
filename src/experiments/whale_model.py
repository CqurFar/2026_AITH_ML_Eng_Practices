from pathlib import Path

import mlflow
import pandas as pd
import torch
from mlflow.pyfunc import PythonModel

from src.config import PreprocessingConfig
from src.models.model_evaluation import ranked_predictions
from src.models.model_prediction import model_from_checkpoint
from src.preprocessing import load_image, preprocess_image


class WhaleClassifier(PythonModel):
    """PyFunc wrapper around the saved HW-3 model artifact."""

    def load_context(self, context) -> None:
        artifact = torch.load(context.artifacts["model"], map_location="cpu", weights_only=True)
        self.classes = list(artifact["classes"])
        self.threshold = float(artifact["threshold"])
        self.preprocessing = PreprocessingConfig.from_dict(artifact["preprocessing"])
        model = model_from_checkpoint(artifact, self.classes, torch.device("cpu"))
        model.load_state_dict(artifact["state_dict"])
        model.eval()
        self.model = model

    def predict(self, context, model_input, params=None) -> pd.DataFrame:
        paths = model_input["image"] if "image" in model_input else model_input.iloc[:, 0]
        rows = []
        with torch.inference_mode():
            for path in paths:
                image = load_image(Path(str(path)))
                tensor = preprocess_image(image, self.preprocessing).unsqueeze(0)
                probabilities = self.model(tensor).softmax(dim=1)
                candidates = ranked_predictions(probabilities, self.classes, self.threshold)[0]
                rows.append(
                    {
                        "image": str(path),
                        "top1": candidates[0],
                        "top5": " ".join(candidates),
                    }
                )
        return pd.DataFrame(rows)


mlflow.models.set_model(WhaleClassifier())
