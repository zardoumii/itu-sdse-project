"""Validate an exported model: `python -m src.validation.validate`.

Loads the model from models/model the way the serving container does and
classifies the held-out test images in data/test (tracked with DVC, never
used for training). The images are sent base64 encoded, like a request to
/invocations.

Fails (exit code 1) if the model can't be loaded or doesn't return one valid
prediction and confidence per image. Accuracy is logged but not checked: this
validates that the right kind of model was trained and exported, not how good
it is.
"""

import argparse
import base64
import logging
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from src.training.config import PROJ_ROOT, TEST_DATA_DIR, TEST_METADATA_PATH
from src.training.data import download_files_from_metadata

logger = logging.getLogger(__name__)

MODEL_DIR = PROJ_ROOT / "models" / "model"
CLASS_NAMES = {0: "clean", 1: "defective"}


def check_output(result, num_images: int) -> list[str]:
    """Return what is wrong with the model's output; empty if nothing is."""
    if not isinstance(result, dict):
        return [f"expected a dict, got {type(result).__name__}"]
    missing = [key for key in ("predictions", "confidences") if key not in result]
    if missing:
        return [f"missing keys: {', '.join(missing)}"]

    problems = []
    predictions, confidences = result["predictions"], result["confidences"]
    if len(predictions) != num_images or len(confidences) != num_images:
        problems.append(
            f"expected {num_images} predictions and confidences, "
            f"got {len(predictions)} and {len(confidences)}"
        )
    problems += [f"invalid prediction {p!r}" for p in predictions if p not in CLASS_NAMES]
    problems += [
        f"confidence {c!r} is not between 0 and 1"
        for c in confidences
        if not isinstance(c, (int, float)) or not 0 <= c <= 1
    ]
    return problems


def validate(model, metadata: pd.DataFrame, image_dir: Path) -> bool:
    """Classify the test images with the model; True if its output is valid."""
    images = [
        base64.b64encode((image_dir / name).read_bytes()).decode("ascii")
        for name in metadata["filename"]
    ]
    result = model.predict({"instances": images})

    problems = check_output(result, len(images))
    if problems:
        for problem in problems:
            logger.error("Bad model output: %s", problem)
        return False

    for name, label, predicted, confidence in zip(
        metadata["filename"], metadata["class"], result["predictions"], result["confidences"]
    ):
        mark = "ok   " if predicted == label else "WRONG"
        logger.info(
            "%s %s: %s, predicted %s (%.4f)",
            mark, name, CLASS_NAMES[label], CLASS_NAMES[predicted], confidence,
        )

    logger.info(
        "Accuracy %.2f, balanced accuracy %.2f (logged, not checked)",
        accuracy_score(metadata["class"], result["predictions"]),
        balanced_accuracy_score(metadata["class"], result["predictions"]),
    )
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an exported model on the test images.")
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    args = parser.parse_args()

    # Imported here so --help works without loading MLflow
    import mlflow.pyfunc

    download_files_from_metadata(TEST_METADATA_PATH, TEST_DATA_DIR, "test/")
    metadata = pd.read_csv(TEST_METADATA_PATH)
    model = mlflow.pyfunc.load_model(str(args.model_dir))

    if not validate(model, metadata, TEST_DATA_DIR):
        logger.error("Model validation failed")
        sys.exit(1)
    logger.info("Model validation passed")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    main()
