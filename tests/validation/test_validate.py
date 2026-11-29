import pandas as pd
import pytest

from src.validation.validate import check_output, validate

# 2 clean and 8 defective vials, like data/test
LABELS = [0, 0] + [1] * 8


class FakeModel:
    """Returns fixed predictions instead of running the CNN."""

    def __init__(self, predictions):
        self.predictions = predictions

    def predict(self, model_input):
        assert len(model_input["instances"]) == len(self.predictions)
        return {"predictions": self.predictions, "confidences": [0.9] * len(self.predictions)}


@pytest.fixture
def test_set(tmp_path):
    names = [f"vial_{i}.jpg" for i in range(len(LABELS))]
    for name in names:
        (tmp_path / name).write_bytes(b"not a real image")
    return pd.DataFrame({"filename": names, "class": LABELS}), tmp_path


def test_a_working_model_passes(test_set):
    assert validate(FakeModel(LABELS), *test_set)


def test_accuracy_is_not_checked(test_set):
    # Calls every vial defective: a poor model, but it works
    assert validate(FakeModel([1] * 10), *test_set)


def test_a_model_that_cannot_read_the_images_fails(test_set):
    assert not validate(FakeModel([None] * 10), *test_set)


def test_valid_output_has_no_problems():
    assert check_output({"predictions": [0, 1], "confidences": [0.2, 0.8]}, 2) == []


@pytest.mark.parametrize(
    "result",
    [
        None,
        {"predictions": [0, 1]},
        {"predictions": [0], "confidences": [0.5]},
        {"predictions": [0, None], "confidences": [0.5, 0.5]},
        {"predictions": [0, 1], "confidences": [0.5, 1.5]},
    ],
    ids=["not a dict", "no confidences", "too few", "unreadable image", "confidence above 1"],
)
def test_malformed_output_is_reported(result):
    assert check_output(result, 2)
