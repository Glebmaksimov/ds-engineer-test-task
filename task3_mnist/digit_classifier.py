"""Task 3. MNIST classifier. Full task text: TASK.md.

DigitClassifier takes a 28x28x1 image and returns one digit (int), whatever the
algorithm: cnn, rf or rand. Each model implements DigitClassificationInterface:
``preprocess`` turns the 28x28x1 image into the model's own input format and
``predict`` classifies that input. A new model needs only a new class and an
entry in ``DigitClassifier.MODELS``.

Training is out of scope (see TASK.md): the CNN keeps randomly initialized
weights and the random forest is fitted on random placeholder data, so the
predictions are meaningless and only demonstrate the structure.

Run: python digit_classifier.py
"""

from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from torch import nn

IMAGE_SIZE = 28
CROP_SIZE = 10
NUM_CLASSES = 10

InputT = TypeVar("InputT")


class DigitClassificationInterface(ABC, Generic[InputT]):
    """Interface for digit classification models."""

    @abstractmethod
    def preprocess(self, image: np.ndarray) -> InputT:
        """Convert a 28x28x1 image into the model-specific input."""

    @abstractmethod
    def predict(self, x: InputT) -> int:
        """Return the predicted digit for the model-specific input ``x``."""


class CNNModel(DigitClassificationInterface[torch.Tensor]):
    """Convolutional neural network. Input: tensor 28x28x1."""

    def __init__(self) -> None:
        self.network = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, NUM_CLASSES),
        )
        self.network.eval()

    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(image, dtype=torch.float32)

    def predict(self, x: torch.Tensor) -> int:
        # PyTorch expects (batch, channels, height, width); the input is (28, 28, 1).
        batch = x.permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            logits = self.network(batch)
        return int(logits.argmax(dim=1).item())


class RandomForestModel(DigitClassificationInterface[np.ndarray]):
    """Random forest classifier. Input: 1-d numpy array of length 784."""

    def __init__(self) -> None:
        self.model = RandomForestClassifier(n_estimators=10, random_state=42)
        # Placeholder fit so that predict is callable; real training is out of scope.
        rng = np.random.default_rng(42)
        placeholder_x = rng.random((NUM_CLASSES * 10, IMAGE_SIZE * IMAGE_SIZE))
        placeholder_y = np.arange(NUM_CLASSES * 10) % NUM_CLASSES
        self.model.fit(placeholder_x, placeholder_y)

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        return image.reshape(-1)

    def predict(self, x: np.ndarray) -> int:
        return int(self.model.predict(x.reshape(1, -1))[0])


class RandomModel(DigitClassificationInterface[np.ndarray]):
    """Returns a random digit. Input: 10x10 numpy array, the center crop of the image."""

    def __init__(self) -> None:
        self.rng = np.random.default_rng()

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        start = (IMAGE_SIZE - CROP_SIZE) // 2
        return image[start : start + CROP_SIZE, start : start + CROP_SIZE, 0]

    def predict(self, x: np.ndarray) -> int:
        return int(self.rng.integers(NUM_CLASSES))


class DigitClassifier:
    """Classifies a 28x28x1 image with the selected algorithm: cnn, rf or rand."""

    MODELS: dict[str, type[DigitClassificationInterface[Any]]] = {
        "cnn": CNNModel,
        "rf": RandomForestModel,
        "rand": RandomModel,
    }

    def __init__(self, algorithm: str) -> None:
        if algorithm not in self.MODELS:
            raise ValueError(
                f"Unknown algorithm {algorithm!r}, expected one of {list(self.MODELS)}"
            )
        self.model = self.MODELS[algorithm]()

    def train(self) -> None:
        raise NotImplementedError("Training is out of scope for this task.")

    def predict(self, image: np.ndarray) -> int:
        """Return the predicted digit for a 28x28x1 image."""
        return self.model.predict(self.model.preprocess(image))


def main() -> None:
    image = np.random.rand(IMAGE_SIZE, IMAGE_SIZE, 1)
    for algorithm in DigitClassifier.MODELS:
        print(f"{algorithm}: {DigitClassifier(algorithm).predict(image)}")


if __name__ == "__main__":
    main()
