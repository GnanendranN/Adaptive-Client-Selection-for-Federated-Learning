
from typing import Dict

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def load_digits_dataset(
    test_size: float = 0.20,
    random_state: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Load and prepare the sklearn handwritten-digits dataset.

    Images are flattened from 8x8 to 64 features and normalized
    from the original 0-16 range to the 0-1 range.

    Returns:
        Dictionary containing training and test features and labels.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    digits = load_digits()

    features = digits.data.astype(np.float32) / 16.0
    labels = digits.target.astype(np.int64)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_test": x_test,
        "y_test": y_test,
    }
