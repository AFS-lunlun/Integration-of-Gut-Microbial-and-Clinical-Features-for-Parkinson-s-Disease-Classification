"""Feed-forward DNN matching the manuscript 15-feature architecture."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _require_tf():
    try:
        import tensorflow as tf
        from tensorflow import keras
        from tensorflow.keras import layers, regularizers
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "TensorFlow/Keras is required for DNN training. "
            "Install with: pip install tensorflow"
        ) from exc
    return tf, keras, layers, regularizers


def build_dnn_15(
    n_features: int = 15,
    hidden_units: list[int] | None = None,
    l2: float = 0.001,
    learning_rate: float = 0.01,
    seed: int = 0,
):
    """Build the 15-feature DNN: 50-tanh → 50-tanh → 1-sigmoid with L2."""
    tf, keras, layers, regularizers = _require_tf()
    hidden_units = hidden_units or [50, 50]

    tf.keras.utils.set_random_seed(seed)
    reg = regularizers.l2(l2)
    model = keras.Sequential(name="dnn_15feature")
    model.add(keras.Input(shape=(n_features,)))
    for i, units in enumerate(hidden_units):
        model.add(
            layers.Dense(
                units,
                activation="tanh",
                kernel_initializer="glorot_uniform",
                kernel_regularizer=reg,
                name=f"hidden_{i + 1}",
            )
        )
    model.add(
        layers.Dense(
            1,
            activation="sigmoid",
            kernel_initializer="glorot_uniform",
            kernel_regularizer=reg,
            name="output",
        )
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auroc")],
    )
    return model


def train_dnn(
    model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 1000,
    batch_size: int = 1024,
    verbose: int = 0,
):
    """Fit a compiled Keras model."""
    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        shuffle=True,
        verbose=verbose,
    )
    return history


def predict_proba(model, X: np.ndarray) -> np.ndarray:
    scores = model.predict(X, verbose=0)
    return np.asarray(scores).reshape(-1)


def save_model(model, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    return path


def load_model(path: Path | str):
    _, keras, _, _ = _require_tf()
    return keras.models.load_model(path)


def dump_training_meta(
    path: Path | str,
    *,
    feature_columns: list[str],
    train_means: np.ndarray,
    config: dict[str, Any],
    metrics: dict[str, Any],
) -> None:
    import json

    path = Path(path)
    payload = {
        "feature_columns": feature_columns,
        "train_means": [float(x) for x in train_means],
        "config": config,
        "metrics": metrics,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
