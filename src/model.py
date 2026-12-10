"""Model definitions: a logistic-regression baseline and a fully connected ANN."""
from __future__ import annotations

import keras
from keras import layers, regularizers
from sklearn.linear_model import LogisticRegression

from . import config


def build_baseline(seed: int = config.SEED) -> LogisticRegression:
    """A linear model: p = sigmoid(w . x + b). If the ANN cannot beat this,
    the extra complexity is not worth it."""
    return LogisticRegression(max_iter=2000, random_state=seed)


def build_ann(
    n_features: int,
    hidden_units: tuple[int, ...] = config.HIDDEN_UNITS,
    dropout_rate: float = config.DROPOUT_RATE,
    l2_strength: float = config.L2_STRENGTH,
    learning_rate: float = config.LEARNING_RATE,
) -> keras.Model:
    """Input -> [Dense(ReLU) -> Dropout] x len(hidden_units) -> Dense(1, sigmoid).

    * Dense(n): every one of the n neurons computes  relu(w . x + b).
    * Dropout: during training randomly silences a fraction of neurons,
      which discourages memorising individual customers (regularisation).
    * L2: adds  l2_strength * sum(w**2)  to the loss, which keeps weights small.
    * Final sigmoid squeezes the output into (0, 1) -> P(churn).
    """
    inputs = keras.Input(shape=(n_features,), name="customer_features")
    x = inputs
    for i, units in enumerate(hidden_units, start=1):
        x = layers.Dense(
            units,
            activation="relu",
            kernel_regularizer=regularizers.l2(l2_strength),
            name=f"hidden_{i}",
        )(x)
        x = layers.Dropout(dropout_rate, name=f"dropout_{i}")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="churn_probability")(x)
    model = keras.Model(inputs, outputs, name="churn_ann")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.AUC(name="auc"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def early_stopping() -> keras.callbacks.EarlyStopping:
    """Stop when validation loss has not improved for `patience` epochs and
    roll back to the best weights seen so far."""
    return keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=config.EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
        verbose=0,
    )
