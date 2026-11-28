"""
LSTM model architecture for streamflow forecasting.

References
----------
Hochreiter, S., Schmidhuber, J. (1997). Long short-term memory. Neural
    Computation 9(8), 1735-1780. doi:10.1162/neco.1997.9.8.1735
Kingma, D.P., Ba, J. (2015). Adam: A method for stochastic optimization.
    ICLR 2015. arXiv:1412.6980
Ben Taieb, S. et al. (2012). Expert Systems with Applications 39(8),
    7067-7083. doi:10.1016/j.eswa.2012.01.039
Lu, L., Shin, Y., Su, Y., Karniadakis, G.E. (2020). Dying ReLU and
    initialization: theory and numerical examples. Communications in
    Computational Physics 28(5), 1671-1706. doi:10.4208/cicp.OA-2020-0165

Author: Luis Camilo López-Rativa
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

logger = logging.getLogger(__name__)


def build_lstm_model(
    window_size: int,
    n_features: int,
    lstm_units: Sequence[int] = (20, 20),
    dropout_rates: Sequence[float] = (0.1, 0.0),
    dense_units: Sequence[int] = (),
    output_activation: str = "relu",
    learning_rate: float = 1e-3,
    loss: str = "mse",
    n_outputs: int = 1,
) -> keras.Model:
    """
    Build and compile a Keras LSTM model.

    Parameters
    ----------
    window_size : int
        Number of past time steps in each input sequence.
    n_features : int
        Number of input features per time step.
    lstm_units : sequence of int
        Number of units per stacked LSTM layer.
    dropout_rates : sequence of float
        Dropout rate applied after each LSTM layer (length must match
        ``lstm_units``).
    dense_units : sequence of int
        Optional additional dense layers between the last LSTM and the
        output layer.
    output_activation : str
        Activation for the final scalar output (``relu`` ensures
        non-negative discharge predictions in scaled space).
    learning_rate : float
        Adam learning rate.
    loss : str
        Loss function name (default MSE). For ``n_outputs`` > 1 the loss is
        the MSE averaged over the H lead times.
    n_outputs : int
        Number of lead times H predicted jointly (Dense(H) output).

    Returns
    -------
    keras.Model
        Compiled Keras model ready to be trained.
    """
    if len(dropout_rates) != len(lstm_units):
        raise ValueError(
            "`dropout_rates` must have the same length as `lstm_units`."
        )

    keras.backend.clear_session()

    inputs = keras.Input(shape=(window_size, n_features))
    x = inputs

    for i, (units, drop) in enumerate(zip(lstm_units, dropout_rates)):
        return_seq = i < len(lstm_units) - 1
        x = layers.LSTM(units, return_sequences=return_seq, name=f"lstm_{i+1}")(x)
        if drop and drop > 0:
            x = layers.Dropout(drop, name=f"dropout_{i+1}")(x)

    for j, du in enumerate(dense_units):
        x = layers.Dense(du, activation="relu", name=f"dense_{j+1}")(x)

    outputs = layers.Dense(int(n_outputs), activation=output_activation,
                           name="output")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="lstm_streamflow")
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(loss=loss, optimizer=optimizer)

    logger.info(
        f"Built LSTM: window={window_size}, features={n_features}, "
        f"units={list(lstm_units)}, dropout={list(dropout_rates)}, "
        f"lr={learning_rate}, loss={loss}, outputs={n_outputs}"
    )
    return model


def save_member_weights(model: keras.Model, path: str | Path) -> str:
    """Save weights in HDF5 (layer-name based; portable across OS)."""
    path = str(path)
    if not path.endswith(".weights.h5"):
        path = path + ".weights.h5"
    model.save_weights(path)
    return path


def load_member_model(weights_path: str | Path, arch: dict) -> keras.Model:
    """
    Rebuild the architecture described by ``arch`` (keyword arguments of
    :func:`build_lstm_model`) and load HDF5 weights.
    """
    model = build_lstm_model(**arch)
    model.load_weights(str(weights_path))
    return model


def get_callbacks(
    patience_early_stop: int = 20,
    patience_lr: int = 4,
    lr_factor: float = 0.7,
    monitor: str = "val_loss",
    checkpoint_path: str | None = None,
) -> list[keras.callbacks.Callback]:
    """
    Build the standard list of Keras callbacks used during training:
    EarlyStopping (with best-weight restoration), ReduceLROnPlateau, and
    optional ModelCheckpoint.
    """
    cbs: list[keras.callbacks.Callback] = [
        keras.callbacks.EarlyStopping(
            monitor=monitor,
            mode="min",
            verbose=1,
            patience=patience_early_stop,
            restore_best_weights=True,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor=monitor,
            factor=lr_factor,
            patience=patience_lr,
            verbose=1,
        ),
    ]
    if checkpoint_path:
        cbs.append(
            keras.callbacks.ModelCheckpoint(
                filepath=checkpoint_path,
                monitor=monitor,
                save_best_only=True,
                save_weights_only=False,
                verbose=0,
            )
        )
    return cbs
