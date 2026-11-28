"""Arquitecturas parametrizables para realizar comparaciones controladas."""
from typing import Sequence
import tensorflow as tf
from tensorflow import keras


def make_optimizer(name: str, lr: float, weight_decay: float = 0.0):
    name = name.lower()
    choices = {
        "adam": lambda: keras.optimizers.Adam(learning_rate=lr),
        "adamw": lambda: keras.optimizers.AdamW(learning_rate=lr, weight_decay=weight_decay),
        "sgd": lambda: keras.optimizers.SGD(learning_rate=lr),
        "momentum": lambda: keras.optimizers.SGD(learning_rate=lr, momentum=0.9),
        "rmsprop": lambda: keras.optimizers.RMSprop(learning_rate=lr),
    }
    if name not in choices:
        raise ValueError(f"Optimizador inválido: {name}. Opciones: {list(choices)}")
    return choices[name]()


def build_model(
    input_dim: int = 27,
    hidden_layers: Sequence[int] = (64, 32),
    activation: str = "relu",
    optimizer: str = "adam",
    learning_rate: float = 1e-3,
    dropout: float = 0.0,
    l2: float = 0.0,
    initializer: str = "glorot_uniform",
    batch_norm: bool = False,
    weight_decay: float = 0.0,
) -> keras.Model:
    if not hidden_layers or any(n <= 0 for n in hidden_layers):
        raise ValueError("La arquitectura debe tener al menos una capa oculta positiva")
    if not 0 <= dropout < 1:
        raise ValueError("Dropout debe estar entre 0 y 1 (exclusivo)")
    if l2 < 0 or learning_rate <= 0 or weight_decay < 0:
        raise ValueError("L2/weight_decay deben ser >= 0 y learning_rate > 0")

    model = keras.Sequential(name="airline_satisfaction")
    model.add(keras.Input(shape=(input_dim,)))
    for units in hidden_layers:
        regularizer = keras.regularizers.L2(l2) if l2 > 0 else None
        model.add(keras.layers.Dense(
            units,
            activation=None if batch_norm else activation,
            kernel_initializer=initializer,
            kernel_regularizer=regularizer,
            use_bias=not batch_norm,
        ))
        if batch_norm:
            model.add(keras.layers.BatchNormalization())
            model.add(keras.layers.Activation(activation))
        if dropout > 0:
            model.add(keras.layers.Dropout(dropout))
    model.add(keras.layers.Dense(1, activation="sigmoid"))
    model.compile(
        optimizer=make_optimizer(optimizer, learning_rate, weight_decay),
        loss="binary_crossentropy",
        metrics=[keras.metrics.BinaryAccuracy(name="binary_accuracy")],
    )
    return model
