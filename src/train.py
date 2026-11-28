"""Entrena y evalúa en train/validación. NO utiliza el conjunto final de test."""
import argparse
import json
from pathlib import Path
import re
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from .data import ROOT, load_splits
from .models import build_model

RECORDS = ROOT / "results" / "records"
FIGURES = ROOT / "results" / "figures"
MODELS = ROOT / "results" / "models"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Práctica de Redes Neuronales — entrenamiento")
    p.add_argument("--name", default="baseline", help="Identificador único, ej. adam_lr001")
    p.add_argument("--layers", default="64,32", help="Ej: 64,32 o 128,64,32")
    p.add_argument("--activation", default="relu")
    p.add_argument("--optimizer", choices=["adam", "adamw", "sgd", "momentum", "rmsprop"], default="adam")
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--l2", type=float, default=0.0)
    p.add_argument("--initializer", default="glorot_uniform")
    p.add_argument("--batch-norm", action="store_true")
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-model", action="store_true", help="Guardar pesos/modelo local .keras")
    return p.parse_args()


def save_curves(history, outfile: Path) -> None:
    h = history.history
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for key, ax, title in [
        ("loss", axes[0], "Pérdida"),
        ("binary_accuracy", axes[1], "Accuracy"),
    ]:
        ax.plot(h[key], label="Train")
        ax.plot(h[f"val_{key}"], label="Validación")
        ax.set_title(title)
        ax.set_xlabel("Época")
        ax.legend()
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(outfile, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", args.name):
        raise ValueError("--name debe contener letras, números, '-' o '_' sin espacios")
    if (RECORDS / f"{args.name}.json").exists():
        raise FileExistsError(f"Ya existe el experimento '{args.name}'; usa otro nombre")
    try:
        layers = tuple(int(v.strip()) for v in args.layers.split(","))
    except ValueError as exc:
        raise ValueError("--layers debe ser una lista de enteros, ej. 64,32") from exc
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 0:
        raise ValueError("epochs/batch-size > 0 y patience >= 0")

    tf.keras.utils.set_random_seed(args.seed)
    data = load_splits(seed=args.seed)
    model = build_model(
        input_dim=data.x_train.shape[1], hidden_layers=layers,
        activation=args.activation, optimizer=args.optimizer, learning_rate=args.lr,
        dropout=args.dropout, l2=args.l2, initializer=args.initializer,
        batch_norm=args.batch_norm, weight_decay=args.weight_decay,
    )
    print(f"Particiones: train={len(data.y_train)}, val={len(data.y_val)}, test RESERVADO={len(data.y_test)}")
    print(f"Parámetros del modelo: {model.count_params():,}")
    start = time.perf_counter()
    callbacks = [tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=args.patience, restore_best_weights=True
    )]
    history = model.fit(
        data.x_train, data.y_train, validation_data=(data.x_val, data.y_val),
        epochs=args.epochs, batch_size=args.batch_size, callbacks=callbacks, verbose=2,
    )
    duration = time.perf_counter() - start
    train_eval = model.evaluate(data.x_train, data.y_train, verbose=0, return_dict=True)
    val_eval = model.evaluate(data.x_val, data.y_val, verbose=0, return_dict=True)
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    record = {
        "name": args.name,
        "seed": args.seed,
        "layers": list(layers),
        "activation": args.activation,
        "optimizer": args.optimizer,
        "learning_rate": args.lr,
        "max_epochs": args.epochs,
        "epochs_run": len(history.history["loss"]),
        "best_epoch_val_loss": best_epoch,
        "batch_size": args.batch_size,
        "dropout": args.dropout,
        "l2": args.l2,
        "initializer": args.initializer,
        "batch_norm": args.batch_norm,
        "weight_decay": args.weight_decay,
        "patience": args.patience,
        "parameter_count": model.count_params(),
        "train_accuracy": float(train_eval["binary_accuracy"]),
        "val_accuracy": float(val_eval["binary_accuracy"]),
        "train_loss": float(train_eval["loss"]),
        "val_loss": float(val_eval["loss"]),
        "duration_seconds": round(duration, 2),
        "n_train": len(data.y_train),
        "n_validation": len(data.y_val),
        # NO guardamos métricas de test: se evalúa una sola vez al final.
    }
    RECORDS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    with (RECORDS / f"{args.name}.json").open("w", encoding="utf-8") as fp:
        json.dump(record, fp, indent=2, ensure_ascii=False)
    save_curves(history, FIGURES / f"{args.name}.png")
    if args.save_model:
        MODELS.mkdir(parents=True, exist_ok=True)
        model.save(MODELS / f"{args.name}.keras")
    print(f"Entrenamiento: {record['train_accuracy']:.4f} | Validación: {record['val_accuracy']:.4f}")
    print(f"Resultados: {RECORDS / (args.name + '.json')}")
    print(f"Curvas: {FIGURES / (args.name + '.png')}")
    print("El conjunto de prueba final NO se ha evaluado.")


if __name__ == "__main__":
    main()
