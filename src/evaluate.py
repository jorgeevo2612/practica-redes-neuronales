"""Evaluación FINAL. Solo ejecutar tras seleccionar el modelo con validación."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, confusion_matrix

from .data import ROOT, load_splits


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluación final con el test reservado")
    p.add_argument("--model", type=Path, required=True, help="Modelo .keras elegido con validación")
    p.add_argument("--seed", type=int, default=42, help="Usar la misma semilla de partición del entrenamiento")
    args = p.parse_args()
    if not args.model.is_file():
        raise FileNotFoundError(args.model)

    data = load_splits(seed=args.seed)
    model = tf.keras.models.load_model(args.model)
    pred_proba = model.predict(data.x_test, verbose=0).reshape(-1)
    y_pred = (pred_proba >= 0.5).astype(int)
    y_true = data.y_test.astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=["No satisfecho", "Satisfecho"],
        output_dict=True, zero_division=0,
    )
    accuracy = accuracy_score(y_true, y_pred)
    output = ROOT / "results" / "final"
    output.mkdir(parents=True, exist_ok=True)
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No satisfecho", "Satisfecho"]).plot(cmap="Blues", values_format="d")
    plt.title("Matriz de confusión — test final")
    plt.tight_layout()
    plt.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close()
    metrics = {"test_accuracy": accuracy, "n_test": len(y_true), "confusion_matrix": cm.tolist(), "classification_report": report}
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"TEST FINAL — Accuracy: {accuracy:.4f}; N={len(y_true)}")
    print("Matriz de confusión: filas reales [0,1], columnas predichas [0,1]")
    print(cm)
    print(f"Guardado en {output}")


if __name__ == "__main__":
    main()
