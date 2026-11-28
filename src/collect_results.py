"""Consolida los JSON independientes para comparar experimentos."""
import json
from pathlib import Path
import pandas as pd
from .data import ROOT


def main() -> None:
    folder = ROOT / "results" / "records"
    files = sorted(folder.glob("*.json"))
    if not files:
        print("No hay experimentos. Ejecuta primero python -m src.train ...")
        return
    records = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    table = pd.DataFrame(records).sort_values("val_accuracy", ascending=False)
    output = ROOT / "results" / "experiments.csv"
    table.to_csv(output, index=False)
    cols = ["name", "layers", "optimizer", "learning_rate", "dropout", "l2", "train_accuracy", "val_accuracy", "duration_seconds"]
    print(table[cols].to_string(index=False))
    print(f"Guardado: {output}")


if __name__ == "__main__":
    main()
