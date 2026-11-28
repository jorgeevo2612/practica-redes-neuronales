"""Genera los CSV limpios que comparten todos los experimentos."""
import pandas as pd
from .data import RAW_FILE, prepare_dataset


def main() -> None:
    raw_n = len(pd.read_csv(RAW_FILE))
    x_path, y_path = prepare_dataset()
    x = pd.read_csv(x_path)
    y = pd.read_csv(y_path)
    print(f"Originales: {raw_n} | Preparados: {len(x)} | Atributos: {x.shape[1]}")
    print(f"Clases: {y['Satisfaction'].value_counts().sort_index().to_dict()}")
    print("IMPORTANTE: los CSV están codificados pero no normalizados.")
    print("El escalado se ajusta después, exclusivamente con train.")
    print(f"Guardados: {x_path} y {y_path}")


if __name__ == "__main__":
    main()
