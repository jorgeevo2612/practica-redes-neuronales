"""Preprocesamiento y particiones reproducibles para Airline Satisfaction.

La limpieza replica las operaciones del notebook facilitado en clase, salvo la
normalización: se hace DESPUÉS del split y se ajusta solo con train para evitar
fuga de información.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "SatisfactionRawDataset.csv"
ATTRIBUTES_FILE = ROOT / "data" / "processed" / "SatisfactionPreparedCleanAttributes.csv"
LABELS_FILE = ROOT / "data" / "processed" / "SatisfactionBinaryEncodedClasses.csv"

CATEGORICAL_COLUMNS = ["Gender", "Customer Type", "Type of Travel", "Class"]
LOWERCASE_COLUMNS = CATEGORICAL_COLUMNS + ["satisfaction"]
LABEL_MAP = {"satisfied": 1, "neutral or dissatisfied": 0}


@dataclass(frozen=True)
class DataSplits:
    x_train: np.ndarray
    x_val: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    scaler: MinMaxScaler
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray


def clean_and_encode(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Devuelve X codificada (SIN escalar) e y binaria alineadas.

    Conservamos las reglas de clip aplicadas por el código del profesor:
    distancia<=3700 y retrasos<=30. En el texto del notebook se menciona
    180 minutos para el retraso: discrepancia a justificar en la memoria.
    """
    required = set(CATEGORICAL_COLUMNS + ["satisfaction", "Arrival Delay in Minutes"])
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Faltan columnas del dataset: {sorted(missing)}")

    data = df.dropna().copy()
    data = data.drop(columns=["Unnamed: 0", "id"], errors="ignore")
    data["Arrival Delay in Minutes"] = data["Arrival Delay in Minutes"].astype("int64")
    for col in LOWERCASE_COLUMNS:
        data[col] = data[col].astype(str).str.strip().str.lower()

    data["Flight Distance"] = data["Flight Distance"].clip(upper=3700)
    data["Departure Delay in Minutes"] = data["Departure Delay in Minutes"].clip(upper=30)
    data["Arrival Delay in Minutes"] = data["Arrival Delay in Minutes"].clip(upper=30)

    data["satisfaction"] = data["satisfaction"].map(LABEL_MAP)
    if data["satisfaction"].isna().any():
        raise ValueError("La variable satisfaction incluye valores desconocidos")
    data["satisfaction"] = data["satisfaction"].astype("int64")

    data = pd.get_dummies(data, columns=CATEGORICAL_COLUMNS, drop_first=False, dtype=int)
    x = data.drop(columns=["satisfaction"]).reset_index(drop=True)
    y = data[["satisfaction"]].rename(columns={"satisfaction": "Satisfaction"}).reset_index(drop=True)
    if not all(pd.api.types.is_numeric_dtype(x[c]) for c in x.columns):
        raise ValueError("Quedan columnas de entrada no numéricas")
    if x.shape[1] != 27:
        raise ValueError(f"Se esperaban 27 atributos, obtenidos {x.shape[1]}")
    return x, y


def prepare_dataset(raw_path: Path = RAW_FILE) -> tuple[Path, Path]:
    """Genera los CSV de atributos y etiquetas sin aplicar todavía escalado.

    El orden es determinista: se evita shuffle antes de escribir para mantener
    X/y alineadas. Las particiones se barajan con una semilla fija después.
    """
    if not raw_path.exists():
        raise FileNotFoundError(f"No existe el CSV original: {raw_path}")
    raw = pd.read_csv(raw_path)
    x, y = clean_and_encode(raw)
    ATTRIBUTES_FILE.parent.mkdir(parents=True, exist_ok=True)
    x.to_csv(ATTRIBUTES_FILE, index=False)
    y.to_csv(LABELS_FILE, index=False)
    return ATTRIBUTES_FILE, LABELS_FILE


def load_splits(seed: int = 42, ensure_prepared: bool = True) -> DataSplits:
    """Partición estratificada 80/10/10 y MinMaxScaler ajustado solo con train."""
    if ensure_prepared and (not ATTRIBUTES_FILE.exists() or not LABELS_FILE.exists()):
        prepare_dataset()
    if not ATTRIBUTES_FILE.exists() or not LABELS_FILE.exists():
        raise FileNotFoundError("Ejecuta antes: python -m src.prepare_data")

    x_df = pd.read_csv(ATTRIBUTES_FILE)
    y_df = pd.read_csv(LABELS_FILE)
    if len(x_df) != len(y_df):
        raise ValueError("Los CSV de atributos y etiquetas no tienen las mismas filas")
    y = y_df["Satisfaction"].to_numpy(dtype=np.float32)
    indices = np.arange(len(y))

    # Primero 10% test; del 90% restante extraemos 1/9 para validación.
    train_val_idx, test_idx = train_test_split(
        indices, test_size=0.10, random_state=seed, stratify=y
    )
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=1 / 9, random_state=seed, stratify=y[train_val_idx]
    )
    scaler = MinMaxScaler(feature_range=(0, 1))
    x = x_df.to_numpy(dtype=np.float32)
    x_train = scaler.fit_transform(x[train_idx]).astype(np.float32)
    x_val = scaler.transform(x[val_idx]).astype(np.float32)
    x_test = scaler.transform(x[test_idx]).astype(np.float32)

    return DataSplits(
        x_train=x_train, x_val=x_val, x_test=x_test,
        y_train=y[train_idx], y_val=y[val_idx], y_test=y[test_idx],
        feature_names=x_df.columns.to_list(), scaler=scaler,
        train_indices=train_idx, val_indices=val_idx, test_indices=test_idx,
    )
