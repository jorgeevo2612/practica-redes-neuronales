import numpy as np
import pandas as pd

from src.data import RAW_FILE, clean_and_encode, load_splits, prepare_dataset


def test_original_dataset_expected_dimensions():
    raw = pd.read_csv(RAW_FILE)
    assert raw.shape == (25976, 25)
    x, y = clean_and_encode(raw)
    assert x.shape == (25893, 27)
    assert y.shape == (25893, 1)
    assert not x.isna().any().any()
    assert sorted(y["Satisfaction"].unique()) == [0, 1]


def test_splits_reproducible_without_overlap():
    prepare_dataset()
    a = load_splits(seed=42)
    b = load_splits(seed=42)
    assert len(a.y_train) + len(a.y_val) + len(a.y_test) == 25893
    assert len(a.x_train[0]) == 27
    assert np.array_equal(a.train_indices, b.train_indices)
    assert np.array_equal(a.val_indices, b.val_indices)
    assert np.array_equal(a.test_indices, b.test_indices)
    assert not set(a.train_indices) & set(a.test_indices)
    assert not set(a.train_indices) & set(a.val_indices)
    assert not set(a.val_indices) & set(a.test_indices)


def test_minmax_is_fitted_only_with_training_data():
    data = load_splits(seed=42)
    assert np.allclose(data.x_train.min(axis=0), 0)
    assert np.allclose(data.x_train.max(axis=0), 1)
    # Evitamos imponer cotas [0,1] en validación/test: pueden contener extremos nuevos.
    assert np.isfinite(data.x_val).all() and np.isfinite(data.x_test).all()
