"""Тесты для ML-пайплайна и API.
"""
import pickle

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# Вспомогательные данные и функции


def make_small_df(n=60, seed=42):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "latitude": rng.uniform(51.3, 51.7, n),
        "longitude": rng.uniform(-0.3, 0.1, n),
        "accommodates": rng.integers(1, 8, n),
        "bathrooms": rng.uniform(0.5, 3.0, n),
        "bedrooms": rng.integers(0, 5, n).astype(float),
        "beds": rng.integers(1, 6, n).astype(float),
        "minimum_nights": rng.integers(1, 30, n).astype(float),
        "neighbourhood_cleansed": rng.choice(["A", "B", "C"], n),
        "property_type": rng.choice(["Flat", "House"], n),
        "room_type": rng.choice(["Entire home/apt", "Private room"], n),
        "price": rng.uniform(50, 300, n),
    })


def build_small_pipeline():
    numeric_features = [
        "latitude", "longitude", "accommodates",
        "bathrooms", "bedrooms", "beds", "minimum_nights",
    ]
    categorical_features = [
        "neighbourhood_cleansed", "property_type", "room_type",
    ]
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])
    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(n_estimators=10, random_state=42)),
    ])



# 1. Тест чтения/подготовки данных на небольшом наборе


def test_data_preparation_small():
    df = make_small_df()
    X = df.drop(columns=["price"])
    y = df["price"]

    assert len(df) == 60
    assert "price" in df.columns
    assert X.shape[1] == 10
    assert y.notna().all()
    assert "price" not in X.columns


# 2. Тест преобразований и количества предсказаний Pipeline

def test_pipeline_predictions_count():
    df = make_small_df()
    X = df.drop(columns=["price"])
    y = df["price"]

    pipeline = build_small_pipeline()
    pipeline.fit(X, y)
    preds = pipeline.predict(X)

    assert len(preds) == len(X)
    assert isinstance(preds, np.ndarray)


# 3. Тест сохранения/загрузки Pipeline с совпадением предсказаний

def test_pipeline_save_load(tmp_path):
    df = make_small_df()
    X = df.drop(columns=["price"])
    y = df["price"]

    pipeline = build_small_pipeline()
    pipeline.fit(X, y)
    preds_before = pipeline.predict(X)

    path = tmp_path / "model.pkl"
    with open(path, "wb") as f:
        pickle.dump(pipeline, f)

    with open(path, "rb") as f:
        loaded = pickle.load(f)

    preds_after = loaded.predict(X)
    assert np.array_equal(preds_before, preds_after)

# 4. Тест POST /predict через FastAPI TestClient

class FakeModel:
    def predict(self, X):
        return np.array([123.45] * len(X))


def test_predict_endpoint(monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("api", ROOT / "src" / "api.py")
    api_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api_module)

    monkeypatch.setattr(api_module, "model", FakeModel())

    client = TestClient(api_module.app)
    payload = {
        "latitude": 51.5,
        "longitude": -0.1,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 2.0,
        "neighbourhood_cleansed": "A",
        "property_type": "Flat",
        "room_type": "Entire home/apt",
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_price" in data
    assert isinstance(data["predicted_price"], float)
