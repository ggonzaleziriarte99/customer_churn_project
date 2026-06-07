from __future__ import annotations

from typing import Iterable
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


def split_features_target(
    df: pd.DataFrame,
    target_col: str = 'churn',
    drop_cols: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separa features y target, eliminando columnas no usadas."""
    if drop_cols is None:
        drop_cols = ['customer_id']

    df = df.copy()
    df = df.dropna(subset=[target_col])

    X = df.drop(columns=[target_col], errors='ignore')
    if drop_cols:
        X = X.drop(columns=list(drop_cols), errors='ignore')

    y = df[target_col].astype(int)
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Crea un pipeline de preprocesamiento para columnas numericas y categoricas."""
    numeric_cols = X.select_dtypes(include=['number']).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=['number']).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ('imputer', SimpleImputer(strategy='median')),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore')),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_cols),
            ('cat', categorical_transformer, categorical_cols),
        ]
    )

    return preprocessor


def prepare_data(
    df: pd.DataFrame,
    target_col: str = 'churn',
    drop_cols: Iterable[str] | None = None,
) -> tuple:
    """Prepara los datos para ML: codifica categoricas y maneja faltantes."""
    X, y = split_features_target(df, target_col=target_col, drop_cols=drop_cols)
    preprocessor = build_preprocessor(X)
    X_processed = preprocessor.fit_transform(X)
    feature_names = get_feature_names(preprocessor)
    return X_processed, y, preprocessor, feature_names


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Devuelve nombres de features despues del preprocesamiento."""
    try:
        return preprocessor.get_feature_names_out().tolist()
    except Exception:
        return []
