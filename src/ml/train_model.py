from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from src.data.data_cleaning import build_preprocessor, get_feature_names, split_features_target


def train_model(
    df: pd.DataFrame,
    target_col: str = 'churn',
    random_state: int = 42,
) -> tuple:
    """Entrena un RandomForest y devuelve los artefactos del modelo."""
    X, y = split_features_target(df, target_col=target_col)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    preprocessor = build_preprocessor(X_train)
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=random_state,
        class_weight='balanced',
        n_jobs=-1,
    )
    model.fit(X_train_proc, y_train)

    y_pred = model.predict(X_test_proc)
    accuracy = accuracy_score(y_test, y_pred)

    feature_names = get_feature_names(preprocessor)
    importances = model.feature_importances_

    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': importances,
    }).sort_values('importance', ascending=False)

    return model, preprocessor, accuracy, feature_importance
