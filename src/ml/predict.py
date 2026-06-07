from __future__ import annotations

import pandas as pd


def predict_churn(model, preprocessor, input_df: pd.DataFrame) -> tuple:
    """Calcula probabilidad de churn y devuelve predicciones."""
    X_proc = preprocessor.transform(input_df)
    probabilities = model.predict_proba(X_proc)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    return probabilities, predictions
