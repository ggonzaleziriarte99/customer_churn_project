from pathlib import Path
import pandas as pd


def load_customer_data(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Carga el dataset de churn y devuelve un DataFrame de pandas."""
    if csv_path is None:
        project_root = Path(__file__).resolve().parents[2]
        csv_path = project_root / 'data' / 'customer_data.csv'

    return pd.read_csv(csv_path)
