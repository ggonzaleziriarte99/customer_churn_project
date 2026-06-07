from __future__ import annotations

import pandas as pd


def calculate_kpis(df: pd.DataFrame, model, preprocessor, risk_threshold: float = 0.6) -> dict:
    """Calcula KPIs para el dashboard."""
    total_customers = len(df)
    churn_rate = df['churn'].mean()
    avg_monthly_revenue = df['monthly_charges'].mean()

    features = df.drop(columns=['churn', 'customer_id'], errors='ignore')
    X_proc = preprocessor.transform(features)
    probabilities = model.predict_proba(X_proc)[:, 1]
    high_risk_customers = int((probabilities >= risk_threshold).sum())

    return {
        'total_customers': total_customers,
        'churn_rate': churn_rate,
        'avg_monthly_revenue': avg_monthly_revenue,
        'high_risk_customers': high_risk_customers,
    }
