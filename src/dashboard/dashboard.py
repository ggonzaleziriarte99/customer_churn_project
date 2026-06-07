from __future__ import annotations

import streamlit as st

from src.dashboard.charts import (
    churn_by_subscription,
    churn_rate_by_contract,
    feature_importance_chart,
    monthly_charges_vs_churn,
    support_calls_vs_churn,
)
from src.utils.metrics import calculate_kpis


def render_dashboard(df, feature_importance_df, model, preprocessor):
    st.subheader('KPIs del negocio')

    kpis = calculate_kpis(df, model, preprocessor)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric('Total de clientes', f"{kpis['total_customers']:,}")
    col2.metric('Tasa de abandono', f"{kpis['churn_rate']:.1%}")
    col3.metric('Ingreso mensual promedio', f"${kpis['avg_monthly_revenue']:.2f}")
    col4.metric('Clientes de alto riesgo', f"{kpis['high_risk_customers']:,}")

    st.subheader('Insights de churn')
    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(churn_rate_by_contract(df), use_container_width=True)
    with col_right:
        st.plotly_chart(churn_by_subscription(df), use_container_width=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(monthly_charges_vs_churn(df), use_container_width=True)
    with col_right:
        st.plotly_chart(support_calls_vs_churn(df), use_container_width=True)

    st.subheader('Explicabilidad del modelo')
    st.plotly_chart(feature_importance_chart(feature_importance_df), use_container_width=True)
