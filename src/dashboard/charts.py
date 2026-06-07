from __future__ import annotations

import pandas as pd
import plotly.express as px


def churn_rate_by_contract(df: pd.DataFrame):
    data = df.groupby('contract_type', dropna=False)['churn'].mean().reset_index()
    data['contract_type'] = data['contract_type'].fillna('Desconocido')
    fig = px.bar(
        data,
        x='contract_type',
        y='churn',
        title='Tasa de abandono por tipo de contrato',
        labels={'churn': 'Tasa de abandono', 'contract_type': 'Tipo de contrato'},
    )
    fig.update_yaxes(tickformat='.0%')
    return fig


def churn_by_subscription(df: pd.DataFrame):
    data = df.groupby('subscription_type', dropna=False)['churn'].mean().reset_index()
    data['subscription_type'] = data['subscription_type'].fillna('Desconocido')
    fig = px.bar(
        data,
        x='subscription_type',
        y='churn',
        title='Abandono por tipo de suscripcion',
        labels={'churn': 'Tasa de abandono', 'subscription_type': 'Tipo de suscripcion'},
    )
    fig.update_yaxes(tickformat='.0%')
    return fig


def feature_importance_chart(feature_importance_df: pd.DataFrame, top_n: int = 15):
    data = feature_importance_df.head(top_n).copy()
    fig = px.bar(
        data,
        x='importance',
        y='feature',
        orientation='h',
        title='Importancia de variables (Top)',
        labels={'importance': 'Importancia', 'feature': 'Variable'},
    )
    fig.update_layout(yaxis={'categoryorder': 'total ascending'})
    return fig


def monthly_charges_vs_churn(df: pd.DataFrame):
    data = df.copy()
    data['churn_label'] = data['churn'].map({0: 'Activo', 1: 'Abandono'})
    fig = px.box(
        data,
        x='churn_label',
        y='monthly_charges',
        title='Cargos mensuales vs abandono',
        labels={'monthly_charges': 'Cargos mensuales', 'churn_label': 'Estado del cliente'},
    )
    return fig


def support_calls_vs_churn(df: pd.DataFrame):
    data = df.copy()
    data['churn_label'] = data['churn'].map({0: 'Activo', 1: 'Abandono'})
    fig = px.box(
        data,
        x='churn_label',
        y='support_calls',
        title='Llamadas a soporte vs abandono',
        labels={'support_calls': 'Llamadas a soporte', 'churn_label': 'Estado del cliente'},
    )
    return fig
