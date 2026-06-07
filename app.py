import streamlit as st
import pandas as pd

from src.dashboard.dashboard import render_dashboard
from src.data.data_loader import load_customer_data
from src.ml.predict import predict_churn
from src.ml.train_model import train_model


st.set_page_config(
    page_title='Dashboard de Prediccion de Churn',
    layout='wide',
)


@st.cache_data
def get_data():
    return load_customer_data()


@st.cache_resource
def get_model(df: pd.DataFrame):
    return train_model(df)


def safe_mode(series: pd.Series, fallback):
    mode = series.dropna().mode()
    if len(mode) == 0:
        return fallback
    return mode.iloc[0]


def main():
    st.title('Dashboard de Prediccion de Churn de Clientes')
    st.caption('Analiza el comportamiento de clientes y predice riesgo de abandono.')

    df = get_data()
    model, preprocessor, accuracy, feature_importance = get_model(df)

    st.sidebar.subheader('Rendimiento del modelo')
    st.sidebar.metric('Exactitud', f"{accuracy:.1%}")

    render_dashboard(df, feature_importance, model, preprocessor)

    st.subheader('Prediccion interactiva de churn')
    st.write('Ingresa datos del cliente para estimar probabilidad de abandono.')

    subscription_options = sorted(df['subscription_type'].dropna().unique().tolist())
    contract_options = sorted(df['contract_type'].dropna().unique().tolist())

    default_gender = safe_mode(df['gender'], 'Female')
    default_payment = safe_mode(df['payment_method'], 'Credit Card')
    default_tenure = int(df['tenure_months'].median())

    with st.form('prediction_form'):
        age = st.number_input('Edad', min_value=18, max_value=90, value=35, step=1)
        subscription_type = st.selectbox('Tipo de suscripcion', subscription_options)
        contract_type = st.selectbox('Tipo de contrato', contract_options)
        monthly_charges = st.number_input('Cargos mensuales', min_value=10.0, max_value=200.0, value=55.0, step=1.0)
        support_calls = st.number_input('Llamadas a soporte', min_value=0, max_value=20, value=1, step=1)
        submitted = st.form_submit_button('Predecir churn')

    if submitted:
        input_df = pd.DataFrame([
            {
                'age': age,
                'gender': default_gender,
                'tenure_months': default_tenure,
                'subscription_type': subscription_type,
                'monthly_charges': monthly_charges,
                'total_charges': monthly_charges * max(default_tenure, 1),
                'contract_type': contract_type,
                'support_calls': support_calls,
                'payment_method': default_payment,
            }
        ])

        probabilities, predictions = predict_churn(model, preprocessor, input_df)
        prob = float(probabilities[0])
        prediction_label = 'Alto riesgo' if predictions[0] == 1 else 'Bajo riesgo'

        col1, col2 = st.columns(2)
        col1.metric('Probabilidad de abandono', f"{prob:.1%}")
        col2.metric('Prediccion', prediction_label)


if __name__ == '__main__':
    main()
