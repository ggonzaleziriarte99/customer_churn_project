# Dashboard de Prediccion de Churn de Clientes

Este proyecto construye un dashboard completo de prediccion de churn usando Python, pandas, scikit-learn, Streamlit y Plotly. Simula un escenario SaaS donde analizamos comportamiento de clientes y predecimos riesgo de abandono.

## Que es churn prediction?
La prediccion de churn estima la probabilidad de que un cliente deje un servicio. Ayuda a priorizar acciones de retencion en segmentos de alto riesgo.

## Estructura del proyecto

customer_churn_project/
|-- app.py
|-- requirements.txt
|-- README.md
|-- data/
|   |-- customer_data.csv
|-- src/
|   |-- data/
|   |   |-- data_loader.py
|   |   |-- data_cleaning.py
|   |-- ml/
|   |   |-- train_model.py
|   |   |-- predict.py
|   |-- dashboard/
|   |   |-- dashboard.py
|   |   |-- charts.py
|   |-- utils/
|       |-- metrics.py

## Como ejecutar

1. Instala dependencias:

```
pip install -r requirements.txt
```

2. Ejecuta la app:

```
python -m streamlit run app.py
```

## Que vas a ver

Un dashboard web con:

- Panel de KPIs
- Total de clientes
- Tasa de abandono
- Ingreso mensual promedio
- Clientes de alto riesgo

Graficos interactivos:

- Tasa de abandono por tipo de contrato
- Abandono por tipo de suscripcion
- Importancia de variables
- Cargos mensuales vs abandono
- Llamadas a soporte vs abandono

Un simulador de cliente donde puedes predecir la probabilidad de abandono.

## Por que este proyecto es portfolio-ready

Combina:

- Analisis de datos
- Machine learning
- Metricas de negocio
- Dashboards interactivos

Es el tipo de proyecto que realizan analistas y cientificos de datos en empresas SaaS.
