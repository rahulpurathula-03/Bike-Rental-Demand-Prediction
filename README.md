\# 🚲 Bike Rental Demand Prediction



\## Project Overview

This project predicts hourly bike rental demand using Machine Learning. It analyzes historical bike-sharing data and estimates the number of bikes likely to be rented based on time, weather, temperature, humidity, and other factors.



The project includes a machine learning pipeline and an interactive Streamlit dashboard.



\## Objectives

\- Analyze hourly bike rental patterns.

\- Identify factors affecting rental demand.

\- Build and compare multiple regression models.

\- Predict hourly bike rental demand.

\- Display predictions and analytics through a Streamlit dashboard.



\## Dataset

\- \*\*Records:\*\* 17,379 hourly observations

\- \*\*Original features:\*\* 17

\- \*\*Target variable:\*\* `cnt` (total bike rentals)



\## Technologies Used

\- Python

\- Pandas and NumPy

\- Matplotlib / Plotly

\- Scikit-learn

\- XGBoost

\- CatBoost

\- Streamlit

\- Joblib



\## Machine Learning Models

1\. Decision Tree Regression

2\. Random Forest Regression

3\. Gradient Boosting Regression

4\. XGBoost Regression

5\. CatBoost Regression



\## Model Evaluation



XGBoost achieved the following results:



| Metric | Result |

|---|---:|

| Test R² | 0.9110 |

| MAE | 42.59 |

| RMSE | 65.78 |

| 5-fold CV R² | 0.7842 |



CatBoost achieved a slightly higher test R² of 0.9160, but XGBoost was selected based on its stronger average chronological cross-validation performance.



\## Streamlit Dashboard

The interactive dashboard provides:

\- Hourly bike demand predictions.

\- 24-hour demand forecasts.

\- Peak demand hour identification.

\- Demand analytics and visualizations.

\- Model performance information.



\## Project Structure

```text

Bike-Rental-Demand-Prediction/

│

├── app.py

├── bike\_demand\_xgb\_model.pkl

├── bike\_demand\_xgb\_feature\_columns.pkl

├── requirements.txt

└── README.md

```



\## Run Locally



Install the required libraries:



```bash

pip install -r requirements.txt

```



Run the Streamlit application:



```bash

streamlit run app.py

```

## 🚀 Live Demo

Try the deployed Bike Rental Demand Prediction application:

🔗 **[Open Live Dashboard](https://bike-rental-demand-prediction-cqrtangmkqsa8zqutxkwdu.streamlit.app/)**

Explore hourly bike rental predictions, 24-hour demand forecasts, interactive analytics, and model performance.

## 📸 Dashboard Preview

The application provides an interactive dashboard for predicting and analyzing bike rental demand.
### Forecast Overview
![Forecast Overview](https://github.com/rahulpurathula-03/Bike-Rental-Demand-Prediction/commit/e154ea487728473b8da0f9a43d70fe671e30dcde)

### Demand Analytics
![Demand Analytics](https://github.com/rahulpurathula-03/Bike-Rental-Demand-Prediction/blob/main/Screenshot%202026-12-24%20175639.png)

### Model Information
![Model Information](https://github.com/rahulpurathula-03/Bike-Rental-Demand-Prediction/commit/e154ea487728473b8da0f9a43d70fe671e30dcde#diff-66d28af7d66b856757d52b599652eb47f14b98351e125c899bdfed9535e4f90e)


\## Future Improvements

\- Integrate real-time weather information.

\- Explore station-level demand prediction.

\- Experiment with advanced time-series forecasting methods.

\- Improve prediction performance using additional data.



\## Author

Machine Learning Project – Bike Rental Demand Prediction

