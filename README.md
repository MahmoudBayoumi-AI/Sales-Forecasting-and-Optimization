# Sales Forecasting and Optimization

Predicting retail and e-commerce sales from historical data, with the chosen model served through a Streamlit app and experiments tracked in MLflow.

## What is in the repo

- `Datasets/Uncleaned_Sales_dataset.csv` the raw data
- `Datasets/Cleaned_Data.csv` after cleaning
- `Datasets/Preprocessed_Data.csv` the feature-ready table
- `Codes/Cleaning_EDA_Visualization_Preprocessing_models_code.ipynb` cleaning, EDA, preprocessing and model comparison in one notebook
- `Codes/Visualization/` the charts the notebook exports
- `mlflow_streamlit/app.py` the Streamlit app
- `mlflow_streamlit/catboost_mlflow.py` training and logging the deployed model
- `mlflow_streamlit/catboost_model.cbm` and `mlflow_streamlit/encoders.pkl` the saved model and its fitted encoders
- `requirements.txt`

## Method

The dataset has 8,524 records and 18 features. Cleaning, feature engineering and EDA come first; then five regressors are trained and compared (Linear Regression, Decision Tree, Random Forest, XGBoost, CatBoost), with runs logged to MLflow. The deployed app uses the saved CatBoost model with its fitted encoders.

## Run it

    pip install -r requirements.txt

Train and log a run:

    cd mlflow_streamlit
    python catboost_mlflow.py

View the runs:

    mlflow ui

Serve the app:

    cd mlflow_streamlit
    streamlit run app.py

The notebook runs top to bottom in Jupyter if you want the full analysis.

## Stack

Python, pandas, NumPy, scikit-learn, XGBoost, CatBoost, statsmodels, MLflow, Streamlit, Matplotlib, Seaborn, Plotly
