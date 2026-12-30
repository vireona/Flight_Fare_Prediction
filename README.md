# Flight Fare Prediction
A machine learning project that predicts domestic flight fares and recommends an airline and booking time using historical data.
## Key Features
* Predicts domestic flight fares using historical data.
* Provides separate predictions for Economy and Business class.
* Compares four machine-learning models.
* Recommends an airline and booking time based on predicted fares.
* Uses a Streamlit app for interactive predictions.
## Models
Separate Economy and Business fare models are compared.
* Random Forest: Captures nonlinear patterns and feature interactions using an ensemble of trees.
* HistGradientBoosting: Sequentially improves predictions to model complex fare patterns efficiently.
* Generalized Additive Model (EBM): Models nonlinear feature effects while keeping their contributions interpretable.
## Evaluation
Models are evaluated on unseen flight services using MAE, RMSE, R², and MAPE.
## Limitations
Recommendations are based on historical data, not live fares, and may not reflect holidays, seasonal changes, or special events.
## Tech Stack
* Python
* NumPy
* pandas
* scikit-learn
* Matplotlib
* InterpretML
* Streamlit
## Installation
git clone https://github.com/vireona/Flight_Fare_Prediction.git
cd Flight_Fare_Prediction
pip install -r requirements.txt
streamlit run app.py
## Usage
python train.py  (creates `model_bundle.joblib` and `metrics.json`, prints test metrics)
streamlit run app.py
