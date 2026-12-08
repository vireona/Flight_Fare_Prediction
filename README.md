# Flight Fare Advisor

1. Put `flight_dataset.csv` in this folder.
2. `pip install -r requirements.txt`
3. `python train.py`  (creates `model_bundle.joblib` and `metrics.json`, prints test metrics)
4. `streamlit run app.py`

`flight_utils.py` holds the duration / arrival-time lookup shared by training and the app.
