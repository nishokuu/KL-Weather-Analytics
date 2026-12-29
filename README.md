# KL Weather Analytics Dashboard

## Files
Keep these files in the same folder:
- app.py
- kl_weather_clean.csv
- final_prediction_results.csv
- experiment_comparison.csv
- rainfall_forecast.csv
- final_rainfall_model.pkl
- requirements.txt

## Run locally
1. Install Python 3.10 or 3.11 (recommended for compatibility with the saved model).
2. Open a terminal in this folder.
3. Create and activate a virtual environment (optional but recommended).
4. Install dependencies:
   `pip install -r requirements.txt`
5. Start the dashboard:
   `streamlit run app.py`

## Dashboard pages
- Overview: historical weather trends with a year filter.
- Prediction: held-out test metrics, confusion matrix, experiment comparison, and a historical-row prediction demo using the saved pipeline.
- Projection: six-month rainfall forecast with baseline, wetter (+20%) and drier (-20%) scenarios.

## Notes
- The model file was saved with scikit-learn 1.6.1, so the requirements pin that version.
- The prediction results CSV contains class labels only; ROC-AUC is therefore not calculated in the dashboard.
- The dashboard displays the provided results and does not retrain the model.
- Verify all model results and project claims with the group before submission.
