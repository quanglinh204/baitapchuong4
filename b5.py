import pandas as pd
import numpy as np
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ==============================
# BƯỚC 5: ĐÁNH GIÁ MÔ HÌNH
# ==============================

df = pd.read_csv("clean_data.csv", index_col="date", parse_dates=True)

features = [
    "promotion_budget",
    "num_customers",
    "month",
    "quarter",
    "year",
    "lag_1",
    "lag_3",
    "rolling_mean_3"
]

X = df[features]
y = df["sales"]

X_train, X_test = X[:-12], X[-12:]
y_train, y_test = y[:-12], y[-12:]

# Load model
lr = joblib.load("lr_model.pkl")
rf = joblib.load("rf_model.pkl")

# Predict
y_pred_lr = lr.predict(X_test)
y_pred_rf = rf.predict(X_test)

def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    return mae, rmse, mape

mae_lr, rmse_lr, mape_lr = evaluate(y_test, y_pred_lr)
mae_rf, rmse_rf, mape_rf = evaluate(y_test, y_pred_rf)

print("\n=== MODEL COMPARISON ===")

print("\nLinear Regression")
print("MAE :", round(mae_lr, 2))
print("RMSE:", round(rmse_lr, 2))
print("MAPE:", round(mape_lr, 2), "%")

print("\nRandom Forest")
print("MAE :", round(mae_rf, 2))
print("RMSE:", round(rmse_rf, 2))
print("MAPE:", round(mape_rf, 2), "%")

if rmse_rf < rmse_lr:
    best_model = "Random Forest"
else:
    best_model = "Linear Regression"

print("\nBEST MODEL:", best_model)