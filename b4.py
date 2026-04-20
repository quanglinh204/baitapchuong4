import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ==============================
# LOAD DATA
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

# ==============================
# TRAIN / TEST
# ==============================
X_train, X_test = X[:-12], X[-12:]
y_train, y_test = y[:-12], y[-12:]

# ==============================
# MODEL 1: LINEAR REGRESSION
# ==============================
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

# ==============================
# MODEL 2: RANDOM FOREST
# ==============================
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

# ==============================
# TÍNH MAE, RMSE
# ==============================
mae_lr = mean_absolute_error(y_test, y_pred_lr)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))

mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))

# ==============================
# IN KẾT QUẢ
# ==============================
print("\n=== KẾT QUẢ ĐÁNH GIÁ ===")

print("\nLinear Regression:")
print("MAE :", round(mae_lr, 2))
print("RMSE:", round(rmse_lr, 2))

print("\nRandom Forest:")
print("MAE :", round(mae_rf, 2))
print("RMSE:", round(rmse_rf, 2))