import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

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
# TRAIN MODEL (dùng Linear Regression)
# ==============================
model = LinearRegression()
model.fit(X[:-12], y[:-12])

# ==============================
# DỰ BÁO TEST (12 tháng gần nhất)
# ==============================
y_test = y[-12:]
y_pred = model.predict(X[-12:])

# ==============================
# VẼ BIỂU ĐỒ Actual vs Predicted
# ==============================
plt.figure(figsize=(10,5))

plt.plot(y_test.index, y_test, marker="o", label="Actual")
plt.plot(y_test.index, y_pred, marker="o", label="Predicted")

plt.title("Actual vs Predicted (12 tháng)")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)

plt.show()