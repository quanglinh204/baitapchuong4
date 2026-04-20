import pandas as pd

# ==============================
# BƯỚC 1: DATA PREPARATION
# ==============================

# Load dữ liệu
df = pd.read_csv("dataset.csv")

print("=== DATA HEAD ===")
print(df.head())

# Convert date -> datetime
df["date"] = pd.to_datetime(df["date"])

# Set index theo thời gian
df = df.set_index("date").sort_index()

# Kiểm tra duplicate
print("\n=== DUPLICATE COUNT ===")
print(df.duplicated().sum())

# Xóa duplicate
df = df.drop_duplicates()

# Kiểm tra missing trước
print("\n=== MISSING BEFORE ===")
print(df.isnull().sum())

# Resample về monthly
df = df.resample("ME").mean()

# Fill missing
df = df.ffill()

# Kiểm tra missing sau
print("\n=== MISSING AFTER ===")
print(df.isnull().sum())

# Feature engineering
df["month"] = df.index.month
df["quarter"] = df.index.quarter
df["year"] = df.index.year
df["lag_1"] = df["sales"].shift(1)
df["lag_3"] = df["sales"].shift(3)
df["rolling_mean_3"] = df["sales"].rolling(3).mean()

# Xóa NA do lag tạo ra
df = df.dropna()

# Lưu file sạch
df.to_csv("clean_data.csv")

print("\n=== CLEAN DATA HEAD ===")
print(df.head())

print("\nĐã lưu file: clean_data.csv")