import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

df = pd.read_csv("clean_data.csv", index_col="date", parse_dates=True)

print("=== THỐNG KÊ MÔ TẢ ===")
print(df[["sales", "promotion_budget", "num_customers"]].describe())

print("\n=== TƯƠNG QUAN ===")
print("sales vs promotion_budget:", round(df["sales"].corr(df["promotion_budget"]), 3))
print("sales vs num_customers   :", round(df["sales"].corr(df["num_customers"]), 3))

with PdfPages("b2_eda.pdf") as pdf:
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    # 1. Line chart
    axes[0, 0].plot(df.index, df["sales"], marker="o")
    axes[0, 0].set_title("Doanh thu theo thời gian")
    axes[0, 0].set_xlabel("Date")
    axes[0, 0].set_ylabel("Sales")
    axes[0, 0].grid(True)

    # 2. Rolling mean
    axes[0, 1].plot(df.index, df["sales"], label="Original", marker="o")
    axes[0, 1].plot(df.index, df["sales"].rolling(3).mean(), label="MA 3", marker="o")
    axes[0, 1].plot(df.index, df["sales"].rolling(6).mean(), label="MA 6", marker="o")
    axes[0, 1].set_title("Rolling Mean")
    axes[0, 1].set_xlabel("Date")
    axes[0, 1].set_ylabel("Sales")
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # 3. sales vs promotion
    axes[1, 0].scatter(df["promotion_budget"], df["sales"])
    axes[1, 0].set_title("Sales vs Promotion Budget")
    axes[1, 0].set_xlabel("Promotion Budget")
    axes[1, 0].set_ylabel("Sales")
    axes[1, 0].grid(True)

    # 4. sales vs customers
    axes[1, 1].scatter(df["num_customers"], df["sales"])
    axes[1, 1].set_title("Sales vs Number of Customers")
    axes[1, 1].set_xlabel("Number of Customers")
    axes[1, 1].set_ylabel("Sales")
    axes[1, 1].grid(True)

    plt.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

print("\nĐã lưu file: b2_eda.pdf")