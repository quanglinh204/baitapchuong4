import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

# ==============================
# BƯỚC 3: VISUALIZATION
# ==============================

# Load data
df = pd.read_csv("clean_data.csv", index_col="date", parse_dates=True)

# ==============================
# XUẤT PDF
# ==============================
with PdfPages("b3_visualization.pdf") as pdf:

    # Tạo layout 2x2 (3 biểu đồ)
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    # ----- 1. LINE PLOT (time series) -----
    axes[0, 0].plot(df.index, df["sales"], marker="o")
    axes[0, 0].set_title("Doanh thu theo thời gian")
    axes[0, 0].set_xlabel("Date")
    axes[0, 0].set_ylabel("Sales")
    axes[0, 0].grid(True)

    # ----- 2. BAR CHART THEO THÁNG -----
    df.groupby("month")["sales"].mean().plot(kind="bar", ax=axes[0, 1])
    axes[0, 1].set_title("Doanh thu trung bình theo tháng")
    axes[0, 1].set_xlabel("Month")
    axes[0, 1].set_ylabel("Average Sales")
    axes[0, 1].grid(axis="y")

    # ----- 3. SCATTER (promotion vs sales) -----
    axes[1, 0].scatter(df["promotion_budget"], df["sales"])
    axes[1, 0].set_title("Sales vs Promotion Budget")
    axes[1, 0].set_xlabel("Promotion Budget")
    axes[1, 0].set_ylabel("Sales")
    axes[1, 0].grid(True)

    # Xóa ô trống (góc dưới phải)
    axes[1, 1].axis("off")

    plt.tight_layout()
    pdf.savefig(fig)
    plt.close(fig)

print("Đã lưu file: b3_visualization.pdf")