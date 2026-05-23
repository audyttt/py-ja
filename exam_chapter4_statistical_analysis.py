import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import font_manager

thai_font = None

for f in font_manager.findSystemFonts():
    if "NotoSansThai" in f or "Thonburi" in f or "Arial Unicode" in f:
        thai_font = f
        break

font_thai = font_manager.FontProperties(fname=thai_font) if thai_font else None

data = {
    "Day": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "TempC": [30, 31, 29, 32, 33, 34, 33, 35, 36, 34],
    "Customers": [45, 50, 44, 55, 60, 62, 58, 65, 70, 64],
    "Sales": [3200, 3500, 3100, 3800, 4200, 4300, 4100, 4600, 5000, 4500],
}

df = pd.DataFrame(data)

print("\n" + "=" * 60)
print("ข้อ 2.1 Frequency Analysis ")
print("=" * 60)

bins = [40, 50, 60, 70, 80]
labels = ["40-49", "50-59", "60-69", "70-79"]

df["ช่วงลูกค้า"] = pd.cut(
    df["Customers"],
    bins=bins,
    labels=labels,
    right=False,
)

frequency = df["ช่วงลูกค้า"].value_counts(sort=False)
relative_frequency = frequency / frequency.sum() * 100

frequency_table = pd.DataFrame({
    "ช่วงลูกค้า": labels,
    "จำนวนครั้ง": frequency.values,
    "ความถี่สัมพัทธ์ (%)": relative_frequency.values,
})

print("\nตารางความถี่ของจำนวนลูกค้า:")
print(
    frequency_table.to_string(
        index=False,
        formatters={"ความถี่สัมพัทธ์ (%)": "{:.2f}".format}
    )
)


print("\n" + "=" * 60)
print("ข้อ 2.2 Distribution Analysis ")
print("=" * 60)

plt.figure(figsize=(8, 5))
plt.hist(df["Sales"], bins=5)
plt.title("ฮิสโตแกรมของยอดขาย", fontproperties=font_thai)
plt.xlabel("ยอดขาย", fontproperties=font_thai)
plt.ylabel("ความถี่", fontproperties=font_thai)
plt.tight_layout()
plt.show()


print("\n" + "=" * 60)
print("ข้อ 2.3 Variation Analysis ")
print("=" * 60)

sales_mean = df["Sales"].mean()
sales_median = df["Sales"].median()
sales_mode = df["Sales"].mode()
sales_variance = df["Sales"].var()
sales_std = df["Sales"].std()

print(f"\n Mean: {sales_mean:.2f}")
print(f"Median: {sales_median:.2f}")

if len(sales_mode) == len(df["Sales"]):
    print("Mode: ไม่มีฐานนิยมที่ชัดเจน")
else:
    print(f"Mode: {sales_mode.iloc[0]:.2f}")

print(f"Variance: {sales_variance:.2f}")
print(f"Standard Deviation: {sales_std:.2f}")


print("\n" + "=" * 60)
print("ข้อ 2.4 Relational Analysis ")
print("=" * 60)

temp_sales_corr = df["TempC"].corr(df["Sales"])
customers_sales_corr = df["Customers"].corr(df["Sales"])

print(f"\nค่าสหสัมพันธ์ระหว่าง TempC กับ Sales: {temp_sales_corr:.2f}")
print(f"ค่าสหสัมพันธ์ระหว่าง Customers กับ Sales: {customers_sales_corr:.2f}")

if abs(temp_sales_corr) > abs(customers_sales_corr):
    print("สรุป: TempC มีความสัมพันธ์กับยอดขายมากกว่า Customers")
elif abs(customers_sales_corr) > abs(temp_sales_corr):
    print("สรุป: Customers มีความสัมพันธ์กับยอดขายมากกว่า TempC")
else:
    print("สรุป: TempC และ Customers มีความสัมพันธ์กับยอดขายเท่ากัน")


print("\n" + "=" * 60)
print("ข้อ 2.5 Trend Analysis ")
print("=" * 60)

a, b = np.polyfit(df["Day"], df["Sales"], 1)
trend_sales = a * df["Day"] + b

print(f"\nสมการแนวโน้ม: Sales = {a:.2f} * Day + {b:.2f}")

plt.figure(figsize=(8, 5))
plt.plot(df["Day"], df["Sales"], marker="o", label="ยอดขายจริง")
plt.plot(df["Day"], trend_sales, linestyle="--", label="เส้นแนวโน้ม")
plt.title("ยอดขายตามวันพร้อมเส้นแนวโน้ม", fontproperties=font_thai)
plt.xlabel("วัน", fontproperties=font_thai)
plt.ylabel("ยอดขาย", fontproperties=font_thai)
plt.legend(prop=font_thai)
plt.tight_layout()
plt.show()

