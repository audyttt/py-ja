import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

raw_data = [
    {"order_id": 1, "date": "2025-01-01", "customer_type": "Walk-in", "amount": 120, "qty": 2},
    {"order_id": 2, "date": "2025-01-01", "customer_type": "Delivery", "amount": 350, "qty": 5},
    {"order_id": 3, "date": "2025-01-02", "customer_type": "Walk-in", "amount": None, "qty": 1},
    {"order_id": 4, "date": "2025-01-02", "customer_type": "Take-away", "amount": 200, "qty": 2},
    {"order_id": 4, "date": "2025-01-02", "customer_type": "Take-away", "amount": 200, "qty": 2},
    {"order_id": 5, "date": "2025-01-03", "customer_type": "Delivery", "amount": 9999, "qty": 1},
]

test_size = 0.3
random_state = 42

df = pd.DataFrame(raw_data)

print("=" * 60)
print("ข้อ 1.1 Data Import and Data Exploration")
print("=" * 60)

print("\nข้อมูล 5 แถวแรก:")
print(df.head())

print("\nจำนวนแถวและคอลัมน์:")
print(df.shape)

print("\nค่าสถิติพื้นฐาน:")
print(df.describe())

print("\nตรวจสอบจำนวนค่าที่หายไปของแต่ละคอลัมน์ด้วย:")
print(df.isnull().sum())

print("\nจำนวน Duplicate:")
print(df.duplicated().sum())


print("\n" + "=" * 60)
print("ข้อ 1.2  Data Cleaning ")
print("=" * 60)

print("\nจำนวนแถวก่อนทำความสะอาดข้อมูล:")
print(len(df))

df = df.drop_duplicates()

print("\nจำนวนแถวหลังลบข้อมูลซ้ำ:")
print(len(df))

amount_median = df["amount"].median()
df["amount"] = df["amount"].fillna(amount_median)

print("\nค่า amount ที่เป็นค่าว่างด้วยค่ามัธยฐานของคอลัมน์amount :")
print(amount_median)

print("\nจำนวน Missing Values หลังเติมค่า:")
print(df.isnull().sum())

q1 = df["amount"].quantile(0.25)
q3 = df["amount"].quantile(0.75)
iqr = q3 - q1
lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

print("\nค่าที่ใช้ตรวจจับ Outlier ด้วยวิธี IQR:")
print(f"Q1 = {q1:.2f}")
print(f"Q3 = {q3:.2f}")
print(f"IQR = {iqr:.2f}")
print(f"Lower Bound = {lower_bound:.2f}")
print(f"Upper Bound = {upper_bound:.2f}")

outliers = df[(df["amount"] < lower_bound) | (df["amount"] > upper_bound)]

print("\nรายการข้อมูลที่เป็น Outlier:")
print(outliers)

df = df[(df["amount"] >= lower_bound) & (df["amount"] <= upper_bound)]

print("\nจำนวนแถวหลังลบ Outlier:")
print(len(df))

print("\nตรวจสอบ Missing Values หลังทำความสะอาด:")
print(df.isnull().sum())

print("\nตรวจสอบ Duplicate Rows หลังทำความสะอาด:")
print(df.duplicated().sum())


print("\n" + "=" * 60)
print("ข้อ 1.3  Data Transformation")
print("=" * 60)

df["date"] = pd.to_datetime(df["date"])

print("\nข้อมูลหลังแปลง date:")
print(df)

df["day_no"] = (df["date"] - df["date"].min()).dt.days + 1

print("\nข้อมูลหลังสร้างคอลัมน์ day_no:")
print(df)

df_encoded = pd.get_dummies(df, columns=["customer_type"], dtype=int)

print("\nข้อมูลหลังทำ One-Hot Encoding:")
print(df_encoded)

y = df_encoded["qty"]
X = df_encoded.drop(columns=["order_id", "date", "qty"])

print("\nรายชื่อคอลัมน์ของ X:")
print(X.columns.tolist())

print("\nค่า y:")
print(y)

scaler = StandardScaler()
X[["amount", "day_no"]] = scaler.fit_transform(X[["amount", "day_no"]])

print("\nข้อมูล X หลังทำ Standardization เฉพาะ amount และ day_no:")
print(X)


print("\n" + "=" * 60)
print("ข้อ 1.4 Data Splitting")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=test_size,
    random_state=random_state,
)

print("\nขนาดของ X_train:")
print(X_train.shape)

print("\nขนาดของ X_test:")
print(X_test.shape)

print("\nขนาดของ y_train:")
print(y_train.shape)

print("\nขนาดของ y_test:")
print(y_test.shape)


print("\n" + "=" * 60) 
print("ข้อ 1.5 การสรุปผล")
print("=" * 60)

print("1. ก่อนทำความสะอาดข้อมูล พบปัญหา Missing Values, Duplicate Rows และ Outlier")
print("2. จัดการ Missing Values ของ amount โดยเติมค่าด้วยค่ามัธยฐาน")
print("3. ตรวจจับ Outlier ของ amount ด้วยวิธี IQR")
print("4. ต้องแปลงข้อมูลข้อความเป็นตัวเลข เพราะโมเดลส่วนใหญ่ไม่สามารถประมวลผลข้อความโดยตรงได้")