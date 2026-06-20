import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# PHẦN 1 — KẾT NỐI VÀ LẤY DỮ LIỆU
# Đọc thẳng từ PostgreSQL thay vì CSV để đảm bảo data mới nhất
# ============================================================
engine = create_engine('postgresql://postgres:123@localhost:5000/cinema_bi')

query = """
    SELECT 
        f.gia_ve,
        f.tong_tien,
        f.so_luong,
        f.loai_ghe,
        f.kenh_ban,
        s.khung_gio,
        s.id_phim,
        r.loai_phong,
        r.suc_chua,
        d.thang,
        d.thu,
        d.la_cuoi_tuan,
        d.la_le_tet,
        m.the_loai,
        m.diem_tmdb,
        m.thoi_luong
    FROM fact_ticket_sales f
    JOIN dim_showtime s ON f.id_suat = s.id_suat
    JOIN dim_room r ON f.id_phong = r.id_phong
    JOIN dim_date d ON f.id_ngay = d.id_ngay
    JOIN dim_movie m ON s.id_phim = m.id_phim
"""

print("Đang tải dữ liệu từ PostgreSQL...")
df = pd.read_sql(query, engine)
print(f"Tổng số dòng: {len(df):,}")

# ============================================================
# PHẦN 2 — FEATURE ENGINEERING
# Biến đổi các cột categorical thành số để model có thể học
# Label Encoding: mỗi category → một số nguyên
# Ví dụ: Action=0, Comedy=1, Drama=2, Horror=3...
# ============================================================
print("\nĐang xử lý features...")

le = LabelEncoder()
categorical_cols = ['loai_ghe', 'kenh_ban', 'khung_gio', 'loai_phong', 'the_loai']

for col in categorical_cols:
    df[col + '_encoded'] = le.fit_transform(df[col])

# Chuyển boolean sang int (True=1, False=0)
df['la_cuoi_tuan'] = df['la_cuoi_tuan'].astype(int)
df['la_le_tet']    = df['la_le_tet'].astype(int)

# ============================================================
# PHẦN 3 — CHỌN FEATURES VÀ TARGET
# Features (X): các yếu tố đầu vào ảnh hưởng đến doanh thu
# Target (y): tong_tien — giá trị cần dự đoán
# ============================================================
feature_cols = [
    # 'so_luong',        # XÓA DÒNG NÀY
    'loai_ghe_encoded',
    'kenh_ban_encoded',
    'khung_gio_encoded',
    'loai_phong_encoded',
    'suc_chua',
    'the_loai_encoded',
    'diem_tmdb',
    'thoi_luong',
    'thang',
    'thu',
    'la_cuoi_tuan',
    'la_le_tet',
]

X = df[feature_cols]
y = df['gia_ve']

# ============================================================
# PHẦN 4 — CHIA DỮ LIỆU TRAIN/TEST
# 80% để train model, 20% để test độ chính xác
# random_state=42: đảm bảo kết quả chia giống nhau mỗi lần chạy
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train: {len(X_train):,} dòng | Test: {len(X_test):,} dòng")

# ============================================================
# PHẦN 5 — TRAIN MODEL XGBOOST
# XGBoost là thuật toán Gradient Boosting — xây nhiều cây
# quyết định nhỏ liên tiếp, mỗi cây sửa lỗi của cây trước
# n_estimators: số cây (100 cây)
# max_depth: độ sâu tối đa mỗi cây (6 tầng)
# learning_rate: tốc độ học (0.1 = học chậm nhưng chắc)
# ============================================================
print("\nĐang train XGBoost model...")
model = XGBRegressor(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    verbosity=0
)
model.fit(X_train, y_train)

# ============================================================
# PHẦN 6 — ĐÁNH GIÁ MODEL
# RMSE: sai số trung bình (đơn vị VNĐ) — càng thấp càng tốt
# R²: mô hình giải thích được bao nhiêu % biến động của data
#     R²=1.0 là hoàn hảo, R²≥0.75 là tốt cho đồ án
# ============================================================
y_pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print(f"\n{'='*40}")
print(f"KẾT QUẢ ĐÁNH GIÁ MODEL")
print(f"{'='*40}")
print(f"RMSE : {rmse:,.0f} VNĐ")
print(f"R²   : {r2:.4f}")
print(f"{'='*40}")

if r2 >= 0.75:
    print("✅ Model đạt yêu cầu đồ án (R² ≥ 0.75)")
else:
    print("⚠️ Model chưa đạt, cần điều chỉnh features")

# ============================================================
# PHẦN 7 — BIỂU ĐỒ 1: Actual vs Predicted
# So sánh giá trị thực tế vs dự đoán
# Nếu model tốt: các điểm nằm sát đường chéo đỏ
# ============================================================
plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.3, s=10, color='steelblue')
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         'r--', linewidth=2, label='Dự đoán hoàn hảo')
plt.xlabel('Doanh thu thực tế (VNĐ)')
plt.ylabel('Doanh thu dự đoán (VNĐ)')
plt.title(f'Actual vs Predicted\nR² = {r2:.4f} | RMSE = {rmse:,.0f} VNĐ')
plt.legend()
plt.tight_layout()
plt.savefig('ml/actual_vs_predicted.png', dpi=150)
plt.show()

# ============================================================
# PHẦN 8 — BIỂU ĐỒ 2: Feature Importance
# Yếu tố nào ảnh hưởng nhiều nhất đến doanh thu?
# Đây là insight quan trọng nhất để thuyết trình cho giảng viên
# ============================================================
importance_df = pd.DataFrame({
    'feature': feature_cols,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=True)

plt.figure(figsize=(8, 6))
plt.barh(importance_df['feature'], importance_df['importance'], color='steelblue')
plt.xlabel('Mức độ ảnh hưởng')
plt.title('Feature Importance — Yếu tố ảnh hưởng đến doanh thu')
plt.tight_layout()
plt.savefig('ml/feature_importance.png', dpi=150)
plt.show()

print("\n✅ Đã lưu 2 biểu đồ vào thư mục ml/")

# ============================================================
# PHẦN 9 — THỬ DỰ ĐOÁN MỘT SUẤT CHIẾU MỚI
# Đây là phần demo cho Streamlit sau này
# Nhập thông tin suất chiếu → model trả về doanh thu dự đoán
# ============================================================
print("\n--- THỬ DỰ ĐOÁN ---")
suat_moi = pd.DataFrame([{
    # 'so_luong': 2,     # XÓA DÒNG NÀY
    'loai_ghe_encoded':  1,
    'kenh_ban_encoded':  1,
    'khung_gio_encoded': 2,
    'loai_phong_encoded':2,
    'suc_chua':          250,
    'the_loai_encoded':  0,
    'diem_tmdb':         8.5,
    'thoi_luong':        150,
    'thang':             7,
    'thu':               6,
    'la_cuoi_tuan':      1,
    'la_le_tet':         0,
}])

du_doan = model.predict(suat_moi)[0]
print(f"Doanh thu dự đoán: {du_doan:,.0f} VNĐ")