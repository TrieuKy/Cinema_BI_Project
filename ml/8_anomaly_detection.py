import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder, StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# PHẦN 1 — LẤY DỮ LIỆU THEO SUẤT CHIẾU
# Gộp dữ liệu fact về cấp độ "suất chiếu" (showtime-level)
# vì anomaly cần phát hiện ở cấp suất chiếu, không phải từng vé
# ============================================================
engine = create_engine('postgresql://postgres:123@localhost:5000/cinema_bi')

query = """
    SELECT
        s.id_suat,
        s.khung_gio,
        s.ngay_chieu,
        r.loai_phong,
        r.suc_chua,
        m.ten_phim,
        m.the_loai,
        m.diem_tmdb,
        d.thu,
        d.la_cuoi_tuan,
        d.la_le_tet,
        COUNT(f.id_ve)        AS so_ve_ban,
        SUM(f.tong_tien)      AS doanh_thu,
        AVG(f.gia_ve)         AS gia_ve_tb
    FROM dim_showtime s
    JOIN dim_room r   ON s.id_phong = r.id_phong
    JOIN dim_movie m  ON s.id_phim  = m.id_phim
    JOIN dim_date d   ON s.ngay_chieu = d.ngay
    LEFT JOIN fact_ticket_sales f ON s.id_suat = f.id_suat
    GROUP BY s.id_suat, s.khung_gio, s.ngay_chieu, r.loai_phong,
             r.suc_chua, m.ten_phim, m.the_loai, m.diem_tmdb,
             d.thu, d.la_cuoi_tuan, d.la_le_tet
"""

print("Đang tải dữ liệu theo suất chiếu...")
df = pd.read_sql(query, engine)
df['so_ve_ban'] = df['so_ve_ban'].fillna(0)
df['doanh_thu'] = df['doanh_thu'].fillna(0)
df['gia_ve_tb'] = df['gia_ve_tb'].fillna(0)

# Tính occupancy rate cho từng suất chiếu
df['occupancy_rate'] = (df['so_ve_ban'] / df['suc_chua']).clip(upper=1.0)

print(f"Tổng số suất chiếu: {len(df):,}")
print(f"Doanh thu TB/suất: {df['doanh_thu'].mean():,.0f} VNĐ")
print(f"Occupancy TB: {df['occupancy_rate'].mean()*100:.1f}%")

# ============================================================
# PHẦN 2 — FEATURE ENGINEERING
# Encode categorical + chuẩn bị features cho Isolation Forest
# ============================================================
le = LabelEncoder()
for col in ['khung_gio', 'loai_phong', 'the_loai']:
    df[col + '_enc'] = le.fit_transform(df[col])

df['la_cuoi_tuan'] = df['la_cuoi_tuan'].astype(int)
df['la_le_tet']    = df['la_le_tet'].astype(int)

feature_cols = [
    'doanh_thu', 'so_ve_ban', 'occupancy_rate', 'gia_ve_tb',
    'khung_gio_enc', 'loai_phong_enc', 'the_loai_enc',
    'thu', 'la_cuoi_tuan', 'la_le_tet', 'diem_tmdb'
]
X = df[feature_cols].copy()

# Chuẩn hóa scale — quan trọng vì Isolation Forest dùng khoảng cách
scaler  = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ============================================================
# PHẦN 3 — TRAIN ISOLATION FOREST
# contamination=0.05: giả định 5% suất chiếu là bất thường
# n_estimators=200: số cây quyết định, càng nhiều càng ổn định
# Mỗi điểm dữ liệu được gán "anomaly score":
#   âm sâu hơn = bất thường hơn, gần 0 hoặc dương = bình thường
# ============================================================
print("\nĐang train Isolation Forest...")
model = IsolationForest(
    n_estimators=200,
    contamination=0.05,   # Kỳ vọng 5% là anomaly
    random_state=42,
    n_jobs=-1
)

df['anomaly_score'] = model.fit_predict(X_scaled)  # -1 = anomaly, 1 = normal
df['anomaly_value']  = model.decision_function(X_scaled)  # Điểm số chi tiết

df['is_anomaly'] = df['anomaly_score'] == -1

n_anomaly = df['is_anomaly'].sum()
print(f"✅ Phát hiện {n_anomaly:,} suất chiếu bất thường ({n_anomaly/len(df)*100:.1f}%)")

# ============================================================
# PHẦN 4 — PHÂN LOẠI ANOMALY: CAO BẤT THƯỜNG vs THẤP BẤT THƯỜNG
# So sánh doanh thu suất đó với TB của nhóm cùng điều kiện
# (cùng khung giờ, loại phòng) để biết nó cao hay thấp bất thường
# ============================================================
df['doanh_thu_tb_nhom'] = df.groupby(['khung_gio', 'loai_phong'])['doanh_thu']\
                              .transform('mean')

df['loai_anomaly'] = 'Bình thường'
df.loc[df['is_anomaly'] & (df['doanh_thu'] > df['doanh_thu_tb_nhom']), 'loai_anomaly'] = 'Cao bất thường'
df.loc[df['is_anomaly'] & (df['doanh_thu'] <= df['doanh_thu_tb_nhom']), 'loai_anomaly'] = 'Thấp bất thường'

print("\nPhân loại anomaly:")
print(df['loai_anomaly'].value_counts().to_string())

# ============================================================
# PHẦN 5 — TOP 10 ANOMALY ĐÁNG CHÚ Ý NHẤT
# Sắp xếp theo anomaly_value càng âm = càng bất thường
# ============================================================
top_anomalies = df[df['is_anomaly']].sort_values('anomaly_value').head(10)

print("\n" + "="*70)
print("TOP 10 SUẤT CHIẾU BẤT THƯỜNG NHẤT")
print("="*70)
display_cols = ['id_suat', 'ten_phim', 'khung_gio', 'loai_phong',
                'ngay_chieu', 'so_ve_ban', 'doanh_thu', 'loai_anomaly']
print(top_anomalies[display_cols].to_string(index=False))

# ============================================================
# PHẦN 6 — BIỂU ĐỒ 1: Scatter Doanh thu vs Occupancy, highlight anomaly
# ============================================================
plt.figure(figsize=(10, 6))
normal = df[~df['is_anomaly']]
anomaly_high = df[df['loai_anomaly'] == 'Cao bất thường']
anomaly_low  = df[df['loai_anomaly'] == 'Thấp bất thường']

plt.scatter(normal['occupancy_rate'], normal['doanh_thu'],
           alpha=0.3, s=15, color='steelblue', label='Bình thường')
plt.scatter(anomaly_high['occupancy_rate'], anomaly_high['doanh_thu'],
           alpha=0.8, s=60, color='green', marker='^', label='Cao bất thường')
plt.scatter(anomaly_low['occupancy_rate'], anomaly_low['doanh_thu'],
           alpha=0.8, s=60, color='red', marker='v', label='Thấp bất thường')

plt.xlabel('Occupancy Rate')
plt.ylabel('Doanh thu (VNĐ)')
plt.title('Phát hiện Anomaly — Doanh thu vs Occupancy Rate')
plt.legend()
plt.tight_layout()
plt.savefig('ml/anomaly_scatter.png', dpi=150)
plt.show()

# ============================================================
# PHẦN 7 — BIỂU ĐỒ 2: Anomaly theo khung giờ
# Khung giờ nào hay xảy ra bất thường nhất?
# ============================================================
anomaly_by_time = df[df['is_anomaly']].groupby('khung_gio').size()\
                                       .reindex(['Sáng', 'Chiều', 'Tối', 'Khuya'])

plt.figure(figsize=(8, 5))
anomaly_by_time.plot(kind='bar', color='coral')
plt.xlabel('Khung giờ')
plt.ylabel('Số lượng anomaly')
plt.title('Phân bổ Anomaly theo khung giờ chiếu')
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('ml/anomaly_by_time.png', dpi=150)
plt.show()

# ============================================================
# PHẦN 8 — LƯU KẾT QUẢ ĐỂ DÙNG TRONG STREAMLIT
# ============================================================
output_cols = ['id_suat', 'ten_phim', 'the_loai', 'khung_gio', 'loai_phong',
              'ngay_chieu', 'thu', 'la_cuoi_tuan', 'la_le_tet',
              'so_ve_ban', 'doanh_thu', 'occupancy_rate',
              'is_anomaly', 'loai_anomaly', 'anomaly_value']

df[output_cols].to_csv('ml/anomaly_results.csv', index=False)
print("\n✅ Đã lưu kết quả vào ml/anomaly_results.csv")
print("✅ Đã lưu 2 biểu đồ vào thư mục ml/")