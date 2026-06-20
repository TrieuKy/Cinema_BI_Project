import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns

# ============================================================
# PHẦN 1 — LẤY DỮ LIỆU KHÁCH HÀNG THÀNH VIÊN
# Chỉ lấy khách có id_khach (35% có thẻ thành viên)
# Khách vãng lai (id_khach = NULL) không phân tích được
# ============================================================
engine = create_engine('postgresql://postgres:123@localhost:5000/cinema_bi')

query = """
    SELECT
        f.id_khach,
        COUNT(f.id_ve)                    AS so_lan_mua,      -- Frequency
        SUM(f.tong_tien)                  AS tong_chi_tieu,   -- Monetary
        MAX(d.ngay)                       AS lan_mua_cuoi,    -- Recency (ngày mua gần nhất)
        AVG(f.gia_ve)                     AS gia_ve_tb,
        SUM(f.so_luong)                   AS tong_ve,
        c.loai_the,
        c.do_tuoi,
        c.gioi_tinh
    FROM fact_ticket_sales f
    JOIN dim_date d    ON f.id_ngay  = d.id_ngay
    JOIN dim_customer c ON f.id_khach = c.id_khach
    WHERE f.id_khach IS NOT NULL
    GROUP BY f.id_khach, c.loai_the, c.do_tuoi, c.gioi_tinh
"""

print("Đang tải dữ liệu khách hàng...")
df = pd.read_sql(query, engine)
print(f"Tổng số khách hàng thành viên: {len(df):,}")

# ============================================================
# PHẦN 2 — TÍNH RFM (Recency, Frequency, Monetary)
# Đây là framework phân tích khách hàng phổ biến nhất trong
# ngành bán lẻ và giải trí
# R (Recency): Mua gần đây chưa? → số ngày kể từ lần mua cuối
# F (Frequency): Mua bao nhiêu lần?
# M (Monetary): Tổng chi tiêu bao nhiêu?
# ============================================================
print("\nTính RFM scores...")

# Ngày tham chiếu = ngày cuối cùng trong dataset + 1
ngay_ref = pd.to_datetime('2025-01-01')
df['lan_mua_cuoi'] = pd.to_datetime(df['lan_mua_cuoi'])
df['recency'] = (ngay_ref - df['lan_mua_cuoi']).dt.days

# ============================================================
# PHẦN 3 — CHUẨN BỊ FEATURES CHO CLUSTERING
# StandardScaler: đưa tất cả features về cùng scale (mean=0, std=1)
# Quan trọng vì K-Means dùng khoảng cách Euclidean —
# feature nào có giá trị lớn hơn sẽ ảnh hưởng nhiều hơn nếu không scale
# ============================================================
le = LabelEncoder()
df['loai_the_encoded'] = le.fit_transform(df['loai_the'])
df['do_tuoi_encoded']  = le.fit_transform(df['do_tuoi'])
df['gioi_tinh_encoded']= le.fit_transform(df['gioi_tinh'])

feature_cols = [
    'recency',          # Ngày kể từ lần mua cuối
    'so_lan_mua',       # Số lần mua (Frequency)
    'tong_chi_tieu',    # Tổng chi tiêu (Monetary)
    'gia_ve_tb',        # Giá vé trung bình (hành vi chi tiêu)
    'tong_ve',          # Tổng số vé đã mua
    'loai_the_encoded', # Loại thẻ thành viên
    'do_tuoi_encoded',  # Nhóm tuổi
]

X = df[feature_cols].copy()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ============================================================
# PHẦN 4 — TÌM SỐ CLUSTER TỐI ƯU (Elbow Method)
# Chạy K-Means với K từ 2 đến 10
# Vẽ biểu đồ Inertia — điểm "khuỷu tay" là K tối ưu
# Inertia: tổng bình phương khoảng cách từ mỗi điểm đến tâm cluster
# ============================================================
print("Đang tìm số cluster tối ưu (Elbow Method)...")
inertias = []
silhouette_scores = []
K_range = range(2, 9)

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)
    sil = silhouette_score(X_scaled, km.labels_, sample_size=5000)
    silhouette_scores.append(sil)
    print(f"  K={k} | Inertia={km.inertia_:,.0f} | Silhouette={sil:.4f}")

# Vẽ Elbow Chart
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

ax1.plot(K_range, inertias, 'bo-', linewidth=2)
ax1.set_xlabel('Số cluster (K)')
ax1.set_ylabel('Inertia')
ax1.set_title('Elbow Method — Tìm K tối ưu')
ax1.grid(True, alpha=0.3)

ax2.plot(K_range, silhouette_scores, 'ro-', linewidth=2)
ax2.set_xlabel('Số cluster (K)')
ax2.set_ylabel('Silhouette Score')
ax2.set_title('Silhouette Score theo K')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('ml/elbow_chart.png', dpi=150)
plt.show()

# ============================================================
# PHẦN 5 — TRAIN K-MEANS VỚI K=4
# 4 cluster phù hợp cho phân khúc khách hàng rạp chiếu phim:
# Thường sẽ ra: Khách VIP, Khách thường xuyên, Khách thỉnh thoảng, Khách mới
# Điều chỉnh K dựa theo Elbow chart nếu cần
# ============================================================
K_OPTIMAL = 4
print(f"\nTrain K-Means với K={K_OPTIMAL}...")
kmeans = KMeans(n_clusters=K_OPTIMAL, random_state=42, n_init=10)
df['cluster'] = kmeans.fit_predict(X_scaled)

sil_final = silhouette_score(X_scaled, df['cluster'], sample_size=5000)
print(f"Silhouette Score cuối: {sil_final:.4f}")
if sil_final >= 0.4:
    print("✅ Clustering đạt yêu cầu (Silhouette ≥ 0.4)")
else:
    print("⚠️ Silhouette thấp — các cluster chưa tách biệt rõ")

# ============================================================
# PHẦN 6 — PHÂN TÍCH ĐẶC ĐIỂM TỪNG CLUSTER
# Profile từng nhóm khách hàng để đặt tên và rút insight
# ============================================================
print("\n" + "="*60)
print("ĐẶC ĐIỂM TỪNG CLUSTER")
print("="*60)

profile = df.groupby('cluster').agg(
    so_khach      =('id_khach',      'count'),
    recency_tb    =('recency',       'mean'),
    tan_suat_tb   =('so_lan_mua',    'mean'),
    chi_tieu_tb   =('tong_chi_tieu', 'mean'),
    gia_ve_tb     =('gia_ve_tb',     'mean'),
    tong_ve_tb    =('tong_ve',       'mean'),
).round(1)

print(profile.to_string())

# Đặt tên cluster dựa theo profile
# (Tên có thể thay đổi sau khi xem kết quả thực tế)
cluster_names = {
    0: 'Không hoạt động',
    1: 'VIP / Trung thành',
    2: 'Thường xuyên',
    3: 'Thỉnh thoảng',
}
df['cluster_name'] = df['cluster'].map(cluster_names)

# ============================================================
# PHẦN 7 — BIỂU ĐỒ PHÂN TÍCH CLUSTER
# Scatter plot: Frequency vs Monetary, màu theo cluster
# Đây là biểu đồ kinh điển trong RFM analysis
# ============================================================
colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12']

plt.figure(figsize=(10, 6))
for i, name in cluster_names.items():
    mask = df['cluster'] == i
    plt.scatter(
        df[mask]['so_lan_mua'],
        df[mask]['tong_chi_tieu'],
        c=colors[i], label=name, alpha=0.4, s=15
    )
plt.xlabel('Số lần mua (Frequency)')
plt.ylabel('Tổng chi tiêu (Monetary)')
plt.title('Phân khúc khách hàng — RFM Clustering')
plt.legend()
plt.tight_layout()
plt.savefig('ml/customer_clusters.png', dpi=150)
plt.show()

# ============================================================
# PHẦN 8 — BIỂU ĐỒ CƠ CẤU CLUSTER
# Pie chart: tỷ lệ khách hàng trong từng nhóm
# ============================================================
cluster_counts = df['cluster_name'].value_counts()

plt.figure(figsize=(7, 7))
plt.pie(
    cluster_counts,
    labels=cluster_counts.index,
    autopct='%1.1f%%',
    colors=colors,
    startangle=90
)
plt.title('Cơ cấu phân khúc khách hàng')
plt.tight_layout()
plt.savefig('ml/cluster_pie.png', dpi=150)
plt.show()

print("\n✅ Đã lưu 3 biểu đồ vào thư mục ml/")
print(f"\nPhân bổ khách hàng theo cluster:")
print(df['cluster_name'].value_counts().to_string())