import pandas as pd
import numpy as np
import random

np.random.seed(42)
random.seed(42)

print("Đang đọc dữ liệu 4 bảng Dimension nền tảng...")
df_room = pd.read_csv('dim_room.csv')
df_movie = pd.read_csv('dim_movie.csv')
df_date = pd.read_csv('dim_date.csv')
df_customer = pd.read_csv('dim_customer.csv')

# Chuẩn bị lookup
le_tet_set = set(df_date[df_date['la_le_tet'] == True]['id_ngay'].tolist())
tmdb_scores = df_movie.set_index('id_phim')['diem_tmdb'].to_dict()

# --- BƯỚC 1: TẠO DIM_SHOWTIME ---
print("Đang lên lịch Suất chiếu (dim_showtime)...")
showtimes = []
showtime_id_counter = 1

khung_gio_list = [
    ('Sáng',  '09:00:00'),
    ('Chiều', '14:00:00'),
    ('Tối',   '19:30:00'),
    ('Khuya', '23:00:00')
]

for _, row in df_date.iterrows():
    num_shows = random.randint(5, 8)
    for _ in range(num_shows):
        phong = df_room.sample(1).iloc[0]
        phim  = df_movie.sample(1).iloc[0]
        kg    = random.choice(khung_gio_list)

        showtimes.append({
            'id_suat':      f"SH{showtime_id_counter:06d}",
            'id_phim':      phim['id_phim'],
            'id_phong':     phong['id_phong'],
            'ngay_chieu':   row['ngay'],
            'gio_bat_dau':  kg[1],
            'khung_gio':    kg[0],
            # Cột tạm — dùng để tính fact, KHÔNG export vào CSV
            '_suc_chua':    phong['suc_chua'],
            '_loai_phong':  phong['loai_phong'],
            '_la_cuoi_tuan': row['la_cuoi_tuan'],
            '_id_ngay':     row['id_ngay'],
        })
        showtime_id_counter += 1

df_showtime = pd.DataFrame(showtimes)

# Export dim_showtime — chỉ các cột đúng schema DB
df_showtime[['id_suat', 'id_phim', 'id_phong', 'ngay_chieu', 'gio_bat_dau', 'khung_gio']]\
    .to_csv('dim_showtime.csv', index=False, encoding='utf-8-sig')


# --- BƯỚC 2: TẠO FACT_TICKET_SALES ---
print("Đang mô phỏng khách mua vé... vui lòng đợi 5-10 giây.")
tickets = []
customer_ids = df_customer['id_khach'].tolist()

for _, show in df_showtime.iterrows():

    # ── OCCUPANCY RATE ──────────────────────────────────────────
    base_occ = random.uniform(0.10, 0.30)   # Nền: 10–30% (ngày thường, vắng)

    if show['_la_cuoi_tuan']:               base_occ += 0.35  # Cuối tuần (+35%)
    if show['khung_gio'] == 'Tối':          base_occ += 0.25  # Khung giờ vàng (+25%)
    if show['khung_gio'] == 'Khuya':        base_occ -= 0.05  # Khuya hơi vắng (-5%)
    if show['_loai_phong'] == 'IMAX':       base_occ += 0.15  # IMAX hay cháy vé (+15%)
    if show['_id_ngay'] in le_tet_set:      base_occ += 0.20  # Lễ/Tết đông hơn (+20%)

    # Điều chỉnh theo điểm TMDb của phim
    tmdb = tmdb_scores.get(show['id_phim'], 7.0)
    if tmdb >= 8.0:   base_occ += 0.20   # Phim bom tấn, điểm cao
    elif tmdb <= 6.0: base_occ -= 0.10   # Phim dưới trung bình

    occupancy    = min(base_occ, 0.98)   # Tối đa 98% (không bao giờ full tuyệt đối)
    tickets_sold = int(show['_suc_chua'] * occupancy)

    for _ in range(tickets_sold):

        # ── GIÁ VÉ ĐỘNG ─────────────────────────────────────────
        gia_ve   = 90000   # Giá nền 2D (CGV 2023-2024)
        loai_ghe = np.random.choice(['Thường', 'VIP', 'Sweetbox'], p=[0.60, 0.30, 0.10])

        if loai_ghe == 'VIP':      gia_ve += 20000
        elif loai_ghe == 'Sweetbox': gia_ve += 40000

        if show['_la_cuoi_tuan']:              gia_ve += 20000  # Phụ thu cuối tuần
        if show['_loai_phong'] == '3D':        gia_ve += 40000
        if show['_loai_phong'] in ('4DX', 'IMAX'): gia_ve += 80000

        # ── SỐ LƯỢNG VÉ MỖI GIAO DỊCH ──────────────────────────
        so_luong = int(np.random.choice([1, 2, 3], p=[0.60, 0.35, 0.05]))

        # ── KHÁCH HÀNG ──────────────────────────────────────────
        # 35% quẹt thẻ thành viên, 65% khách vãng lai
        id_khach = random.choice(customer_ids) if random.random() < 0.35 else None

        kenh_ban = np.random.choice(['POS', 'App', 'Web'], p=[0.40, 0.40, 0.20])

        tickets.append({
            'id_suat':   show['id_suat'],
            'id_khach':  id_khach,
            'id_ngay':   show['_id_ngay'],
            'id_phong':  show['id_phong'],
            'loai_ghe':  loai_ghe,
            'gia_ve':    gia_ve,
            'so_luong':  so_luong,
            'tong_tien': gia_ve * so_luong,
            'kenh_ban':  kenh_ban,
        })

df_fact = pd.DataFrame(tickets)
df_fact.to_csv('fact_ticket_sales.csv', index=False, encoding='utf-8-sig')

print(f"XONG! Đã tạo {len(df_showtime):,} suất chiếu và {len(df_fact):,} giao dịch vé.")
print(f"Tổng doanh thu mô phỏng: {df_fact['tong_tien'].sum():,.0f} VNĐ")
print(f"Occupancy trung bình: {len(df_fact) / df_showtime['_suc_chua'].sum() * 100:.1f}%")