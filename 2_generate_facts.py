import pandas as pd
import numpy as np
import random

# Đặt seed để kết quả random luôn cố định (dễ tái tạo dữ liệu nếu chạy lại)
np.random.seed(42)
random.seed(42)

print("Đang đọc dữ liệu 4 bảng Dimension nền tảng...")
df_room = pd.read_csv('dim_room.csv')
df_movie = pd.read_csv('dim_movie.csv')
df_date = pd.read_csv('dim_date.csv')
df_customer = pd.read_csv('dim_customer.csv')

# --- BƯỚC 1: TẠO DIM_SHOWTIME (SUẤT CHIẾU) ---
print("Đang lên lịch Suất chiếu (dim_showtime)...")
showtimes = []
showtime_id_counter = 1

khung_gio_list = [
    ('Sáng', '09:00:00'),
    ('Chiều', '14:00:00'),
    ('Tối', '19:30:00'),
    ('Khuya', '23:00:00')
]

for index, row in df_date.iterrows():
    # Mỗi ngày cụm rạp chiếu khoảng 5-8 suất
    num_shows = random.randint(5, 8)
    for _ in range(num_shows):
        phong = df_room.sample(1).iloc[0]
        phim = df_movie.sample(1).iloc[0]
        kg = random.choice(khung_gio_list)
        
        showtimes.append({
            'id_suat': f"SH{showtime_id_counter:06d}",
            'id_phim': phim['id_phim'],
            'id_phong': phong['id_phong'],
            'ngay_chieu': row['ngay'],
            'gio_bat_dau': kg[1],
            'khung_gio': kg[0],
            'suc_chua': phong['suc_chua'], # Giữ tạm để tính giới hạn vé bán
            'loai_phong': phong['loai_phong'],
            'la_cuoi_tuan': row['la_cuoi_tuan'],
            'id_ngay': row['id_ngay']
        })
        showtime_id_counter += 1

df_showtime = pd.DataFrame(showtimes)
# Lọc bỏ các cột dùng tạm, chỉ giữ các cột đúng thiết kế DB
df_showtime_export = df_showtime[['id_suat', 'id_phim', 'id_phong', 'ngay_chieu', 'gio_bat_dau', 'khung_gio']]
df_showtime_export.to_csv('dim_showtime.csv', index=False, encoding='utf-8-sig')


# --- BƯỚC 2: TẠO FACT_TICKET_SALES (BÁN VÉ) ---
print("Đang mô phỏng khách mua vé... Quá trình này tạo ~100.000 dòng, vui lòng đợi 3-5 giây.")
tickets = []
customer_ids = df_customer['id_khach'].tolist()

for index, show in df_showtime.iterrows():
    # LOGIC NGHIỆP VỤ 1: Tỷ lệ lấp đầy ghế (Occupancy Rate)
    # Rạp vắng thì 10-30% ghế có người
    base_occ = random.uniform(0.1, 0.3) 
    
    if show['la_cuoi_tuan']: base_occ += 0.35  # Cuối tuần đông khách (+35%)
    if show['khung_gio'] == 'Tối': base_occ += 0.25  # Khung giờ vàng (+25%)
    if show['loai_phong'] == 'IMAX': base_occ += 0.15 # Phim rạp IMAX dễ cháy vé (+15%)
    
    # Đảm bảo không bán lố sức chứa phòng
    occupancy = min(base_occ, 1.0)
    tickets_sold = int(show['suc_chua'] * occupancy)
    
    for _ in range(tickets_sold):
        # LOGIC NGHIỆP VỤ 2: Tính giá vé động
        gia_ve = 80000
        loai_ghe = np.random.choice(['Thường', 'VIP', 'Sweetbox'], p=[0.6, 0.3, 0.1])
        
        if loai_ghe == 'VIP': gia_ve += 15000
        elif loai_ghe == 'Sweetbox': gia_ve += 30000
        
        if show['la_cuoi_tuan']: gia_ve += 20000 # Cuối tuần phụ thu 20k
        if show['loai_phong'] == '3D': gia_ve += 40000
        if show['loai_phong'] in ['4DX', 'IMAX']: gia_ve += 80000
        
        # LOGIC NGHIỆP VỤ 3: Tỷ lệ quẹt thẻ thành viên
        # 35% khách quẹt thẻ (giống thực tế CGV), 65% khách vãng lai (không có id_khach)
        is_member = random.random() < 0.35
        id_khach = random.choice(customer_ids) if is_member else None
        
        kenh_ban = np.random.choice(['POS', 'App', 'Web'], p=[0.4, 0.4, 0.2])
        
        tickets.append({
            'id_suat': show['id_suat'],
            'id_khach': id_khach,
            'id_ngay': show['id_ngay'],
            'id_phong': show['id_phong'],
            'loai_ghe': loai_ghe,
            'gia_ve': gia_ve,
            'so_luong': 1,
            'tong_tien': gia_ve,
            'kenh_ban': kenh_ban
        })

df_fact = pd.DataFrame(tickets)
# Không xuất cột id_ve vì PostgreSQL sẽ tự động tạo (SERIAL)
df_fact.to_csv('fact_ticket_sales.csv', index=False, encoding='utf-8-sig')

print(f"XONG! Đã tạo {len(df_showtime)} suất chiếu và {len(df_fact):,} giao dịch vé.")