import pandas as pd
import numpy as np
from faker import Faker
from datetime import timedelta, date

# Sử dụng Faker bản địa hóa tiếng Việt
fake = Faker('vi_VN')

print("Đang tạo dữ liệu Dimension...")

# 1. Tạo dim_room (5 phòng chiếu đặc trưng)
rooms = [
    {'id_phong': 'R01', 'ten_phong': 'Cinema 01', 'loai_phong': '2D', 'suc_chua': 120, 'tang': 1},
    {'id_phong': 'R02', 'ten_phong': 'Cinema 02', 'loai_phong': '2D', 'suc_chua': 120, 'tang': 1},
    {'id_phong': 'R03', 'ten_phong': 'Cinema 03', 'loai_phong': '3D', 'suc_chua': 150, 'tang': 2},
    {'id_phong': 'R04', 'ten_phong': 'Cinema 04', 'loai_phong': 'IMAX', 'suc_chua': 250, 'tang': 2},
    {'id_phong': 'R05', 'ten_phong': 'Cinema 05', 'loai_phong': 'Sweetbox', 'suc_chua': 80, 'tang': 3}
]
df_room = pd.DataFrame(rooms)
df_room.to_csv('dim_room.csv', index=False, encoding='utf-8-sig')

# 2. Tạo dim_date (Tự động sinh từng ngày trong 2 năm 2023 - 2024)
dates = pd.date_range(start='2023-01-01', end='2024-12-31')
df_date = pd.DataFrame({
    'id_ngay': dates.strftime('%Y%m%d').astype(int),
    'ngay': dates.date,
    'thang': dates.month,
    'quy': dates.quarter,
    'nam': dates.year,
    'thu': dates.dayofweek + 1, # 1=Thứ 2, 7=Chủ nhật
    'la_cuoi_tuan': dates.dayofweek.isin([4, 5, 6]), # T6, T7, CN
    'la_le_tet': False # Đơn giản hóa bước đầu
})
df_date.to_csv('dim_date.csv', index=False, encoding='utf-8-sig')

# 3. Tạo dim_customer (Mô phỏng 5,000 Khách hàng thành viên)
customers = []
for i in range(1, 5001):
    customers.append({
        'id_khach': f'CUS{str(i).zfill(5)}',
        # Set tỷ lệ: 70% Member thường, 20% VIP, 10% VVIP
        'loai_the': np.random.choice(['Member', 'VIP', 'VVIP'], p=[0.7, 0.2, 0.1]),
        'gioi_tinh': np.random.choice(['Nam', 'Nữ']),
        # Trọng số độ tuổi phản ánh khách ra rạp chủ yếu là gen Z và Millennials
        'do_tuoi': np.random.choice(['Dưới 18', '18-24', '25-34', '35-44', 'Trên 45'], p=[0.1, 0.45, 0.3, 0.1, 0.05]),
        'ngay_dang_ky': fake.date_between(start_date=date(2022, 1, 1), end_date=date(2024, 12, 31)),
        'diem_tich_luy': np.random.randint(0, 5000)
    })
df_customer = pd.DataFrame(customers)
df_customer.to_csv('dim_customer.csv', index=False, encoding='utf-8-sig')

# 4. Tạo dim_movie (Mô phỏng 20 phim cơ bản)
movies = []
genres = ['Action', 'Romance', 'Horror', 'Comedy', 'Sci-Fi']
for i in range(1, 21):
    movies.append({
        'id_phim': f'MOV{str(i).zfill(3)}',
        'ten_phim': f'Phim rạp Demo {i}',
        'the_loai': np.random.choice(genres),
        'thoi_luong': np.random.randint(90, 150),
        'rating_age': np.random.choice(['P', 'T13', 'T16', 'T18']),
        'diem_tmdb': round(np.random.uniform(5.0, 9.5), 1),
        'ngon_ngu': np.random.choice(['Tiếng Việt', 'Tiếng Anh', 'Tiếng Hàn'], p=[0.2, 0.6, 0.2]),
        'quoc_gia': 'Global',
        'ngay_khoi_chieu': fake.date_between(start_date=date(2023, 1, 1), end_date=date(2024, 12, 31))
    })
df_movie = pd.DataFrame(movies)
df_movie.to_csv('dim_movie.csv', index=False, encoding='utf-8-sig')

print("Hoàn tất! Đã xuất 4 file CSV: dim_room, dim_date, dim_customer, dim_movie vào thư mục hiện tại.")