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
    {'id_phong': 'R05', 'ten_phong': 'Cinema 05', 'loai_phong': '4DX', 'suc_chua': 80, 'tang': 3}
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
# Danh sách ngày lễ Việt Nam 2023-2024
ngay_le = [
    # 2023
    '2023-01-01', '2023-01-02',                          # Tết Dương lịch
    '2023-01-20', '2023-01-21', '2023-01-22',            # Tết Nguyên Đán nghỉ bù
    '2023-01-23', '2023-01-24', '2023-01-25', '2023-01-26', '2023-01-27',
    '2023-04-29', '2023-04-30', '2023-05-01', '2023-05-02', '2023-05-03',
    '2023-09-01', '2023-09-02', '2023-09-04',
    '2023-12-31',
    # 2024
    '2024-01-01',
    '2024-02-08', '2024-02-09', '2024-02-10', '2024-02-11',
    '2024-02-12', '2024-02-13', '2024-02-14', '2024-02-15', '2024-02-16',
    '2024-04-18', '2024-04-29', '2024-04-30', '2024-05-01',
    '2024-09-02', '2024-09-03',
    '2024-12-31',
]
ngay_le = pd.to_datetime(ngay_le).date
df_date['la_le_tet'] = df_date['ngay'].isin(ngay_le)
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
movies = [
    {'id_phim': 'MOV001', 'ten_phim': 'Fast X',                    'the_loai': 'Action',  'thoi_luong': 141, 'rating_age': 'T13', 'diem_tmdb': 7.1, 'ngon_ngu': 'Tiếng Anh', 'quoc_gia': 'Mỹ',       'ngay_khoi_chieu': '2023-05-19'},
    {'id_phim': 'MOV002', 'ten_phim': 'Oppenheimer',               'the_loai': 'Drama',   'thoi_luong': 180, 'rating_age': 'T16', 'diem_tmdb': 8.4, 'ngon_ngu': 'Tiếng Anh', 'quoc_gia': 'Mỹ',       'ngay_khoi_chieu': '2023-07-21'},
    {'id_phim': 'MOV003', 'ten_phim': 'Barbie',                    'the_loai': 'Comedy',  'thoi_luong': 114, 'rating_age': 'T13', 'diem_tmdb': 6.9, 'ngon_ngu': 'Tiếng Anh', 'quoc_gia': 'Mỹ',       'ngay_khoi_chieu': '2023-07-21'},
    {'id_phim': 'MOV004', 'ten_phim': 'Guardians of the Galaxy 3', 'the_loai': 'Action',  'thoi_luong': 150, 'rating_age': 'T13', 'diem_tmdb': 7.9, 'ngon_ngu': 'Tiếng Anh', 'quoc_gia': 'Mỹ',       'ngay_khoi_chieu': '2023-05-05'},
    {'id_phim': 'MOV005', 'ten_phim': 'The Little Mermaid',        'the_loai': 'Romance', 'thoi_luong': 135, 'rating_age': 'P',   'diem_tmdb': 6.4, 'ngon_ngu': 'Tiếng Anh', 'quoc_gia': 'Mỹ',       'ngay_khoi_chieu': '2023-05-26'},
    {'id_phim': 'MOV006', 'ten_phim': 'Mission Impossible 7',      'the_loai': 'Action',  'thoi_luong': 163, 'rating_age': 'T13', 'diem_tmdb': 7.7, 'ngon_ngu': 'Tiếng Anh', 'quoc_gia': 'Mỹ',       'ngay_khoi_chieu': '2023-07-12'},
    {'id_phim': 'MOV007', 'ten_phim': 'Elemental',                 'the_loai': 'Comedy',  'thoi_luong': 101, 'rating_age': 'P',   'diem_tmdb': 6.9, 'ngon_ngu': 'Tiếng Anh', 'quoc_gia': 'Mỹ',       'ngay_khoi_chieu': '2023-06-16'},
    {'id_phim': 'MOV008', 'ten_phim': 'Nhà Bà Nữ',                'the_loai': 'Comedy',  'thoi_luong': 128, 'rating_age': 'T13', 'diem_tmdb': 7.5, 'ngon_ngu': 'Tiếng Việt','quoc_gia': 'Việt Nam',  'ngay_khoi_chieu': '2023-02-10'},
    {'id_phim': 'MOV009', 'ten_phim': 'Lật Mặt 6',                'the_loai': 'Action',  'thoi_luong': 132, 'rating_age': 'T16', 'diem_tmdb': 7.2, 'ngon_ngu': 'Tiếng Việt','quoc_gia': 'Việt Nam',  'ngay_khoi_chieu': '2023-04-28'},
    {'id_phim': 'MOV010', 'ten_phim': 'John Wick 4',               'the_loai': 'Action',  'thoi_luong': 169, 'rating_age': 'T18', 'diem_tmdb': 7.7, 'ngon_ngu': 'Tiếng Anh', 'quoc_gia': 'Mỹ',       'ngay_khoi_chieu': '2023-03-24'},
    {'id_phim': 'MOV011', 'ten_phim': 'Aquaman 2',                 'the_loai': 'Action',  'thoi_luong': 124, 'rating_age': 'T13', 'diem_tmdb': 6.0, 'ngon_ngu': 'Tiếng Anh', 'quoc_gia': 'Mỹ',       'ngay_khoi_chieu': '2023-12-22'},
    {'id_phim': 'MOV012', 'ten_phim': 'Spider-Man: Across the Spider-Verse', 'the_loai': 'Action', 'thoi_luong': 140, 'rating_age': 'T13', 'diem_tmdb': 8.6, 'ngon_ngu': 'Tiếng Anh', 'quoc_gia': 'Mỹ', 'ngay_khoi_chieu': '2023-06-02'},
    {'id_phim': 'MOV013', 'ten_phim': 'Dune: Part Two',            'the_loai': 'Sci-Fi',  'thoi_luong': 166, 'rating_age': 'T13', 'diem_tmdb': 8.5, 'ngon_ngu': 'Tiếng Anh', 'quoc_gia': 'Mỹ',       'ngay_khoi_chieu': '2024-03-01'},
    {'id_phim': 'MOV014', 'ten_phim': 'Deadpool & Wolverine',      'the_loai': 'Action',  'thoi_luong': 128, 'rating_age': 'T18', 'diem_tmdb': 7.9, 'ngon_ngu': 'Tiếng Anh', 'quoc_gia': 'Mỹ',       'ngay_khoi_chieu': '2024-07-26'},
    {'id_phim': 'MOV015', 'ten_phim': 'Inside Out 2',              'the_loai': 'Comedy',  'thoi_luong': 100, 'rating_age': 'P',   'diem_tmdb': 7.7, 'ngon_ngu': 'Tiếng Anh', 'quoc_gia': 'Mỹ',       'ngay_khoi_chieu': '2024-06-14'},
    {'id_phim': 'MOV016', 'ten_phim': 'Lật Mặt 7',                'the_loai': 'Action',  'thoi_luong': 130, 'rating_age': 'T16', 'diem_tmdb': 7.3, 'ngon_ngu': 'Tiếng Việt','quoc_gia': 'Việt Nam',  'ngay_khoi_chieu': '2024-04-26'},
    {'id_phim': 'MOV017', 'ten_phim': 'Godzilla x Kong',           'the_loai': 'Action',  'thoi_luong': 115, 'rating_age': 'T13', 'diem_tmdb': 6.3, 'ngon_ngu': 'Tiếng Anh', 'quoc_gia': 'Mỹ',       'ngay_khoi_chieu': '2024-03-29'},
    {'id_phim': 'MOV018', 'ten_phim': 'Alien: Romulus',            'the_loai': 'Horror',  'thoi_luong': 119, 'rating_age': 'T18', 'diem_tmdb': 7.3, 'ngon_ngu': 'Tiếng Anh', 'quoc_gia': 'Mỹ',       'ngay_khoi_chieu': '2024-08-16'},
    {'id_phim': 'MOV019', 'ten_phim': 'Kungfu Panda 4',            'the_loai': 'Comedy',  'thoi_luong': 94,  'rating_age': 'P',   'diem_tmdb': 6.7, 'ngon_ngu': 'Tiếng Anh', 'quoc_gia': 'Mỹ',       'ngay_khoi_chieu': '2024-03-08'},
    {'id_phim': 'MOV020', 'ten_phim': 'Venom: The Last Dance',     'the_loai': 'Action',  'thoi_luong': 109, 'rating_age': 'T13', 'diem_tmdb': 6.5, 'ngon_ngu': 'Tiếng Anh', 'quoc_gia': 'Mỹ',       'ngay_khoi_chieu': '2024-10-25'},
]
df_movie = pd.DataFrame(movies)
df_movie.to_csv('dim_movie.csv', index=False, encoding='utf-8-sig')
# Mặc định của pandas là mode='w' — ghi đè hoàn toàn


print("Hoàn tất! Đã xuất 4 file CSV: dim_room, dim_date, dim_customer, dim_movie vào thư mục hiện tại.")