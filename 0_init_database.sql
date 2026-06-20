
-- 1. Bảng Thông tin phim
CREATE TABLE dim_movie (
    id_phim VARCHAR(50) PRIMARY KEY,
    ten_phim VARCHAR(255) NOT NULL,
    the_loai VARCHAR(100),
    thoi_luong INT,           -- Tính bằng phút
    rating_age VARCHAR(10),   -- P, K, T13, T16, T18
    diem_tmdb NUMERIC(3,1),   -- Điểm đánh giá (ví dụ: 8.5)
    ngon_ngu VARCHAR(50),
    quoc_gia VARCHAR(50),
    ngay_khoi_chieu DATE
);

-- 2. Bảng Phòng chiếu
CREATE TABLE dim_room (
    id_phong VARCHAR(50) PRIMARY KEY,
    ten_phong VARCHAR(100) NOT NULL,
    loai_phong VARCHAR(50),   -- 2D, 3D, IMAX, 4DX
    suc_chua INT,             -- Dùng để tính toán tỷ lệ lấp đầy (Occupancy)
    tang INT
);

-- 3. Bảng Suất chiếu
CREATE TABLE dim_showtime (
    id_suat VARCHAR(50) PRIMARY KEY,
    id_phim VARCHAR(50) REFERENCES dim_movie(id_phim),
    id_phong VARCHAR(50) REFERENCES dim_room(id_phong),
    ngay_chieu DATE,
    gio_bat_dau TIME,
    khung_gio VARCHAR(50)     -- Sáng/Chiều/Tối/Khuya (tiền xử lý sẵn cho Dashboard)
);

-- 4. Bảng Thời gian (Date Dimension)
-- Lưu ý: id_ngay thường dùng định dạng số nguyên YYYYMMDD để query nhanh (VD: 20240512)
CREATE TABLE dim_date (
    id_ngay INT PRIMARY KEY,
    ngay DATE UNIQUE,
    thang INT,
    quy INT,
    nam INT,
    thu INT,                  -- 1 (Chủ nhật) đến 7 (Thứ 7)
    la_cuoi_tuan BOOLEAN,     -- TRUE/FALSE
    la_le_tet BOOLEAN         -- TRUE/FALSE
);

-- 5. Bảng Khách hàng
CREATE TABLE dim_customer (
    id_khach VARCHAR(50) PRIMARY KEY,
    loai_the VARCHAR(50),     -- Member, VIP, VVIP
    gioi_tinh VARCHAR(10),
    do_tuoi VARCHAR(20),      -- VD: '18-24'
    ngay_dang_ky DATE,
    diem_tich_luy INT
);
    -- Bảng Giao dịch bán vé (Fact Table)
CREATE TABLE fact_ticket_sales (
    id_ve SERIAL PRIMARY KEY, -- Tự động tăng
    id_suat VARCHAR(50) REFERENCES dim_showtime(id_suat),
    id_khach VARCHAR(50) REFERENCES dim_customer(id_khach),
    id_ngay INT REFERENCES dim_date(id_ngay),
    id_phong VARCHAR(50) REFERENCES dim_room(id_phong),
    loai_ghe VARCHAR(50),     -- Thường, VIP, Sweetbox
    gia_ve INT,               -- Chứa số tiền thực tế (VNĐ)
    so_luong INT DEFAULT 1,
    tong_tien INT,            -- gia_ve * so_luong
    kenh_ban VARCHAR(50)      -- POS, App, Web
);

-- Cài đặt Index để tăng tốc độ truy vấn cho Dashboard
CREATE INDEX idx_fact_ngay ON fact_ticket_sales(id_ngay);
CREATE INDEX idx_fact_suat ON fact_ticket_sales(id_suat);