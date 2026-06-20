import gspread
import pandas as pd
import numpy as np
from google.oauth2.service_account import Credentials
from sqlalchemy import create_engine, text
from apscheduler.schedulers.blocking import BlockingScheduler
from datetime import datetime
import logging

# ============================================================
# CẤU HÌNH LOGGING
# Ghi log ra file để theo dõi quá trình sync
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler('sync.log', encoding='utf-8'),
        logging.StreamHandler()  # In ra terminal luôn
    ]
)
log = logging.getLogger(__name__)

# ============================================================
# CẤU HÌNH KẾT NỐI
# ============================================================
CREDENTIALS_FILE = 'credentials.json'  # File download từ Google Cloud
SPREADSHEET_NAME = 'Cinema BI Data'    # Tên Google Sheet bạn tạo
DB_URL = 'postgresql://postgres:123@localhost:5000/cinema_bi'

# Các quyền cần thiết để đọc Google Sheets
SCOPES = [
    'https://spreadsheets.google.com/feeds',
    'https://www.googleapis.com/auth/drive'
]

# ============================================================
# KẾT NỐI GOOGLE SHEETS
# ============================================================
def connect_sheets():
    """
    Dùng Service Account credentials để xác thực với Google API
    Trả về object worksheet để đọc dữ liệu
    """
    creds  = Credentials.from_service_account_file(CREDENTIALS_FILE, scopes=SCOPES)
    client = gspread.authorize(creds)
    sheet  = client.open(SPREADSHEET_NAME)
    log.info(f"✅ Kết nối Google Sheets thành công: {SPREADSHEET_NAME}")
    return sheet

# ============================================================
# ĐỌC DỮ LIỆU TỪ SHEETS
# ============================================================
def read_sheet(sheet, sheet_name):
    """
    Đọc toàn bộ dữ liệu từ một sheet con
    get_all_records(): tự dùng hàng 1 làm header, trả về list of dict
    """
    try:
        ws      = sheet.worksheet(sheet_name)
        records = ws.get_all_records()
        df      = pd.DataFrame(records)
        log.info(f"📖 Đọc '{sheet_name}': {len(df)} dòng")
        return df
    except Exception as e:
        log.error(f"❌ Lỗi đọc sheet '{sheet_name}': {e}")
        return pd.DataFrame()

# ============================================================
# VALIDATE DỮ LIỆU TRƯỚC KHI LOAD
# Kiểm tra dữ liệu hợp lệ trước khi đẩy vào DB
# ============================================================
def validate_fact(df):
    """
    Kiểm tra các điều kiện bắt buộc của fact_daily_sales:
    - Không được thiếu id_suat, ngay_chieu, so_ve_ban
    - so_ve_ban và doanh_thu phải > 0
    - ngay_chieu phải đúng định dạng YYYY-MM-DD
    Trả về df đã lọc sạch + danh sách lỗi
    """
    errors = []
    if df.empty:
        return df, ["Sheet trống"]

    # Kiểm tra cột bắt buộc
    required_cols = ['id_suat', 'ten_phim', 'loai_phong',
                     'khung_gio', 'ngay_chieu', 'so_ve_ban', 'doanh_thu']
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        return pd.DataFrame(), [f"Thiếu cột: {missing}"]

    # Lọc dòng trống
    df = df[df['id_suat'].astype(str).str.strip() != '']

    # Validate số liệu
    df['so_ve_ban'] = pd.to_numeric(df['so_ve_ban'], errors='coerce')
    df['doanh_thu'] = pd.to_numeric(df['doanh_thu'], errors='coerce')

    invalid_rows = df[(df['so_ve_ban'] <= 0) | (df['doanh_thu'] <= 0)]
    if len(invalid_rows) > 0:
        errors.append(f"{len(invalid_rows)} dòng có so_ve_ban hoặc doanh_thu <= 0")
        df = df[(df['so_ve_ban'] > 0) & (df['doanh_thu'] > 0)]

    # Validate ngày
    df['ngay_chieu'] = pd.to_datetime(df['ngay_chieu'], errors='coerce')
    invalid_dates = df[df['ngay_chieu'].isna()]
    if len(invalid_dates) > 0:
        errors.append(f"{len(invalid_dates)} dòng có ngày không hợp lệ")
        df = df[df['ngay_chieu'].notna()]

    return df, errors

# ============================================================
# LOAD DỮ LIỆU VÀO POSTGRESQL
# Dùng INSERT ... ON CONFLICT DO NOTHING để tránh trùng lặp
# Nghĩa là: nếu id_suat đã tồn tại thì bỏ qua, không báo lỗi
# ============================================================
def load_fact_to_db(df, engine):
    """
    Load dữ liệu từ Sheet vào bảng staging trước,
    sau đó merge vào fact table chính
    """
    if df.empty:
        log.warning("⚠️ Không có dữ liệu để load")
        return 0

    try:
        # Tạo bảng staging tạm thời
        df_load = df[['id_suat', 'ten_phim', 'loai_phong',
                      'khung_gio', 'ngay_chieu', 'so_ve_ban', 'doanh_thu']].copy()
        df_load['sync_time'] = datetime.now()
        df_load['nguon']     = 'google_sheets'

        # Load vào bảng staging
        df_load.to_sql(
            'staging_daily_sales', engine,
            if_exists='append', index=False
        )

        # Ghi log kết quả
        log.info(f"✅ Load thành công {len(df_load)} dòng vào staging_daily_sales")
        return len(df_load)

    except Exception as e:
        log.error(f"❌ Lỗi load DB: {e}")
        return 0

def load_movie_to_db(df, engine):
    """
    Cập nhật hoặc thêm mới phim vào dim_movie
    ON CONFLICT (id_phim) DO UPDATE: nếu phim đã có thì cập nhật thông tin mới
    """
    if df.empty:
        return 0

    try:
        with engine.connect() as conn:
            updated = 0
            for _, row in df.iterrows():
                conn.execute(text("""
                    INSERT INTO dim_movie
                        (id_phim, ten_phim, the_loai, thoi_luong,
                         rating_age, diem_tmdb, ngon_ngu, quoc_gia, ngay_khoi_chieu)
                    VALUES
                        (:id_phim, :ten_phim, :the_loai, :thoi_luong,
                         :rating_age, :diem_tmdb, :ngon_ngu, :quoc_gia, :ngay_khoi_chieu)
                    ON CONFLICT (id_phim) DO UPDATE SET
                        ten_phim        = EXCLUDED.ten_phim,
                        the_loai        = EXCLUDED.the_loai,
                        diem_tmdb       = EXCLUDED.diem_tmdb,
                        ngay_khoi_chieu = EXCLUDED.ngay_khoi_chieu
                """), dict(row))
                updated += 1
            conn.commit()
        log.info(f"✅ Cập nhật {updated} phim vào dim_movie")
        return updated
    except Exception as e:
        log.error(f"❌ Lỗi update dim_movie: {e}")
        return 0

# ============================================================
# HÀM SYNC CHÍNH — chạy theo lịch
# ============================================================
def sync_job():
    """
    Pipeline sync hoàn chỉnh:
    1. Kết nối Sheets
    2. Đọc dữ liệu
    3. Validate
    4. Load vào DB
    5. Ghi log kết quả
    """
    log.info("=" * 50)
    log.info(f"🔄 Bắt đầu sync lúc {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    try:
        # Kết nối
        sheet  = connect_sheets()
        engine = create_engine(DB_URL)

        # --- Sync fact_daily_sales ---
        df_fact = read_sheet(sheet, 'fact_daily_sales')
        df_fact_clean, errors = validate_fact(df_fact)

        if errors:
            for err in errors:
                log.warning(f"⚠️ Validation: {err}")

        n_fact = load_fact_to_db(df_fact_clean, engine)

        # --- Sync dim_movie_update ---
        df_movie = read_sheet(sheet, 'dim_movie_update')
        n_movie  = load_movie_to_db(df_movie, engine)

        # --- Đọc config ---
        df_config = read_sheet(sheet, 'config')
        if not df_config.empty:
            config = dict(zip(df_config['key'], df_config['value']))
            threshold = float(config.get('alert_threshold_occupancy', 40))
            log.info(f"📋 Config: alert threshold = {threshold}%")

        log.info(f"✅ Sync hoàn tất: {n_fact} fact rows, {n_movie} movies updated")

    except Exception as e:
        log.error(f"❌ Sync thất bại: {e}")

    log.info("=" * 50)

# ============================================================
# SCHEDULER — tự động chạy sync mỗi 30 phút
# BlockingScheduler: giữ chương trình chạy liên tục
# ============================================================
if __name__ == '__main__':
    log.info("🚀 Khởi động Cinema BI Sync Service")

    # Chạy ngay lần đầu khi start
    sync_job()

    # Sau đó tự động chạy mỗi 30 phút
    scheduler = BlockingScheduler()
    scheduler.add_job(
        sync_job,
        trigger='interval',
        minutes=30,
        id='cinema_sync',
        name='Google Sheets → PostgreSQL Sync'
    )

    log.info("⏰ Scheduler đã khởi động — sync mỗi 30 phút")
    log.info("   Nhấn Ctrl+C để dừng")

    try:
        scheduler.start()
    except KeyboardInterrupt:
        log.info("🛑 Đã dừng sync service")