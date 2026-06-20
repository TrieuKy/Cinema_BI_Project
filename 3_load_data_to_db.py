import pandas as pd
from sqlalchemy import create_engine, text
import time

engine = create_engine('postgresql://postgres:123@localhost:5000/cinema_bi')

print("Bắt đầu quy trình LOAD dữ liệu vào Data Warehouse...")
start_time = time.time()

try:
    # BƯỚC 0: Xóa dữ liệu cũ (fact trước → dimension sau)
    print("🧹 Đang xóa dữ liệu cũ...")
    with engine.connect() as conn:
        conn.execute(text("TRUNCATE TABLE fact_ticket_sales RESTART IDENTITY CASCADE"))
        conn.execute(text("TRUNCATE TABLE dim_showtime RESTART IDENTITY CASCADE"))
        conn.execute(text("TRUNCATE TABLE dim_customer RESTART IDENTITY CASCADE"))
        conn.execute(text("TRUNCATE TABLE dim_date RESTART IDENTITY CASCADE"))
        conn.execute(text("TRUNCATE TABLE dim_movie RESTART IDENTITY CASCADE"))
        conn.execute(text("TRUNCATE TABLE dim_room RESTART IDENTITY CASCADE"))
        conn.commit()
    print("✅ Đã xóa xong, bắt đầu nạp mới...")

    # BƯỚC 1: Dimension trước, Fact sau (do có foreign key)
    print("1. Đang nạp bảng dim_room...")
    pd.read_csv('dim_room.csv').to_sql('dim_room', engine, if_exists='append', index=False)

    print("2. Đang nạp bảng dim_movie...")
    pd.read_csv('dim_movie.csv').to_sql('dim_movie', engine, if_exists='append', index=False)

    print("3. Đang nạp bảng dim_date...")
    pd.read_csv('dim_date.csv').to_sql('dim_date', engine, if_exists='append', index=False)

    print("4. Đang nạp bảng dim_customer...")
    pd.read_csv('dim_customer.csv').to_sql('dim_customer', engine, if_exists='append', index=False)

    print("5. Đang nạp bảng dim_showtime...")
    pd.read_csv('dim_showtime.csv').to_sql('dim_showtime', engine, if_exists='append', index=False)

    print("6. Đang nạp bảng fact_ticket_sales (~100,000 dòng, vui lòng đợi)...")
    pd.read_csv('fact_ticket_sales.csv').to_sql(
        'fact_ticket_sales', engine,
        if_exists='append', index=False, chunksize=10000
    )

    end_time = time.time()
    print(f"\n✅ THÀNH CÔNG! Đã nạp toàn bộ dữ liệu vào PostgreSQL.")
    print(f"⏱️ Tổng thời gian thực thi: {round(end_time - start_time, 2)} giây.")

except Exception as e:
    print(f"❌ CÓ LỖI XẢY RA: {e}")