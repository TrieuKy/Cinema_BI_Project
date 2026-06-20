import pandas as pd
import numpy as np
from sqlalchemy import create_engine
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# PHẦN 1 — LẤY DỮ LIỆU DOANH THU THEO NGÀY
# Prophet yêu cầu DataFrame có đúng 2 cột:
# - ds: datetime (date)
# - y: giá trị cần dự báo (doanh thu)
# ============================================================
engine = create_engine('postgresql://postgres:123@localhost:5000/cinema_bi')

query = """
    SELECT
        d.ngay        AS ds,
        SUM(f.tong_tien) AS y
    FROM fact_ticket_sales f
    JOIN dim_date d ON f.id_ngay = d.id_ngay
    GROUP BY d.ngay
    ORDER BY d.ngay
"""

print("Đang tải dữ liệu...")
df = pd.read_sql(query, engine)
df['ds'] = pd.to_datetime(df['ds'])
print(f"Dữ liệu: {len(df)} ngày, từ {df['ds'].min().date()} đến {df['ds'].max().date()}")
print(f"Doanh thu TB/ngày: {df['y'].mean():,.0f} VNĐ")

# ============================================================
# PHẦN 2 — THÊM REGRESSORS (Yếu tố ngoại sinh)
# Prophet cho phép thêm các biến bên ngoài ảnh hưởng đến y
# Ở đây thêm: cuối tuần và ngày lễ Việt Nam
# ============================================================

# Tạo cột cuối tuần (1 = T6/T7/CN, 0 = ngày thường)
df['la_cuoi_tuan'] = df['ds'].dt.dayofweek.isin([4, 5, 6]).astype(int)

# Định nghĩa ngày lễ Việt Nam cho Prophet
# Prophet có built-in holidays nhưng không có VN → tự định nghĩa
ngay_le_vn = pd.DataFrame({
    'holiday': 'ngay_le_vn',
    'ds': pd.to_datetime([
        '2023-01-01', '2023-01-02',
        '2023-01-20', '2023-01-21', '2023-01-22', '2023-01-23',
        '2023-01-24', '2023-01-25', '2023-01-26', '2023-01-27',
        '2023-04-29', '2023-04-30', '2023-05-01', '2023-05-02',
        '2023-09-01', '2023-09-02', '2023-09-04',
        '2024-01-01',
        '2024-02-08', '2024-02-09', '2024-02-10', '2024-02-11',
        '2024-02-12', '2024-02-13', '2024-02-14', '2024-02-15',
        '2024-04-18', '2024-04-29', '2024-04-30', '2024-05-01',
        '2024-09-02', '2024-09-03',
        '2024-12-31',
        # Thêm ngày lễ 2025 để forecast tốt hơn
        '2025-01-01',
        '2025-01-28', '2025-01-29', '2025-01-30', '2025-01-31',
        '2025-02-01', '2025-02-02', '2025-02-03',
        '2025-04-30', '2025-05-01',
        '2025-09-02',
    ]),
    'lower_window': -1,  # Hiệu ứng bắt đầu 1 ngày trước lễ
    'upper_window': 1,   # Hiệu ứng kéo dài 1 ngày sau lễ
})

# ============================================================
# PHẦN 3 — KHỞI TẠO VÀ TRAIN PROPHET MODEL
# seasonality_mode='multiplicative': phù hợp khi biên độ dao động
#   tăng theo thời gian (doanh thu lễ cao hơn nhiều so với ngày thường)
# yearly_seasonality: bắt xu hướng theo năm (mùa hè, Tết...)
# weekly_seasonality: bắt xu hướng theo tuần (cuối tuần vs ngày thường)
# ============================================================
print("\nĐang train Prophet model...")

model = Prophet(
    holidays=ngay_le_vn,
    seasonality_mode='multiplicative',
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False,    # Không cần daily vì data theo ngày
    changepoint_prior_scale=0.05,  # Độ linh hoạt khi phát hiện xu hướng thay đổi
    holidays_prior_scale=10,       # Mức độ ảnh hưởng của ngày lễ
    interval_width=0.95            # Khoảng tin cậy 95%
)

# Thêm regressor cuối tuần
model.add_regressor('la_cuoi_tuan')
model.fit(df)
print("✅ Train xong!")

# ============================================================
# PHẦN 4 — TẠO FUTURE DATAFRAME VÀ DỰ BÁO
# make_future_dataframe: tạo DataFrame với các ngày trong tương lai
# periods=30: dự báo 30 ngày tới
# ============================================================
print("\nĐang dự báo 30 ngày tới...")

future = model.make_future_dataframe(periods=30)

# Thêm giá trị regressor cho future dates
future['la_cuoi_tuan'] = future['ds'].dt.dayofweek.isin([4, 5, 6]).astype(int)

forecast = model.predict(future)

# Lấy 30 ngày forecast
forecast_future = forecast[forecast['ds'] > df['ds'].max()][
    ['ds', 'yhat', 'yhat_lower', 'yhat_upper', 'trend', 'weekly', 'yearly']
].copy()

# Đảm bảo không có giá trị âm
forecast_future['yhat']       = forecast_future['yhat'].clip(lower=0)
forecast_future['yhat_lower'] = forecast_future['yhat_lower'].clip(lower=0)
forecast_future['yhat_upper'] = forecast_future['yhat_upper'].clip(lower=0)

print(f"\n{'='*50}")
print("DỰ BÁO DOANH THU 30 NGÀY TỚI")
print(f"{'='*50}")
print(f"Tổng dự báo: {forecast_future['yhat'].sum():,.0f} VNĐ")
print(f"TB/ngày:     {forecast_future['yhat'].mean():,.0f} VNĐ")
print(f"Ngày cao nhất: {forecast_future.loc[forecast_future['yhat'].idxmax(), 'ds'].date()} "
      f"({forecast_future['yhat'].max():,.0f} VNĐ)")
print(f"Ngày thấp nhất: {forecast_future.loc[forecast_future['yhat'].idxmin(), 'ds'].date()} "
      f"({forecast_future['yhat'].min():,.0f} VNĐ)")
print(f"{'='*50}")

# ============================================================
# PHẦN 5 — CROSS VALIDATION (Đánh giá model)
# Dùng dữ liệu lịch sử để giả lập dự báo và đo sai số
# initial: dùng 365 ngày đầu để train lần đầu
# period: mỗi lần cắt thêm 30 ngày
# horizon: dự báo 30 ngày tới mỗi lần
# ============================================================
print("\nĐang cross-validate (có thể mất 1-2 phút)...")
df_cv = cross_validation(
    model,
    initial='365 days',
    period='30 days',
    horizon='30 days',
    parallel=None  # Chạy single-thread, tránh lỗi multiprocessing trên Windows
)
df_metrics = performance_metrics(df_cv)
print(f"\nKết quả Cross Validation:")
print(f"MAE  (sai số tuyệt đối TB): {df_metrics['mae'].mean():,.0f} VNĐ")
print(f"MAPE (sai số % TB):         {df_metrics['mape'].mean()*100:.2f}%")
print(f"RMSE:                       {df_metrics['rmse'].mean():,.0f} VNĐ")

# ============================================================
# PHẦN 6 — BIỂU ĐỒ
# ============================================================

# Chart 1: Forecast tổng thể
fig1 = model.plot(forecast)
plt.title('Dự báo doanh thu — Prophet Model')
plt.xlabel('Ngày')
plt.ylabel('Doanh thu (VNĐ)')
plt.tight_layout()
plt.savefig('ml/forecast_overall.png', dpi=150)
plt.show()

# Chart 2: Components (trend, weekly, yearly, holidays)
# Giúp hiểu: xu hướng tổng thể, pattern tuần, pattern năm, tác động ngày lễ
fig2 = model.plot_components(forecast)
plt.tight_layout()
plt.savefig('ml/forecast_components.png', dpi=150)
plt.show()

# Chart 3: 30 ngày forecast chi tiết
plt.figure(figsize=(14, 6))
# Vùng tin cậy
plt.fill_between(
    forecast_future['ds'],
    forecast_future['yhat_lower'],
    forecast_future['yhat_upper'],
    alpha=0.3, color='steelblue', label='Khoảng tin cậy 95%'
)
# Đường dự báo
plt.plot(forecast_future['ds'], forecast_future['yhat'],
         'b-o', linewidth=2, markersize=4, label='Doanh thu dự báo')
# Highlight cuối tuần
for _, row in forecast_future.iterrows():
    if row['ds'].dayofweek in [4, 5, 6]:
        plt.axvspan(row['ds'] - pd.Timedelta(hours=12),
                    row['ds'] + pd.Timedelta(hours=12),
                    alpha=0.1, color='orange')
plt.xlabel('Ngày')
plt.ylabel('Doanh thu dự báo (VNĐ)')
plt.title('Dự báo doanh thu 30 ngày tới\n(vùng cam = cuối tuần)')
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('ml/forecast_30days.png', dpi=150)
plt.show()

# Lưu kết quả forecast ra CSV để dùng trong Streamlit
forecast_future.to_csv('ml/forecast_results.csv', index=False)
print("\n✅ Đã lưu kết quả vào ml/forecast_results.csv")
print("✅ Đã lưu 3 biểu đồ vào thư mục ml/")