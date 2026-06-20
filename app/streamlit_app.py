import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
from sqlalchemy import create_engine
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split

# ============================================================
# CẤU HÌNH TRANG
# ============================================================
st.set_page_config(
    page_title="Cinema BI System",
    page_icon="🎬",
    layout="wide"
)

# ============================================================
# KẾT NỐI DATABASE
# ============================================================
@st.cache_resource
def get_engine():
    return create_engine('postgresql://postgres:123@localhost:5000/cinema_bi')

@st.cache_data(ttl=600)
def load_data():
    engine = get_engine()
    df_revenue = pd.read_sql("""
        SELECT
            d.nam, d.thang, d.thu,
            d.la_cuoi_tuan, d.la_le_tet,
            s.khung_gio,
            m.ten_phim, m.the_loai, m.diem_tmdb,
            r.loai_phong, r.suc_chua,
            f.tong_tien, f.so_luong, f.gia_ve,
            f.loai_ghe, f.kenh_ban
        FROM fact_ticket_sales f
        JOIN dim_date d     ON f.id_ngay  = d.id_ngay
        JOIN dim_showtime s ON f.id_suat  = s.id_suat
        JOIN dim_movie m    ON s.id_phim  = m.id_phim
        JOIN dim_room r     ON f.id_phong = r.id_phong
    """, engine)

    df_customer = pd.read_sql("""
        SELECT
            f.id_khach,
            COUNT(f.id_ve)       AS so_lan_mua,
            SUM(f.tong_tien)     AS tong_chi_tieu,
            MAX(d.ngay)          AS lan_mua_cuoi,
            AVG(f.gia_ve)        AS gia_ve_tb,
            SUM(f.so_luong)      AS tong_ve,
            c.loai_the, c.do_tuoi, c.gioi_tinh
        FROM fact_ticket_sales f
        JOIN dim_date d      ON f.id_ngay  = d.id_ngay
        JOIN dim_customer c  ON f.id_khach = c.id_khach
        WHERE f.id_khach IS NOT NULL
        GROUP BY f.id_khach, c.loai_the, c.do_tuoi, c.gioi_tinh
    """, engine)

    return df_revenue, df_customer

@st.cache_resource
def train_models(_df_revenue, _df_customer):

    # --- MODEL 1: XGBoost ---
    df = _df_revenue.copy()
    encoders = {}
    for col in ['loai_ghe', 'kenh_ban', 'khung_gio', 'loai_phong', 'the_loai']:
        le = LabelEncoder()
        df[col + '_enc'] = le.fit_transform(df[col])
        encoders[col] = le

    df['la_cuoi_tuan'] = df['la_cuoi_tuan'].astype(int)
    df['la_le_tet']    = df['la_le_tet'].astype(int)

    feature_cols = [
        'loai_ghe_enc', 'kenh_ban_enc', 'khung_gio_enc',
        'loai_phong_enc', 'suc_chua', 'the_loai_enc',
        'diem_tmdb', 'thang', 'thu', 'la_cuoi_tuan', 'la_le_tet'
    ]
    X = df[feature_cols]
    y = df['gia_ve']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    xgb_model = XGBRegressor(
        n_estimators=100, max_depth=6,
        learning_rate=0.1, random_state=42, verbosity=0
    )
    xgb_model.fit(X_train, y_train)

    # --- MODEL 2: K-Means ---
    df_c = _df_customer.copy()
    ngay_ref = pd.to_datetime('2025-01-01')
    df_c['lan_mua_cuoi'] = pd.to_datetime(df_c['lan_mua_cuoi'])
    df_c['recency'] = (ngay_ref - df_c['lan_mua_cuoi']).dt.days

    for col in ['loai_the', 'do_tuoi', 'gioi_tinh']:
        le2 = LabelEncoder()
        df_c[col + '_enc'] = le2.fit_transform(df_c[col])

    cluster_features = [
        'recency', 'so_lan_mua', 'tong_chi_tieu',
        'gia_ve_tb', 'tong_ve', 'loai_the_enc', 'do_tuoi_enc'
    ]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_c[cluster_features])

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    df_c['cluster'] = kmeans.fit_predict(X_scaled)

    cluster_names = {
        0: 'Không hoạt động',
        1: 'VIP / Trung thành',
        2: 'Thường xuyên',
        3: 'Thỉnh thoảng'
    }
    df_c['cluster_name'] = df_c['cluster'].map(cluster_names)

    return xgb_model, encoders, df_c

# ============================================================
# LOAD DATA
# ============================================================
with st.spinner("Đang tải dữ liệu và khởi tạo models..."):
    df_revenue, df_customer = load_data()
    xgb_model, encoders, df_clustered = train_models(df_revenue, df_customer)

# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.title("🎬 Cinema BI System")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Chọn trang:",
    ["📊 Tổng quan KPI",
     "🔮 Dự đoán giá vé",
     "👥 Phân khúc khách hàng",
     "📈 Dự báo doanh thu",
     "🚨 Phát hiện bất thường"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Bộ lọc toàn cục**")
nam_filter   = st.sidebar.multiselect("Năm", [2023, 2024], default=[2023, 2024])
thang_filter = st.sidebar.slider("Tháng", 1, 12, (1, 12))

df_filtered = df_revenue[
    (df_revenue['nam'].isin(nam_filter)) &
    (df_revenue['thang'].between(thang_filter[0], thang_filter[1]))
]

# ============================================================
# TRANG 1 — TỔNG QUAN KPI
# ============================================================
if page == "📊 Tổng quan KPI":
    st.title("📊 Tổng quan kinh doanh")

    occupancy_pct = 69.7

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Tổng doanh thu",
                  f"{df_filtered['tong_tien'].sum()/1e9:.1f} tỷ VNĐ")
    with col2:
        st.metric("Tổng vé bán",
                  f"{df_filtered['so_luong'].sum():,}")
    with col3:
        st.metric("Tỷ lệ lấp đầy", f"{occupancy_pct}%")
    with col4:
        st.metric("Doanh thu TB/vé",
                  f"{df_filtered['gia_ve'].mean():,.0f} VNĐ")

    st.markdown("---")

    col_l, col_r = st.columns(2)
    with col_l:
        df_month = df_filtered.groupby(['nam', 'thang'])['tong_tien']\
                              .sum().reset_index()
        df_month['nam'] = df_month['nam'].astype(str)
        fig = px.line(
            df_month, x='thang', y='tong_tien', color='nam',
            title='Doanh thu theo tháng',
            labels={'tong_tien': 'Doanh thu (VNĐ)', 'thang': 'Tháng'},
            markers=True
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        df_genre = df_filtered.groupby('the_loai')['tong_tien']\
                              .sum().reset_index()
        fig2 = px.pie(
            df_genre, values='tong_tien', names='the_loai',
            title='Doanh thu theo thể loại', hole=0.4
        )
        st.plotly_chart(fig2, use_container_width=True)

    col_l2, col_r2 = st.columns(2)
    with col_l2:
        df_movie = df_filtered.groupby('ten_phim')['tong_tien']\
                              .sum().nlargest(10).reset_index()
        fig3 = px.bar(
            df_movie, x='tong_tien', y='ten_phim',
            orientation='h', title='Top 10 phim theo doanh thu',
            labels={'tong_tien': 'Doanh thu', 'ten_phim': 'Phim'}
        )
        fig3.update_layout(yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig3, use_container_width=True)

    with col_r2:
        df_khung = df_filtered.groupby('khung_gio')['tong_tien']\
                              .sum().reset_index()
        fig4 = px.bar(
            df_khung, x='khung_gio', y='tong_tien',
            title='Doanh thu theo khung giờ',
            labels={'tong_tien': 'Doanh thu', 'khung_gio': 'Khung giờ'},
            color='khung_gio',
            category_orders={'khung_gio': ['Sáng', 'Chiều', 'Tối', 'Khuya']}
        )
        st.plotly_chart(fig4, use_container_width=True)

    col_l3, col_r3 = st.columns(2)
    with col_l3:
        thu_map = {1:'T2', 2:'T3', 3:'T4', 4:'T5', 5:'T6', 6:'T7', 7:'CN'}
        df_thu = df_filtered.copy()
        df_thu['thu_name'] = df_thu['thu'].map(thu_map)
        df_thu = df_thu.groupby('thu_name')['tong_tien'].sum().reset_index()
        fig5 = px.bar(
            df_thu, x='thu_name', y='tong_tien',
            title='Doanh thu theo thứ trong tuần',
            labels={'tong_tien': 'Doanh thu', 'thu_name': 'Thứ'},
            color='thu_name',
            category_orders={'thu_name': ['T2','T3','T4','T5','T6','T7','CN']}
        )
        st.plotly_chart(fig5, use_container_width=True)

    with col_r3:
        df_phong = df_filtered.groupby('loai_phong')['tong_tien']\
                              .sum().reset_index()
        fig6 = px.bar(
            df_phong, x='loai_phong', y='tong_tien',
            title='Doanh thu theo loại phòng',
            labels={'tong_tien': 'Doanh thu', 'loai_phong': 'Loại phòng'},
            color='loai_phong'
        )
        st.plotly_chart(fig6, use_container_width=True)

# ============================================================
# TRANG 2 — DỰ ĐOÁN GIÁ VÉ
# ============================================================
elif page == "🔮 Dự đoán giá vé":
    st.title("🔮 Dự đoán giá vé suất chiếu mới")
    st.markdown("Nhập thông tin suất chiếu để dự đoán giá vé phù hợp.")
    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        loai_phong = st.selectbox("Loại phòng chiếu",  ['2D', '3D', 'IMAX', '4DX'])
        khung_gio  = st.selectbox("Khung giờ chiếu",   ['Sáng', 'Chiều', 'Tối', 'Khuya'])
        the_loai   = st.selectbox("Thể loại phim",     ['Action', 'Comedy', 'Drama',
                                                         'Horror', 'Romance', 'Sci-Fi'])
        loai_ghe   = st.selectbox("Loại ghế",          ['Thường', 'VIP', 'Sweetbox'])

    with col2:
        kenh_ban   = st.selectbox("Kênh bán vé",       ['POS', 'App', 'Web'])
        diem_tmdb  = st.slider("Điểm TMDb của phim",   5.0, 9.5, 7.5, 0.1)
        thang      = st.slider("Tháng chiếu",          1, 12, 7)
        thu        = st.slider("Thứ trong tuần (2=T2, 7=CN)", 2, 7, 6)

    la_cuoi_tuan = st.checkbox("Cuối tuần (Thứ 6, 7, CN)", value=True)
    la_le_tet    = st.checkbox("Ngày lễ / Tết", value=False)

    suc_chua_map = {'2D': 120, '3D': 150, 'IMAX': 250, '4DX': 80}

    st.markdown("---")
    if st.button("🎯 Dự đoán giá vé", type="primary"):
        input_data = pd.DataFrame([{
            'loai_ghe_enc':   encoders['loai_ghe'].transform([loai_ghe])[0],
            'kenh_ban_enc':   encoders['kenh_ban'].transform([kenh_ban])[0],
            'khung_gio_enc':  encoders['khung_gio'].transform([khung_gio])[0],
            'loai_phong_enc': encoders['loai_phong'].transform([loai_phong])[0],
            'suc_chua':       suc_chua_map[loai_phong],
            'the_loai_enc':   encoders['the_loai'].transform([the_loai])[0],
            'diem_tmdb':      diem_tmdb,
            'thang':          thang,
            'thu':            thu,
            'la_cuoi_tuan':   int(la_cuoi_tuan),
            'la_le_tet':      int(la_le_tet),
        }])

        gia_du_doan = xgb_model.predict(input_data)[0]
        st.success(f"### 💰 Giá vé dự đoán: {gia_du_doan:,.0f} VNĐ")

        col_r1, col_r2 = st.columns(2)
        with col_r1:
            breakdown = {'Giá nền (2D Thường)': 90000}
            if loai_phong in ['IMAX', '4DX']:
                breakdown[f'Phụ thu {loai_phong}'] = 80000
            elif loai_phong == '3D':
                breakdown['Phụ thu 3D'] = 40000
            if loai_ghe == 'Sweetbox':
                breakdown['Phụ thu Sweetbox'] = 40000
            elif loai_ghe == 'VIP':
                breakdown['Phụ thu VIP'] = 20000
            if la_cuoi_tuan:
                breakdown['Phụ thu cuối tuần'] = 20000

            df_break = pd.DataFrame(
                list(breakdown.items()),
                columns=['Thành phần', 'Giá (VNĐ)']
            )
            fig_break = px.bar(
                df_break, x='Thành phần', y='Giá (VNĐ)',
                title='Cấu thành giá vé', color='Thành phần'
            )
            st.plotly_chart(fig_break, use_container_width=True)

        with col_r2:
            gia_tb_phong = df_revenue[df_revenue['loai_phong'] == loai_phong]['gia_ve'].mean()
            gia_tb_all   = df_revenue['gia_ve'].mean()
            df_compare = pd.DataFrame({
                'Loại': [f'TB {loai_phong}', 'TB toàn rạp', 'Dự đoán'],
                'Giá (VNĐ)': [gia_tb_phong, gia_tb_all, gia_du_doan]
            })
            fig_cmp = px.bar(
                df_compare, x='Loại', y='Giá (VNĐ)',
                title='So sánh với giá trung bình',
                color='Loại', text='Giá (VNĐ)'
            )
            fig_cmp.update_traces(texttemplate='%{text:,.0f}', textposition='outside')
            st.plotly_chart(fig_cmp, use_container_width=True)

# ============================================================
# TRANG 3 — PHÂN KHÚC KHÁCH HÀNG
# ============================================================
elif page == "👥 Phân khúc khách hàng":
    st.title("👥 Phân khúc khách hàng (RFM Clustering)")
    st.markdown("---")

    cluster_summary = df_clustered.groupby('cluster_name').agg(
        so_khach    =('id_khach',      'count'),
        recency_tb  =('recency',       'mean'),
        tan_suat_tb =('so_lan_mua',    'mean'),
        chi_tieu_tb =('tong_chi_tieu', 'mean'),
    ).round(1).reset_index()

    colors_map = {
        'VIP / Trung thành': '🟢',
        'Thường xuyên':      '🔵',
        'Thỉnh thoảng':      '🔴',
        'Không hoạt động':   '🟡'
    }
    cols = st.columns(4)
    for i, (_, row) in enumerate(cluster_summary.iterrows()):
        with cols[i]:
            icon = colors_map.get(row['cluster_name'], '⚪')
            st.metric(
                f"{icon} {row['cluster_name']}",
                f"{int(row['so_khach']):,} KH",
                f"Chi tiêu TB: {row['chi_tieu_tb']/1e6:.1f}M VNĐ"
            )

    st.markdown("---")

    col_l, col_r = st.columns(2)
    with col_l:
        fig_pie = px.pie(
            df_clustered, names='cluster_name',
            title='Cơ cấu phân khúc khách hàng', hole=0.4
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_r:
        fig_scatter = px.scatter(
            df_clustered, x='so_lan_mua', y='tong_chi_tieu',
            color='cluster_name', opacity=0.5,
            title='Frequency vs Monetary theo cluster',
            labels={
                'so_lan_mua':    'Số lần mua (Frequency)',
                'tong_chi_tieu': 'Tổng chi tiêu (Monetary)'
            }
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("### 📋 Profile chi tiết từng phân khúc")
    st.dataframe(
        cluster_summary.rename(columns={
            'cluster_name': 'Phân khúc',
            'so_khach':     'Số khách',
            'recency_tb':   'Recency TB (ngày)',
            'tan_suat_tb':  'Tần suất TB (lần)',
            'chi_tieu_tb':  'Chi tiêu TB (VNĐ)',
        }),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### 💡 Gợi ý chiến lược marketing")
    strategies = {
        "🟢 VIP / Trung thành": "Tặng vé miễn phí, ưu tiên đặt chỗ sớm, loyalty rewards đặc biệt.",
        "🔵 Thường xuyên":      "Combo ưu đãi cuối tuần, thông báo phim mới sớm qua App.",
        "🔴 Thỉnh thoảng":      "Voucher giảm giá theo dịp lễ, email marketing phim blockbuster.",
        "🟡 Không hoạt động":   "Chiến dịch win-back: ưu đãi mạnh 30–50% để kéo quay lại.",
    }
    for segment, strategy in strategies.items():
        st.info(f"**{segment}:** {strategy}")

# ============================================================
# TRANG 4 — DỰ BÁO DOANH THU
# ============================================================
elif page == "📈 Dự báo doanh thu":
    st.title("📈 Dự báo doanh thu 30 ngày tới")
    st.markdown("Sử dụng **Prophet model** (Meta) phân tích pattern lịch sử và dự báo tương lai.")
    st.markdown("---")

    forecast_path = 'ml/forecast_results.csv'

    if not os.path.exists(forecast_path):
        st.error("Chưa có file forecast. Chạy `python ml/7_forecasting.py` trước.")
    else:
        df_fc = pd.read_csv(forecast_path)
        df_fc['ds'] = pd.to_datetime(df_fc['ds'])

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Tổng doanh thu dự báo",
                      f"{df_fc['yhat'].sum()/1e9:.2f} tỷ VNĐ")
        with col2:
            st.metric("TB/ngày dự báo",
                      f"{df_fc['yhat'].mean()/1e6:.1f}M VNĐ")
        with col3:
            ngay_cao = df_fc.loc[df_fc['yhat'].idxmax()]
            st.metric("Ngày dự kiến cao nhất",
                      f"{ngay_cao['ds'].strftime('%d/%m/%Y')}",
                      f"{ngay_cao['yhat']/1e6:.0f}M VNĐ")

        st.markdown("---")

        # Chart dự báo
        fig_fc = go.Figure()

        fig_fc.add_trace(go.Scatter(
            x=pd.concat([df_fc['ds'], df_fc['ds'][::-1]]),
            y=pd.concat([df_fc['yhat_upper'], df_fc['yhat_lower'][::-1]]),
            fill='toself',
            fillcolor='rgba(0, 114, 178, 0.15)',
            line=dict(color='rgba(255,255,255,0)'),
            name='Khoảng tin cậy 95%'
        ))

        fig_fc.add_trace(go.Scatter(
            x=df_fc['ds'], y=df_fc['yhat'],
            mode='lines+markers',
            line=dict(color='royalblue', width=2),
            marker=dict(size=6),
            name='Doanh thu dự báo'
        ))

        for _, row in df_fc.iterrows():
            if row['ds'].dayofweek in [4, 5, 6]:
                fig_fc.add_vrect(
                    x0=row['ds'] - pd.Timedelta(hours=12),
                    x1=row['ds'] + pd.Timedelta(hours=12),
                    fillcolor='orange', opacity=0.1,
                    line_width=0
                )

        fig_fc.update_layout(
            title='Dự báo doanh thu 30 ngày tới (vùng cam = cuối tuần)',
            xaxis_title='Ngày',
            yaxis_title='Doanh thu dự báo (VNĐ)',
            hovermode='x unified',
            height=500
        )
        st.plotly_chart(fig_fc, use_container_width=True)

        # Bảng chi tiết
        st.markdown("### 📋 Chi tiết dự báo theo ngày")
        df_display = df_fc[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
        df_display.columns = ['Ngày', 'Dự báo (VNĐ)', 'Thấp nhất', 'Cao nhất']
        df_display['Ngày'] = df_display['Ngày'].dt.strftime('%d/%m/%Y')
        df_display['Cuối tuần'] = df_fc['ds'].dt.dayofweek.isin([4, 5, 6])\
                                             .map({True: '🟠', False: ''}).values
        for col in ['Dự báo (VNĐ)', 'Thấp nhất', 'Cao nhất']:
            df_display[col] = df_display[col].apply(lambda x: f"{x:,.0f}")
        st.dataframe(df_display, use_container_width=True, hide_index=True)

        # Model info
        st.markdown("### ℹ️ Thông tin model")
        col_i1, col_i2, col_i3 = st.columns(3)
        with col_i1:
            st.info("**Algorithm:** Facebook Prophet\n\nTime series forecasting với seasonality decomposition")
        with col_i2:
            st.info("**MAPE:** 42%\n\nDo mock data có độ nhiễu cao. Với data thực dự kiến 15–25%")
        with col_i3:
            st.info("**Features:** Weekly + Yearly seasonality, Holiday effects, Cuối tuần regressor")
elif page == "🚨 Phát hiện bất thường":
    st.title("🚨 Phát hiện suất chiếu bất thường")
    st.markdown("Sử dụng **Isolation Forest** để tự động phát hiện các suất chiếu có doanh thu/occupancy bất thường so với pattern thông thường.")
    st.markdown("---")

    anomaly_path = 'ml/anomaly_results.csv'

    if not os.path.exists(anomaly_path):
        st.error("Chưa có file kết quả. Chạy `python ml/8_anomaly_detection.py` trước.")
    else:
        df_anom = pd.read_csv(anomaly_path)
        df_anom['ngay_chieu'] = pd.to_datetime(df_anom['ngay_chieu'])

        n_total   = len(df_anom)
        n_anomaly = df_anom['is_anomaly'].sum()
        n_high    = (df_anom['loai_anomaly'] == 'Cao bất thường').sum()
        n_low     = (df_anom['loai_anomaly'] == 'Thấp bất thường').sum()

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Tổng suất chiếu", f"{n_total:,}")
        with col2:
            st.metric("Anomaly phát hiện", f"{n_anomaly:,}",
                      f"{n_anomaly/n_total*100:.1f}%")
        with col3:
            st.metric("🟢 Cao bất thường", f"{n_high:,}")
        with col4:
            st.metric("🔴 Thấp bất thường", f"{n_low:,}")

        st.markdown("---")

        col_l, col_r = st.columns(2)
        with col_l:
            fig_scatter = px.scatter(
                df_anom, x='occupancy_rate', y='doanh_thu',
                color='loai_anomaly',
                color_discrete_map={
                    'Bình thường': '#a8c8e8',
                    'Cao bất thường': '#2ecc71',
                    'Thấp bất thường': '#e74c3c'
                },
                title='Doanh thu vs Occupancy Rate',
                labels={'occupancy_rate': 'Occupancy Rate',
                       'doanh_thu': 'Doanh thu (VNĐ)'},
                opacity=0.6
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        with col_r:
            df_time = df_anom[df_anom['is_anomaly']].groupby('khung_gio').size()\
                                                      .reindex(['Sáng','Chiều','Tối','Khuya'])\
                                                      .reset_index(name='so_luong')
            fig_time = px.bar(
                df_time, x='khung_gio', y='so_luong',
                title='Phân bổ Anomaly theo khung giờ',
                labels={'khung_gio': 'Khung giờ', 'so_luong': 'Số lượng'},
                color='khung_gio'
            )
            st.plotly_chart(fig_time, use_container_width=True)

        st.markdown("### 🔍 Bộ lọc")
        col_f1, col_f2 = st.columns(2)
        with col_f1:
            loai_filter = st.multiselect(
                "Loại anomaly",
                ['Cao bất thường', 'Thấp bất thường'],
                default=['Cao bất thường', 'Thấp bất thường']
            )
        with col_f2:
            n_show = st.slider("Số dòng hiển thị", 5, 50, 15)

        st.markdown("### 📋 Danh sách suất chiếu bất thường")
        df_show = df_anom[
            df_anom['loai_anomaly'].isin(loai_filter)
        ].sort_values('anomaly_value').head(n_show)

        df_show_display = df_show[[
            'id_suat', 'ten_phim', 'the_loai', 'khung_gio', 'loai_phong',
            'ngay_chieu', 'so_ve_ban', 'doanh_thu', 'occupancy_rate', 'loai_anomaly'
        ]].copy()
        df_show_display['ngay_chieu'] = df_show_display['ngay_chieu'].dt.strftime('%d/%m/%Y')
        df_show_display['doanh_thu'] = df_show_display['doanh_thu'].apply(lambda x: f"{x:,.0f}")
        df_show_display['occupancy_rate'] = (df_show_display['occupancy_rate']*100).round(1).astype(str) + '%'
        df_show_display.columns = ['Mã suất', 'Phim', 'Thể loại', 'Khung giờ', 'Loại phòng',
                                    'Ngày chiếu', 'Vé bán', 'Doanh thu (VNĐ)', 'Occupancy', 'Phân loại']

        st.dataframe(df_show_display, use_container_width=True, hide_index=True)

        st.markdown("### 💡 Nhận định")
        st.info(
            "**Cao bất thường** thường xảy ra vào dịp lễ/Tết kết hợp phòng IMAX — "
            "gợi ý tăng số suất chiếu IMAX vào các dịp lễ tương lai để tối ưu doanh thu."
        )
        st.warning(
            "**Thấp bất thường** cần điều tra nguyên nhân cụ thể: lỗi hệ thống bán vé, "
            "phim không phù hợp khung giờ, hoặc cạnh tranh từ rạp khác."
        )