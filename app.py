import numpy as np
import pandas as pd
import streamlit as st

from assets.components import (
    inject_global_css,
    render_hero_header,
    render_js_affordability_widget,
    render_js_all_ages_guide,
    render_js_city_explorer,
    render_kpi_cards,
)
from housing_engine import (
    FEATURE_COLUMNS,
    compute_eda_tables,
    compute_outlier_summary,
    load_and_clean_data,
    plot_actual_vs_predicted,
    plot_city_median_price,
    plot_correlation_heatmap,
    plot_dom_by_condition,
    plot_feature_importance,
    plot_model_error_comparison,
    plot_monthly_trend,
    plot_price_distribution,
    plot_property_type_boxplot,
    plot_residual_comparison,
    plot_sqft_vs_price,
    train_and_evaluate_models,
)

st.set_page_config(
    page_title="Phân Tích & Dự Đoán Giá Nhà",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def get_cleaned_dataset():
    raw_df, data, analysis_data = load_and_clean_data()
    outlier_summary = compute_outlier_summary(data)
    return raw_df, data, analysis_data, outlier_summary


@st.cache_resource
def get_trained_models(analysis_data: pd.DataFrame):
    return train_and_evaluate_models(analysis_data)


raw_df, data, analysis_data, outlier_summary = get_cleaned_dataset()
eval_results = get_trained_models(analysis_data)
full_eda = compute_eda_tables(data, analysis_data)

with st.sidebar:
    st.markdown("## ⚙️ Tùy chỉnh giao diện")
    font_choice = st.radio(
        "Cỡ chữ (phù hợp mọi lứa tuổi)",
        options=["Tiêu chuẩn (16px)", "Lớn (18px)", "Rất lớn (20px)"],
        index=0,
    )
    font_map = {
        "Tiêu chuẩn (16px)": 16,
        "Lớn (18px)": 18,
        "Rất lớn (20px)": 20,
    }
    font_size_px = font_map[font_choice]

    st.markdown("---")
    st.markdown("## 🔎 Bộ lọc khám phá thị trường")
    st.caption("Áp dụng cho phần Tổng quan, Biểu đồ EDA và Bảng dữ liệu.")

    all_cities = sorted(analysis_data["City"].dropna().unique().tolist())
    selected_cities = st.multiselect("Thành phố", options=all_cities, default=all_cities)

    all_types = sorted(analysis_data["PropertyType"].dropna().unique().tolist())
    selected_types = st.multiselect("Loại bất động sản", options=all_types, default=all_types)

    all_conditions = ["Excellent", "Good", "Fair", "Poor"]
    selected_conditions = st.multiselect("Tình trạng nhà", options=all_conditions, default=all_conditions)

    all_years = sorted(analysis_data["ListingYear"].unique().tolist())
    selected_years = st.multiselect("Năm đăng tin", options=all_years, default=all_years)

    sqft_min = int(analysis_data["SqFt"].min())
    sqft_max = int(analysis_data["SqFt"].max())
    selected_sqft = st.slider(
        "Khoảng diện tích (SqFt)",
        min_value=sqft_min,
        max_value=sqft_max,
        value=(sqft_min, sqft_max),
    )

inject_global_css(font_size_px=font_size_px)
render_hero_header(total_rows=len(data), hgb_r2=eval_results["hgb_r2"])

mask = (
    analysis_data["City"].isin(selected_cities)
    & analysis_data["PropertyType"].isin(selected_types)
    & analysis_data["Condition"].isin(selected_conditions)
    & analysis_data["ListingYear"].isin(selected_years)
    & analysis_data["SqFt"].between(selected_sqft[0], selected_sqft[1])
)
filtered_analysis = analysis_data.loc[mask].copy()
filtered_data = data.loc[mask].copy()

render_kpi_cards(
    filtered_df=filtered_data,
    r2_score_val=eval_results["hgb_r2"],
    mae_reduction_pct=eval_results["mae_reduction_pct"],
)

NAV_OPTIONS = [
    "🏠 Tổng quan thị trường",
    "📊 Biểu đồ & Xu hướng EDA",
    "🤖 Dự đoán giá nhà (AI)",
    "📈 So sánh mô hình AI",
    "🧹 Dữ liệu & Ngoại lệ (IQR)",
]

active_tab = st.pills(
    "Điều hướng chức năng",
    options=NAV_OPTIONS,
    default=NAV_OPTIONS[0],
    selection_mode="single",
    required=True,
    label_visibility="collapsed",
    width="stretch",
    wrap=True,
    key="main_nav_pills",
)

if active_tab == NAV_OPTIONS[0]:
    render_js_city_explorer(
        city_summary=full_eda["city_summary"],
        total_listings=len(data),
        font_size_px=font_size_px,
    )

    if filtered_data.empty:
        st.warning("Không có tin đăng nào khớp với bộ lọc hiện tại ở thanh bên. Vui lòng mở rộng điều kiện lọc.")
    else:
        eda_tables = compute_eda_tables(filtered_data, filtered_analysis)

        col_a, col_b = st.columns([1.1, 1.0])
        with col_a:
            st.markdown(
                """
                <div class="section-card">
                    <div class="section-heading">📋 Chỉ số thị trường tổng hợp</div>
                    <p class="section-desc">Các thước đo chính tính trên tập dữ liệu đang được lọc.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            overview_display = eda_tables["market_overview"].copy()
            overview_display["Value"] = [
                f"${val:,.2f}" if "USD" in metric else f"{val:,.2f}"
                for metric, val in zip(overview_display["Metric"], overview_display["Value"])
            ]
            st.dataframe(overview_display, width="stretch", hide_index=True)

        with col_b:
            st.markdown(
                """
                <div class="section-card">
                    <div class="section-heading">🏘️ Tóm tắt theo Thành phố</div>
                    <p class="section-desc">Sắp xếp từ thành phố có giá niêm yết trung vị cao nhất.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.dataframe(
                eda_tables["city_summary"].style.format({
                    "AveragePrice": "${:,.0f}",
                    "MedianPrice": "${:,.0f}",
                    "MedianPricePerSqFt": "${:,.2f}",
                    "MedianDaysOnMarket": "{:,.1f}",
                    "AverageSqFt": "{:,.0f}",
                }),
                width="stretch",
            )

        col_c, col_d = st.columns(2)
        with col_c:
            st.markdown("#### 🔝 Top 5 khu vực giá trung vị cao nhất")
            st.dataframe(
                eda_tables["neighborhood_summary"].head(5).style.format({
                    "MedianPrice": "${:,.0f}",
                    "MedianPricePerSqFt": "${:,.2f}",
                    "MedianDaysOnMarket": "{:,.1f}",
                }),
                width="stretch",
            )
        with col_d:
            st.markdown("#### 🔽 Top 5 khu vực giá trung vị thấp nhất")
            st.dataframe(
                eda_tables["neighborhood_summary"].tail(5).style.format({
                    "MedianPrice": "${:,.0f}",
                    "MedianPricePerSqFt": "${:,.2f}",
                    "MedianDaysOnMarket": "{:,.1f}",
                }),
                width="stretch",
            )

    render_js_all_ages_guide(font_size_px=font_size_px)

elif active_tab == NAV_OPTIONS[1]:
    if filtered_data.empty:
        st.warning("Không có dữ liệu phù hợp với bộ lọc để vẽ biểu đồ. Hãy chọn thêm tiêu chí ở thanh bên trái.")
    else:
        eda_tables = compute_eda_tables(filtered_data, filtered_analysis)

        st.markdown(
            """
            <div class="section-card">
                <div class="section-heading">📊 Hệ thống biểu đồ phân tích từ housing_market.ipynb</div>
                <p class="section-desc">
                    Toàn bộ biểu đồ được dựng trực tiếp theo quy trình phân tích trong notebook và tự động cập nhật theo bộ lọc bạn chọn.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        r1_c1, r1_c2 = st.columns(2)
        with r1_c1:
            st.pyplot(plot_city_median_price(eda_tables["city_summary"]), width="stretch")
        with r1_c2:
            st.pyplot(plot_monthly_trend(eda_tables["monthly_summary"]), width="stretch")

        r2_c1, r2_c2 = st.columns(2)
        with r2_c1:
            st.pyplot(plot_price_distribution(filtered_data), width="stretch")
        with r2_c2:
            st.pyplot(plot_property_type_boxplot(filtered_data), width="stretch")

        r3_c1, r3_c2 = st.columns(2)
        with r3_c1:
            st.pyplot(plot_sqft_vs_price(filtered_data), width="stretch")
        with r3_c2:
            st.pyplot(plot_dom_by_condition(filtered_data), width="stretch")

        st.markdown("#### 🔗 Ma trận tương quan và thống kê theo năm / loại nhà")
        r4_c1, r4_c2 = st.columns([1.25, 1.0])
        with r4_c1:
            st.pyplot(plot_correlation_heatmap(eda_tables["correlation_matrix"]), width="stretch")
        with r4_c2:
            corr_price = (
                eda_tables["correlation_matrix"]["ListPrice"]
                .sort_values(ascending=False)
                .to_frame("Tương quan với ListPrice")
            )
            st.dataframe(corr_price.style.format("{:.3f}"), width="stretch")
            st.markdown("**Tổng hợp theo năm đăng tin**")
            st.dataframe(
                eda_tables["annual_summary"].style.format({
                    "AveragePrice": "${:,.0f}",
                    "MedianPrice": "${:,.0f}",
                    "MedianDaysOnMarket": "{:,.1f}",
                }),
                width="stretch",
            )

elif active_tab == NAV_OPTIONS[2]:
    st.markdown(
        """
        <div class="section-card">
            <div class="section-heading">🤖 Công cụ ước tính giá nhà thông minh</div>
            <p class="section-desc">
                Chọn thông số căn nhà bên dưới để nhận kết quả dự đoán tức thì từ mô hình chính
                <b>HistGradientBoostingRegressor</b> và đối chiếu với mô hình cơ sở <b>LinearRegression</b>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    city_neighborhood_map = (
        data.groupby("City")["Neighborhood"]
        .unique()
        .apply(lambda arr: sorted(arr.tolist()))
        .to_dict()
    )

    c_left, c_mid, c_right = st.columns(3)
    with c_left:
        in_city = st.selectbox("1. Thành phố (City)", options=sorted(city_neighborhood_map.keys()), index=0)
        in_neighborhood = st.selectbox("2. Khu vực (Neighborhood)", options=city_neighborhood_map[in_city])
        in_property_type = st.selectbox(
            "3. Loại bất động sản (PropertyType)",
            options=["Single Family", "Condo", "Townhouse", "Multi-Family"],
        )
        in_condition = st.selectbox(
            "4. Tình trạng nhà (Condition)",
            options=["Excellent", "Good", "Fair", "Poor"],
            index=1,
        )

    with c_mid:
        in_sqft = st.slider("5. Diện tích sử dụng (SqFt)", min_value=400, max_value=4000, value=1650, step=10)
        default_lot = 0 if in_property_type == "Condo" else 4000
        in_lot_size = st.number_input(
            "6. Diện tích đất (LotSize_sqft)",
            min_value=0,
            max_value=15000,
            value=default_lot,
            step=100,
            help="Với căn hộ Condo, dữ liệu thường ghi nhận diện tích đất bằng 0.",
        )
        in_bedrooms = st.slider("7. Số phòng ngủ (Bedrooms)", min_value=1, max_value=6, value=3)
        in_bathrooms = st.select_slider(
            "8. Số phòng tắm (Bathrooms)",
            options=[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0],
            value=2.0,
        )

    with c_right:
        in_age = st.slider("9. Tuổi căn nhà (Age_years)", min_value=1, max_value=105, value=15)
        in_garage = st.slider("10. Số chỗ đậu xe (GarageSpaces)", min_value=0, max_value=3, value=1)
        in_year = st.selectbox("11. Năm đăng tin (ListingYear)", options=[2022, 2023, 2024], index=2)
        in_month = st.slider("12. Tháng đăng tin (ListingMonth)", min_value=1, max_value=12, value=6)

    if in_property_type == "Condo" and in_lot_size > 0:
        st.markdown(
            '<div class="friendly-tip">💡 <b>Gợi ý dữ liệu:</b> Trong bộ dữ liệu huấn luyện, hầu hết căn hộ <b>Condo</b> có <code>LotSize_sqft = 0</code>. Bạn có thể đặt về 0 để sát với mặt bằng chung của loại hình Condo.</div>',
            unsafe_allow_html=True,
        )

    input_row = pd.DataFrame([{
        "Bedrooms": in_bedrooms,
        "Bathrooms": float(in_bathrooms),
        "SqFt": in_sqft,
        "LotSize_sqft": float(in_lot_size),
        "Age_years": in_age,
        "GarageSpaces": in_garage,
        "ListingYear": in_year,
        "ListingMonth": in_month,
        "City": in_city,
        "Neighborhood": in_neighborhood,
        "PropertyType": in_property_type,
        "Condition": in_condition,
    }])[FEATURE_COLUMNS]

    for col in ["City", "Neighborhood", "PropertyType", "Condition"]:
        input_row[col] = input_row[col].astype("string")

    pred_hgb = float(eval_results["hgb_model"].predict(input_row)[0])
    pred_base = float(eval_results["baseline_model"].predict(input_row)[0])
    est_ppsf = pred_hgb / max(in_sqft, 1)

    neigh_rows = data.loc[(data["City"] == in_city) & (data["Neighborhood"] == in_neighborhood)]
    neigh_median = float(neigh_rows["ListPrice"].median()) if not neigh_rows.empty else float(data["ListPrice"].median())

    st.markdown(
        f"""
        <div class="pred-grid">
            <div class="pred-card-main">
                <span class="pred-tag">Mô hình chính • HistGradientBoostingRegressor</span>
                <div class="pred-amount">${pred_hgb:,.0f} USD</div>
                <div class="pred-sub">Đơn giá ước tính: <b>${est_ppsf:,.2f} USD / SqFt</b> • R² mô hình: {eval_results['hgb_r2']:.4f}</div>
            </div>
            <div class="pred-card-secondary">
                <span class="pred-tag">Mô hình cơ sở (Baseline) • LinearRegression</span>
                <div class="pred-amount">${pred_base:,.0f} USD</div>
                <div class="pred-sub">Trung vị khu vực {in_neighborhood} ({in_city}): <b>${neigh_median:,.0f} USD</b></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_js_affordability_widget(
        predicted_hgb=pred_hgb,
        predicted_base=pred_base,
        price_min=float(data["ListPrice"].min()),
        price_q1=float(data["ListPrice"].quantile(0.25)),
        price_median=float(data["ListPrice"].median()),
        price_q3=float(data["ListPrice"].quantile(0.75)),
        price_max=float(data["ListPrice"].max()),
        font_size_px=font_size_px,
    )

elif active_tab == NAV_OPTIONS[3]:
    st.markdown(
        """
        <div class="section-card">
            <div class="section-heading">📈 Đối chiếu Mô hình cơ sở (LinearRegression) và Mô hình chính (HistGradientBoostingRegressor)</div>
            <p class="section-desc">
                Cả hai mô hình được huấn luyện trên cùng tập train/test (80/20, <code>random_state=42</code>) và đánh giá lại bằng 5-fold Cross-Validation.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m_col1, m_col2, m_col3 = st.columns(3)
    m_col1.metric(
        "Giảm sai số MAE (Test)",
        f"${eval_results['hgb_mae']:,.0f}",
        f"-{eval_results['mae_reduction_pct']:.2f}% so với Baseline",
    )
    m_col2.metric(
        "Giảm sai số RMSE (Test)",
        f"${eval_results['hgb_rmse']:,.0f}",
        f"-{eval_results['rmse_reduction_pct']:.2f}% so với Baseline",
    )
    m_col3.metric(
        "Độ chính xác Test R²",
        f"{eval_results['hgb_r2']:.4f}",
        f"+{eval_results['r2_gain']:.4f} so với Baseline",
    )

    tbl_col1, tbl_col2 = st.columns(2)
    with tbl_col1:
        st.markdown("#### 📊 Kết quả trên tập Train / Test (80/20)")
        st.dataframe(
            eval_results["model_comparison"].style.format({
                "Train_R2": "{:.4f}",
                "Test_MAE": "${:,.2f}",
                "Test_RMSE": "${:,.2f}",
                "Test_R2": "{:.4f}",
                "TrainTime_s": "{:.4f}",
            }),
            width="stretch",
            hide_index=True,
        )
    with tbl_col2:
        st.markdown("#### 🔁 Kết quả kiểm chứng 5-Fold Cross-Validation")
        st.dataframe(
            eval_results["cv_comparison"].style.format({
                "CV_MAE": "${:,.2f}",
                "CV_RMSE": "${:,.2f}",
                "CV_R2": "{:.4f}",
            }),
            width="stretch",
            hide_index=True,
        )

    st.pyplot(plot_actual_vs_predicted(eval_results), width="stretch")

    c_chart1, c_chart2 = st.columns(2)
    with c_chart1:
        st.pyplot(plot_model_error_comparison(eval_results), width="stretch")
    with c_chart2:
        st.pyplot(plot_residual_comparison(eval_results), width="stretch")

    fi_col1, fi_col2 = st.columns([1.25, 1.0])
    with fi_col1:
        st.pyplot(plot_feature_importance(eval_results["feature_importance"]), width="stretch")
    with fi_col2:
        st.markdown("#### 🏆 Bảng mức độ quan trọng đặc trưng")
        st.dataframe(
            eval_results["feature_importance"].style.format({"Importance": "{:.4f}"}),
            width="stretch",
            hide_index=True,
        )

    st.markdown("#### 🔍 So sánh 15 mẫu dự đoán đầu tiên trên tập kiểm tra (USD)")
    st.dataframe(
        eval_results["prediction_comparison"].head(15).style.format("${:,.0f}"),
        width="stretch",
        hide_index=True,
    )

elif active_tab == NAV_OPTIONS[4]:
    st.markdown(
        """
        <div class="section-card">
            <div class="section-heading">🧹 Kiểm tra chất lượng dữ liệu & Giá trị ngoại lệ (IQR)</div>
            <p class="section-desc">
                Giữ nguyên giá trị hợp lệ (như <code>LotSize_sqft = 0</code> ở Condo), xử lý lỗi <code>LotSize_sqft = 0</code> ở Single Family mã <b>L01484</b> thành <code>NaN</code>,
                và đánh dấu ngoại lệ theo quy tắc IQR để phân tích thận trọng.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_iqr, col_cross = st.columns([1.3, 1.0])
    with col_iqr:
        st.markdown("#### 📐 Thống kê ngoại lệ theo IQR")
        st.dataframe(
            outlier_summary.style.format({
                "Q1": "{:,.2f}",
                "Q3": "{:,.2f}",
                "IQR": "{:,.2f}",
                "LowerBound": "{:,.2f}",
                "UpperBound": "{:,.2f}",
                "OutlierPercent": "{:.2f}%",
            }),
            width="stretch",
            hide_index=True,
        )
    with col_cross:
        st.markdown("#### 🧩 Phân bố Loại nhà × Tình trạng")
        st.dataframe(full_eda["condition_crosstab"], width="stretch")
        st.markdown("#### 🔎 Bản ghi L01484 đã chuyển LotSize_sqft sang NaN")
        st.dataframe(
            data.loc[data["ListingID"] == "L01484", ["ListingID", "City", "PropertyType", "SqFt", "LotSize_sqft", "ListPrice"]],
            width="stretch",
            hide_index=True,
            column_config={
                "ListPrice": st.column_config.NumberColumn("ListPrice (USD)", format="$%,.0f"),
            },
        )

    st.markdown(f"#### 📄 Dữ liệu đã làm sạch ({len(filtered_analysis):,} dòng đang hiển thị)")
    st.dataframe(
        filtered_analysis.head(100),
        width="stretch",
        hide_index=True,
        column_config={
            "ListPrice": st.column_config.NumberColumn("ListPrice (USD)", format="$%,.0f"),
            "PricePerSqFt": st.column_config.NumberColumn("PricePerSqFt (USD)", format="$%,.2f"),
        },
    )

    csv_bytes = filtered_analysis.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
    st.download_button(
        label="⬇️ Tải xuống dữ liệu đang lọc (.csv)",
        data=csv_bytes,
        file_name="housing_market_filtered.csv",
        mime="text/csv",
    )

st.markdown(
    """
    <div class="footer-box">
        Dự án Phân tích Thị trường Bất động sản & Dự đoán Giá nhà • Xây dựng với <b>Streamlit</b>, <b>HTML</b>, <b>CSS</b>, <b>JavaScript</b> & <b>scikit-learn</b> dựa trên <code>housing_market.ipynb</code>.
    </div>
    """,
    unsafe_allow_html=True,
)
