import json
from pathlib import Path

import pandas as pd
import streamlit as st

CSS_PATH = Path(__file__).parent / "styles.css"


def inject_global_css(font_size_px: int = 16) -> None:
    """Load custom blue-and-white CSS and apply accessible font scaling."""
    css_text = CSS_PATH.read_text(encoding="utf-8")
    scale_css = f"""
    html, body, .stApp {{
        font-size: {font_size_px}px !important;
    }}
    p, li, label, .stMarkdown, .stSelectbox label, .stSlider label {{
        font-size: {font_size_px}px;
    }}
    """
    st.markdown(f"<style>{css_text}\n{scale_css}</style>", unsafe_allow_html=True)


def render_hero_header(total_rows: int, hgb_r2: float) -> None:
    """Render top Blue & White hero banner."""
    html = f"""
    <div class="hero-banner">
        <div class="hero-badge-row">
            <span class="hero-badge">🏠 {total_rows:,} Tin đăng thực tế</span>
            <span class="hero-badge">📍 5 Thành phố • 17 Khu vực</span>
            <span class="hero-badge">🤖 HistGradientBoosting R² = {hgb_r2:.4f}</span>
            <span class="hero-badge">💙 Giao diện Xanh Dương & Trắng thân thiện mọi lứa tuổi</span>
        </div>
        <h1 class="hero-title">Phân Tích Thị Trường Bất Động Sản & Dự Đoán Giá Nhà</h1>
        <p class="hero-subtitle">
            Khám phá xu hướng giá nhà theo khu vực, diện tích, loại hình bất động sản và ước tính giá niêm yết
            bằng mô hình học máy <b>HistGradientBoostingRegressor</b> đối chiếu với mô hình cơ sở <b>LinearRegression</b>.
        </p>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_kpi_cards(filtered_df: pd.DataFrame, r2_score_val: float, mae_reduction_pct: float) -> None:
    """Render crisp HTML/CSS KPI tiles."""
    count_val = len(filtered_df)
    median_price = f"${filtered_df['ListPrice'].median():,.0f}" if count_val else "—"
    mean_ppsf = f"${filtered_df['PricePerSqFt'].mean():,.2f}" if count_val else "—"
    median_dom = f"{filtered_df['DaysOnMarket'].median():,.0f} ngày" if count_val else "—"

    html = f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-label">Số tin đăng đang xem</div>
            <div class="kpi-value">{count_val:,}</div>
            <div class="kpi-note">Đã làm sạch & kiểm tra logic</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Giá niêm yết trung vị (USD)</div>
            <div class="kpi-value">{median_price}</div>
            <div class="kpi-note">Đơn vị tiền tệ: USD</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Đơn giá TB (USD / SqFt)</div>
            <div class="kpi-value">{mean_ppsf}</div>
            <div class="kpi-note">USD trên mỗi square foot</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-label">Thời gian bán trung vị</div>
            <div class="kpi-value">{median_dom}</div>
            <div class="kpi-note">AI R² = {r2_score_val:.4f} (Giảm {mae_reduction_pct:.1f}% MAE)</div>
        </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_js_city_explorer(city_summary: pd.DataFrame, total_listings: int, font_size_px: int = 16) -> None:
    """Interactive HTML + CSS + JavaScript city explorer with animated counters and progress bars."""
    city_records = []
    max_median = float(city_summary["MedianPrice"].max())
    for city, row in city_summary.iterrows():
        city_records.append({
            "city": str(city),
            "listings": int(row["Listings"]),
            "medianPrice": round(float(row["MedianPrice"])),
            "avgPrice": round(float(row["AveragePrice"])),
            "ppsf": round(float(row["MedianPricePerSqFt"]), 1),
            "dom": round(float(row["MedianDaysOnMarket"]), 1),
            "sqft": round(float(row["AverageSqFt"])),
            "pctOfMax": round(float(row["MedianPrice"]) / max_median * 100, 1),
        })

    records_json = json.dumps(city_records, ensure_ascii=False)
    html = f"""
    <!DOCTYPE html>
    <html lang="vi">
    <head>
    <meta charset="UTF-8" />
    <style>
        * {{ box-sizing: border-box; font-family: 'Segoe UI', Roboto, sans-serif; }}
        body {{
            margin: 0;
            padding: 4px;
            background: transparent;
            color: #0F2942;
            font-size: {font_size_px}px;
        }}
        .explorer-wrap {{
            background: #FFFFFF;
            border: 1.5px solid #CFE2FA;
            border-radius: 18px;
            padding: 20px 22px;
            box-shadow: 0 8px 22px rgba(21, 101, 192, 0.08);
        }}
        .explorer-top {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 12px;
            margin-bottom: 14px;
        }}
        .explorer-title {{
            font-size: 1.15em;
            font-weight: 700;
            color: #0D47A1;
            margin: 0;
        }}
        .explorer-sub {{
            font-size: 0.88em;
            color: #46627D;
            margin: 3px 0 0 0;
        }}
        .pill-group {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }}
        .city-pill {{
            border: 1.5px solid #BFD9F8;
            background: #F4F9FF;
            color: #1565C0;
            padding: 7px 14px;
            border-radius: 999px;
            font-size: 0.88em;
            font-weight: 700;
            cursor: pointer;
            transition: all 0.2s ease;
        }}
        .city-pill:hover {{
            background: #DCECFB;
        }}
        .city-pill.active {{
            background: #1565C0;
            color: #FFFFFF;
            border-color: #1565C0;
            box-shadow: 0 4px 12px rgba(21, 101, 192, 0.25);
        }}
        .detail-strip {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
            gap: 12px;
            background: #F4F9FF;
            border: 1px solid #DCECFB;
            border-radius: 14px;
            padding: 14px 16px;
            margin-bottom: 16px;
        }}
        .stat-label {{
            font-size: 0.82em;
            color: #46627D;
            font-weight: 600;
        }}
        .stat-val {{
            font-size: 1.28em;
            font-weight: 800;
            color: #0D47A1;
            margin-top: 3px;
        }}
        .bars-list {{
            display: flex;
            flex-direction: column;
            gap: 10px;
        }}
        .bar-row {{
            display: grid;
            grid-template-columns: 115px 1fr 115px;
            align-items: center;
            gap: 12px;
            padding: 6px 10px;
            border-radius: 10px;
            cursor: pointer;
            transition: background 0.18s ease;
        }}
        .bar-row:hover {{
            background: #F4F9FF;
        }}
        .bar-row.selected {{
            background: #E3F2FD;
            outline: 1.5px solid #90CAF9;
        }}
        .bar-name {{
            font-weight: 700;
            font-size: 0.92em;
            color: #0F2942;
        }}
        .bar-track {{
            width: 100%;
            height: 14px;
            background: #E8F1FC;
            border-radius: 999px;
            overflow: hidden;
        }}
        .bar-fill {{
            height: 100%;
            border-radius: 999px;
            background: linear-gradient(90deg, #42A5F5 0%, #1565C0 100%);
            width: 0%;
            transition: width 0.65s cubic-bezier(0.22, 1, 0.36, 1);
        }}
        .bar-price {{
            text-align: right;
            font-weight: 700;
            font-size: 0.9em;
            color: #0D47A1;
        }}
    </style>
    </head>
    <body>
        <div class="explorer-wrap">
            <div class="explorer-top">
                <div>
                    <h3 class="explorer-title">⚡ Khám phá nhanh từng thành phố (Tương tác tức thì)</h3>
                    <p class="explorer-sub">Nhấp vào tên thành phố bên cạnh hoặc thanh bên dưới để so sánh mặt bằng giá.</p>
                </div>
                <div class="pill-group" id="pillGroup"></div>
            </div>
            <div class="detail-strip">
                <div>
                    <div class="stat-label">Khu vực đang chọn</div>
                    <div class="stat-val" id="statCity">Tất cả</div>
                </div>
                <div>
                    <div class="stat-label">Số lượng tin đăng</div>
                    <div class="stat-val" id="statListings">0</div>
                </div>
                <div>
                    <div class="stat-label">Giá trung vị (USD)</div>
                    <div class="stat-val" id="statMedian">$0</div>
                </div>
                <div>
                    <div class="stat-label">Đơn giá (USD / SqFt)</div>
                    <div class="stat-val" id="statPpsf">$0</div>
                </div>
                <div>
                    <div class="stat-label">Ngày bán trung vị</div>
                    <div class="stat-val" id="statDom">0</div>
                </div>
            </div>
            <div class="bars-list" id="barsList"></div>
        </div>
        <script>
            const cities = {records_json};
            const totalListings = {total_listings};
            let selectedCity = "ALL";

            function fmt(n) {{
                return Number(n).toLocaleString("en-US");
            }}

            function fmtUsd(n) {{
                return "$" + Number(n).toLocaleString("en-US");
            }}

            function animateNumber(el, target, prefix = "", suffix = "") {{
                const start = 0;
                const duration = 360;
                const startTime = performance.now();
                function step(now) {{
                    const progress = Math.min((now - startTime) / duration, 1);
                    const val = Math.round(start + (target - start) * progress);
                    el.textContent = prefix + fmt(val) + suffix;
                    if (progress < 1) requestAnimationFrame(step);
                }}
                requestAnimationFrame(step);
            }}

            function updateSummary() {{
                const statCity = document.getElementById("statCity");
                const statListings = document.getElementById("statListings");
                const statMedian = document.getElementById("statMedian");
                const statPpsf = document.getElementById("statPpsf");
                const statDom = document.getElementById("statDom");

                if (selectedCity === "ALL") {{
                    statCity.textContent = "5 Thành phố";
                    animateNumber(statListings, totalListings);
                    const avgMedian = Math.round(cities.reduce((a, c) => a + c.medianPrice, 0) / cities.length);
                    const avgPpsf = (cities.reduce((a, c) => a + c.ppsf, 0) / cities.length).toFixed(1);
                    const avgDom = (cities.reduce((a, c) => a + c.dom, 0) / cities.length).toFixed(1);
                    animateNumber(statMedian, avgMedian, "$");
                    statPpsf.textContent = "$" + avgPpsf;
                    statDom.textContent = avgDom + " ngày";
                }} else {{
                    const item = cities.find(c => c.city === selectedCity);
                    if (item) {{
                        statCity.textContent = item.city;
                        animateNumber(statListings, item.listings);
                        animateNumber(statMedian, item.medianPrice, "$");
                        statPpsf.textContent = "$" + item.ppsf;
                        statDom.textContent = item.dom + " ngày";
                    }}
                }}
                renderPills();
                renderBars();
            }}

            function renderPills() {{
                const group = document.getElementById("pillGroup");
                group.innerHTML = "";
                const allBtn = document.createElement("button");
                allBtn.className = "city-pill" + (selectedCity === "ALL" ? " active" : "");
                allBtn.textContent = "Tất cả";
                allBtn.onclick = () => {{ selectedCity = "ALL"; updateSummary(); }};
                group.appendChild(allBtn);

                cities.forEach(c => {{
                    const btn = document.createElement("button");
                    btn.className = "city-pill" + (selectedCity === c.city ? " active" : "");
                    btn.textContent = c.city;
                    btn.onclick = () => {{ selectedCity = c.city; updateSummary(); }};
                    group.appendChild(btn);
                }});
            }}

            function renderBars() {{
                const list = document.getElementById("barsList");
                list.innerHTML = "";
                cities.forEach(c => {{
                    const row = document.createElement("div");
                    row.className = "bar-row" + (selectedCity === c.city ? " selected" : "");
                    row.onclick = () => {{
                        selectedCity = (selectedCity === c.city) ? "ALL" : c.city;
                        updateSummary();
                    }};
                    row.innerHTML = `
                        <div class="bar-name">${{c.city}}</div>
                        <div class="bar-track"><div class="bar-fill" style="width: ${{c.pctOfMax}}%"></div></div>
                        <div class="bar-price">${{fmtUsd(c.medianPrice)}}</div>
                    `;
                    list.appendChild(row);
                }});
            }}

            updateSummary();
        </script>
    </body>
    </html>
    """
    st.iframe(html, width="stretch", height=405)


def render_js_affordability_widget(
    predicted_hgb: float,
    predicted_base: float,
    price_min: float,
    price_q1: float,
    price_median: float,
    price_q3: float,
    price_max: float,
    font_size_px: int = 16,
) -> None:
    """Interactive HTML + CSS + JavaScript budget & installment simulator for predicted price."""
    html = f"""
    <!DOCTYPE html>
    <html lang="vi">
    <head>
    <meta charset="UTF-8" />
    <style>
        * {{ box-sizing: border-box; font-family: 'Segoe UI', Roboto, sans-serif; }}
        body {{
            margin: 0;
            padding: 4px;
            background: transparent;
            color: #0F2942;
            font-size: {font_size_px}px;
        }}
        .calc-box {{
            background: #FFFFFF;
            border: 1.5px solid #CFE2FA;
            border-radius: 18px;
            padding: 20px 24px;
            box-shadow: 0 8px 22px rgba(21, 101, 192, 0.08);
        }}
        .calc-title {{
            font-size: 1.15em;
            font-weight: 700;
            color: #0D47A1;
            margin: 0 0 6px 0;
        }}
        .calc-sub {{
            font-size: 0.9em;
            color: #46627D;
            margin: 0 0 16px 0;
        }}
        .gauge-wrap {{
            background: #F4F9FF;
            border: 1px solid #DCECFB;
            border-radius: 14px;
            padding: 14px 16px;
            margin-bottom: 18px;
        }}
        .gauge-head {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
            font-weight: 700;
            font-size: 0.92em;
        }}
        .segment-badge {{
            background: #1565C0;
            color: #FFFFFF;
            padding: 3px 11px;
            border-radius: 999px;
            font-size: 0.85em;
        }}
        .gauge-bar {{
            position: relative;
            height: 16px;
            border-radius: 999px;
            background: linear-gradient(90deg, #BBDEFB 0%, #42A5F5 50%, #0D47A1 100%);
            margin-bottom: 6px;
        }}
        .gauge-pin {{
            position: absolute;
            top: -4px;
            width: 24px;
            height: 24px;
            border-radius: 50%;
            background: #FFFFFF;
            border: 4px solid #0D47A1;
            transform: translateX(-50%);
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.25);
            transition: left 0.4s ease;
        }}
        .gauge-ticks {{
            display: flex;
            justify-content: space-between;
            font-size: 0.78em;
            color: #46627D;
        }}
        .controls-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin-bottom: 18px;
        }}
        .ctrl-item {{
            background: #F8FBFF;
            border: 1px solid #DCECFB;
            border-radius: 12px;
            padding: 12px 14px;
        }}
        .ctrl-label {{
            display: flex;
            justify-content: space-between;
            font-weight: 700;
            font-size: 0.9em;
            color: #0F2942;
            margin-bottom: 8px;
        }}
        .ctrl-val {{
            color: #1565C0;
        }}
        input[type=range] {{
            width: 100%;
            accent-color: #1565C0;
            cursor: pointer;
        }}
        .result-row {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
            gap: 12px;
        }}
        .res-card {{
            background: #EFF6FF;
            border: 1px solid #BFD9F8;
            border-radius: 12px;
            padding: 12px 14px;
        }}
        .res-card.highlight {{
            background: linear-gradient(135deg, #0D47A1 0%, #1565C0 100%);
            color: #FFFFFF;
            border: none;
        }}
        .res-label {{
            font-size: 0.82em;
            font-weight: 600;
            opacity: 0.88;
        }}
        .res-num {{
            font-size: 1.32em;
            font-weight: 800;
            margin-top: 4px;
        }}
    </style>
    </head>
    <body>
        <div class="calc-box">
            <h3 class="calc-title">🧮 Công cụ ước tính kế hoạch tài chính & vị trí mức giá (JS thời gian thực)</h3>
            <p class="calc-sub">Kéo thanh trượt để tính ngay khoản trả trước và mức chi trả hằng tháng theo giá AI vừa dự đoán (không cần tải lại trang).</p>

            <div class="gauge-wrap">
                <div class="gauge-head">
                    <span>Vị trí giá dự đoán so với toàn thị trường (${price_min:,.0f} – ${price_max:,.0f} USD)</span>
                    <span class="segment-badge" id="segmentBadge">Phân khúc</span>
                </div>
                <div class="gauge-bar">
                    <div class="gauge-pin" id="gaugePin"></div>
                </div>
                <div class="gauge-ticks">
                    <span>Thấp nhất: ${price_min:,.0f}</span>
                    <span>Trung vị: ${price_median:,.0f}</span>
                    <span>Cao nhất: ${price_max:,.0f}</span>
                </div>
            </div>

            <div class="controls-grid">
                <div class="ctrl-item">
                    <div class="ctrl-label">
                        <span>Tỷ lệ trả trước</span>
                        <span class="ctrl-val" id="downPctLabel">30%</span>
                    </div>
                    <input type="range" id="downPct" min="10" max="80" step="5" value="30" oninput="recalc()" />
                </div>
                <div class="ctrl-item">
                    <div class="ctrl-label">
                        <span>Thời hạn vay</span>
                        <span class="ctrl-val" id="yearsLabel">20 năm</span>
                    </div>
                    <input type="range" id="loanYears" min="5" max="30" step="1" value="20" oninput="recalc()" />
                </div>
                <div class="ctrl-item">
                    <div class="ctrl-label">
                        <span>Lãi suất giả định / năm</span>
                        <span class="ctrl-val" id="rateLabel">7.5%</span>
                    </div>
                    <input type="range" id="interestRate" min="3.0" max="14.0" step="0.5" value="7.5" oninput="recalc()" />
                </div>
            </div>

            <div class="result-row">
                <div class="res-card">
                    <div class="res-label">Số tiền trả trước (USD)</div>
                    <div class="res-num" id="downAmount">$0</div>
                </div>
                <div class="res-card">
                    <div class="res-label">Số tiền vay còn lại (USD)</div>
                    <div class="res-num" id="loanAmount">$0</div>
                </div>
                <div class="res-card highlight">
                    <div class="res-label">Ước tính trả mỗi tháng (USD)</div>
                    <div class="res-num" id="monthlyPayment">$0</div>
                </div>
                <div class="res-card">
                    <div class="res-label">Chênh lệch HGB vs Baseline</div>
                    <div class="res-num" id="modelDiff">$0</div>
                </div>
            </div>
        </div>

        <script>
            const price = {predicted_hgb};
            const basePrice = {predicted_base};
            const minP = {price_min};
            const maxP = {price_max};
            const q1 = {price_q1};
            const q3 = {price_q3};

            function fmtUsd(v) {{
                return "$" + Math.round(v).toLocaleString("en-US");
            }}

            function initGauge() {{
                const pct = Math.max(2, Math.min(98, ((price - minP) / (maxP - minP)) * 100));
                document.getElementById("gaugePin").style.left = pct + "%";
                const badge = document.getElementById("segmentBadge");
                if (price < q1) {{
                    badge.textContent = "Phân khúc Tiết kiệm (Thấp)";
                }} else if (price <= q3) {{
                    badge.textContent = "Phân khúc Phổ thông (Trung bình)";
                }} else {{
                    badge.textContent = "Phân khúc Cao cấp (Cao)";
                }}
                const diff = price - basePrice;
                const sign = diff >= 0 ? "+" : "-";
                document.getElementById("modelDiff").textContent = sign + fmtUsd(Math.abs(diff));
            }}

            function recalc() {{
                const downPct = Number(document.getElementById("downPct").value);
                const years = Number(document.getElementById("loanYears").value);
                const annualRate = Number(document.getElementById("interestRate").value);

                document.getElementById("downPctLabel").textContent = downPct + "%";
                document.getElementById("yearsLabel").textContent = years + " năm";
                document.getElementById("rateLabel").textContent = annualRate.toFixed(1) + "%";

                const downAmt = price * (downPct / 100);
                const principal = Math.max(0, price - downAmt);
                const monthlyRate = (annualRate / 100) / 12;
                const nMonths = years * 12;

                let monthly = 0;
                if (monthlyRate === 0) {{
                    monthly = principal / nMonths;
                }} else {{
                    const factor = Math.pow(1 + monthlyRate, nMonths);
                    monthly = principal * (monthlyRate * factor) / (factor - 1);
                }}

                document.getElementById("downAmount").textContent = fmtUsd(downAmt);
                document.getElementById("loanAmount").textContent = fmtUsd(principal);
                document.getElementById("monthlyPayment").textContent = fmtUsd(monthly) + " / tháng";
            }}

            initGauge();
            recalc();
        </script>
    </body>
    </html>
    """
    st.iframe(html, width="stretch", height=445)


def render_js_all_ages_guide(font_size_px: int = 16) -> None:
    """Interactive HTML + CSS + JS accordion guide explaining terms simply for all ages."""
    items = [
        (
            "1. Giá trung vị (Median) khác gì giá trung bình (Mean)?",
            "Giá trung vị là mức giá nằm ở chính giữa khi xếp tất cả căn nhà từ rẻ đến đắt. "
            "Nhờ vậy, giá trung vị không bị kéo lệch bởi vài căn biệt thự siêu đắt, giúp phản ánh sát mức giá phổ biến trên thị trường.",
        ),
        (
            "2. Vì sao căn hộ Condo có diện tích đất (LotSize_sqft) bằng 0?",
            "Trong bộ dữ liệu, Condo là căn hộ chung cư nên chỉ tính diện tích sử dụng bên trong căn hộ (SqFt), không có diện tích lô đất riêng. "
            "Riêng 1 căn nhà phố đơn lập mã L01484 bị ghi nhầm LotSize_sqft = 0 đã được làm sạch thành giá trị thiếu (NaN) và tự động điền trung vị trong Pipeline.",
        ),
        (
            "3. Các chỉ số R², MAE, RMSE của AI có ý nghĩa gì?",
            "• R² (càng gần 1 càng tốt): Mức độ mô hình giải thích được sự biến động giá (0.9687 nghĩa là giải thích được ~96.9% biến thiên giá). "
            "• MAE: Độ lệch trung bình giữa giá AI đoán và giá thật (~$29,772 USD). "
            "• RMSE: Tương tự MAE nhưng phạt nặng hơn các trường hợp đoán lệch lớn.",
        ),
        (
            "4. Vì sao HistGradientBoostingRegressor chính xác hơn LinearRegression?",
            "LinearRegression giả định giá tăng đều theo đường thẳng. Thực tế, giá mỗi SqFt thay đổi rất khác nhau tùy khu vực (Neighborhood), thành phố và tình trạng nhà. "
            "HistGradientBoostingRegressor học được các tương tác phi tuyến phức tạp này nên giảm được 33.73% sai số MAE.",
        ),
    ]
    items_json = json.dumps(items, ensure_ascii=False)
    html = f"""
    <!DOCTYPE html>
    <html lang="vi">
    <head>
    <meta charset="UTF-8" />
    <style>
        * {{ box-sizing: border-box; font-family: 'Segoe UI', Roboto, sans-serif; }}
        body {{
            margin: 0;
            padding: 4px;
            background: transparent;
            color: #0F2942;
            font-size: {font_size_px}px;
        }}
        .guide-box {{
            background: #FFFFFF;
            border: 1.5px solid #CFE2FA;
            border-radius: 16px;
            padding: 18px 20px;
            box-shadow: 0 6px 18px rgba(21, 101, 192, 0.06);
        }}
        .guide-title {{
            color: #0D47A1;
            font-size: 1.12em;
            font-weight: 700;
            margin: 0 0 12px 0;
        }}
        .acc-item {{
            border: 1px solid #DCECFB;
            border-radius: 12px;
            margin-bottom: 10px;
            overflow: hidden;
            background: #F8FBFF;
        }}
        .acc-btn {{
            width: 100%;
            text-align: left;
            background: #F4F9FF;
            border: none;
            padding: 12px 16px;
            font-size: 0.96em;
            font-weight: 700;
            color: #0D47A1;
            cursor: pointer;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .acc-btn:hover {{
            background: #E3F2FD;
        }}
        .acc-panel {{
            padding: 0 16px;
            max-height: 0;
            overflow: hidden;
            transition: max-height 0.28s ease, padding 0.28s ease;
            background: #FFFFFF;
            color: #0F2942;
            font-size: 0.92em;
            line-height: 1.6;
        }}
        .acc-panel.open {{
            padding: 12px 16px;
            max-height: 220px;
        }}
    </style>
    </head>
    <body>
        <div class="guide-box">
            <h3 class="guide-title">📘 Giải thích nhanh dễ hiểu cho mọi lứa tuổi (Nhấp để mở / đóng)</h3>
            <div id="accList"></div>
        </div>
        <script>
            const items = {items_json};
            const accList = document.getElementById("accList");
            items.forEach(([q, a], idx) => {{
                const item = document.createElement("div");
                item.className = "acc-item";
                item.innerHTML = `
                    <button class="acc-btn" onclick="toggleAcc(${{idx}})">
                        <span>${{q}}</span>
                        <span id="icon-${{idx}}">${{idx === 0 ? "−" : "+"}}</span>
                    </button>
                    <div class="acc-panel ${{idx === 0 ? "open" : ""}}" id="panel-${{idx}}">${{a}}</div>
                `;
                accList.appendChild(item);
            }});

            function toggleAcc(idx) {{
                const panel = document.getElementById("panel-" + idx);
                const icon = document.getElementById("icon-" + idx);
                const isOpen = panel.classList.contains("open");
                panel.classList.toggle("open");
                icon.textContent = isOpen ? "+" : "−";
            }}
        </script>
    </body>
    </html>
    """
    st.iframe(html, width="stretch", height=400)
