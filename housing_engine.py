from pathlib import Path
import time

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

DATA_FILE = Path(__file__).parent / "housing_market.csv"

NUMERIC_COLUMNS = [
    "Bedrooms",
    "Bathrooms",
    "SqFt",
    "LotSize_sqft",
    "Age_years",
    "GarageSpaces",
    "ListPrice",
    "PricePerSqFt",
    "DaysOnMarket",
]
CATEGORICAL_FEATURES = [
    "City",
    "Neighborhood",
    "PropertyType",
    "Condition",
]
MODEL_NUMERIC_FEATURES = [
    "Bedrooms",
    "Bathrooms",
    "SqFt",
    "LotSize_sqft",
    "Age_years",
    "GarageSpaces",
    "ListingYear",
    "ListingMonth",
]
FEATURE_COLUMNS = MODEL_NUMERIC_FEATURES + CATEGORICAL_FEATURES

BLUE_DARK = "#0D47A1"
BLUE_MAIN = "#1565C0"
BLUE_MID = "#1E88E5"
BLUE_LIGHT = "#64B5F6"
BLUE_SOFT = "#BBDEFB"
GRID_COLOR = "#DCE7F5"
TEXT_COLOR = "#0F2942"
USD_FORMATTER = FuncFormatter(lambda x, _: f"${x:,.0f}")


def load_and_clean_data(csv_path: Path = DATA_FILE) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load housing_market.csv and replicate the exact cleaning pipeline from housing_market.ipynb."""
    raw_df = pd.read_csv(csv_path)
    data = raw_df.copy()

    for col in data.select_dtypes(include=["object", "string"]).columns:
        data[col] = data[col].astype("string").str.strip()

    data["ListingDate"] = pd.to_datetime(data["ListingDate"], errors="coerce")

    for col in NUMERIC_COLUMNS:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    data = data.drop_duplicates()
    required_columns = ["ListingID", "ListPrice", "SqFt", "ListingDate"]
    data = data.dropna(subset=required_columns)

    for col in NUMERIC_COLUMNS:
        if data[col].isna().any():
            data[col] = data[col].fillna(data[col].median())

    for col in CATEGORICAL_FEATURES:
        if data[col].isna().any():
            mode_values = data[col].mode(dropna=True)
            fill_value = mode_values.iloc[0] if not mode_values.empty else "Unknown"
            data[col] = data[col].fillna(fill_value)

    positive_columns = [
        "Bedrooms",
        "Bathrooms",
        "SqFt",
        "ListPrice",
        "PricePerSqFt",
        "DaysOnMarket",
    ]
    valid_mask = (data[positive_columns] > 0).all(axis=1)
    valid_mask &= (data[["LotSize_sqft", "Age_years", "GarageSpaces"]] >= 0).all(axis=1)
    data = data.loc[valid_mask]

    calculated_price_per_sqft = (data["ListPrice"] / data["SqFt"]).round(2)
    price_mismatch = ~np.isclose(
        data["PricePerSqFt"].to_numpy(),
        calculated_price_per_sqft.to_numpy(),
        atol=0.01,
    )
    if price_mismatch.any():
        data.loc[price_mismatch, "PricePerSqFt"] = calculated_price_per_sqft.loc[price_mismatch]

    data = data.reset_index(drop=True)
    data.loc[data["ListingID"] == "L01484", data.columns == "LotSize_sqft"] = np.nan

    analysis_data = data.copy()
    analysis_data["ListingYear"] = analysis_data["ListingDate"].dt.year
    analysis_data["ListingMonth"] = analysis_data["ListingDate"].dt.month
    analysis_data["ListingQuarter"] = analysis_data["ListingDate"].dt.quarter
    analysis_data["PropertyAgeGroup"] = pd.cut(
        analysis_data["Age_years"],
        bins=[-1, 10, 30, np.inf],
        labels=["0-10 years", "11-30 years", "Over 30 years"],
    )
    analysis_data["PriceSegment"] = pd.qcut(
        analysis_data["ListPrice"],
        q=3,
        labels=["Low", "Medium", "High"],
    )
    return raw_df, data, analysis_data


def compute_outlier_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Compute IQR outlier counts and bounds matching housing_market.ipynb."""
    outlier_rows = []
    for col in NUMERIC_COLUMNS:
        q1 = data[col].quantile(0.25)
        q3 = data[col].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        is_outlier = (data[col] < lower_bound) | (data[col] > upper_bound)
        count = int(is_outlier.sum())
        outlier_rows.append({
            "Column": col,
            "Q1": q1,
            "Q3": q3,
            "IQR": iqr,
            "LowerBound": lower_bound,
            "UpperBound": upper_bound,
            "OutlierCount": count,
            "OutlierPercent": round(count / len(data) * 100, 2),
        })
    return pd.DataFrame(outlier_rows).sort_values("OutlierCount", ascending=False).reset_index(drop=True)


def compute_eda_tables(data: pd.DataFrame, analysis_data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Compute summary DataFrames matching housing_market.ipynb."""
    market_overview = pd.DataFrame({
        "Metric": [
            "Số lượng tin đăng",
            "Giá niêm yết trung bình (USD)",
            "Giá niêm yết trung vị (USD)",
            "Đơn giá trung bình (USD / SqFt)",
            "Số ngày rao bán trung bình",
            "Số ngày rao bán trung vị",
            "Diện tích sử dụng trung bình (SqFt)",
        ],
        "Value": [
            len(data),
            data["ListPrice"].mean(),
            data["ListPrice"].median(),
            data["PricePerSqFt"].mean(),
            data["DaysOnMarket"].mean(),
            data["DaysOnMarket"].median(),
            data["SqFt"].mean(),
        ],
    })

    city_summary = data.groupby("City").agg(
        Listings=("ListingID", "count"),
        AveragePrice=("ListPrice", "mean"),
        MedianPrice=("ListPrice", "median"),
        MedianPricePerSqFt=("PricePerSqFt", "median"),
        MedianDaysOnMarket=("DaysOnMarket", "median"),
        AverageSqFt=("SqFt", "mean"),
    ).sort_values("MedianPrice", ascending=False)

    property_summary = data.groupby("PropertyType").agg(
        Listings=("ListingID", "count"),
        MedianPrice=("ListPrice", "median"),
        MeanPrice=("ListPrice", "mean"),
        MedianSqFt=("SqFt", "median"),
        MedianPricePerSqFt=("PricePerSqFt", "median"),
        MedianDaysOnMarket=("DaysOnMarket", "median"),
    ).sort_values("MedianPrice", ascending=False)

    condition_summary = data.groupby("Condition").agg(
        Listings=("ListingID", "count"),
        MedianPrice=("ListPrice", "median"),
        MedianPricePerSqFt=("PricePerSqFt", "median"),
        MedianDaysOnMarket=("DaysOnMarket", "median"),
    ).sort_values("MedianPrice", ascending=False)

    condition_crosstab = pd.crosstab(data["PropertyType"], data["Condition"])

    neighborhood_summary = data.groupby(["City", "Neighborhood"]).agg(
        Listings=("ListingID", "count"),
        MedianPrice=("ListPrice", "median"),
        MedianPricePerSqFt=("PricePerSqFt", "median"),
        MedianDaysOnMarket=("DaysOnMarket", "median"),
    ).sort_values("MedianPrice", ascending=False)

    monthly_summary = (
        analysis_data.set_index("ListingDate")
        .resample("MS")
        .agg(
            Listings=("ListingID", "count"),
            MedianPrice=("ListPrice", "median"),
            AveragePrice=("ListPrice", "mean"),
            MedianDaysOnMarket=("DaysOnMarket", "median"),
        )
        .reset_index()
    )

    annual_summary = analysis_data.groupby("ListingYear").agg(
        Listings=("ListingID", "count"),
        AveragePrice=("ListPrice", "mean"),
        MedianPrice=("ListPrice", "median"),
        MedianDaysOnMarket=("DaysOnMarket", "median"),
    )

    correlation_matrix = data[NUMERIC_COLUMNS].corr(numeric_only=True)

    return {
        "market_overview": market_overview,
        "city_summary": city_summary,
        "property_summary": property_summary,
        "condition_summary": condition_summary,
        "condition_crosstab": condition_crosstab,
        "neighborhood_summary": neighborhood_summary,
        "monthly_summary": monthly_summary,
        "annual_summary": annual_summary,
        "correlation_matrix": correlation_matrix,
    }


def train_and_evaluate_models(analysis_data: pd.DataFrame) -> dict:
    """Train and evaluate Baseline LinearRegression and HistGradientBoostingRegressor matching housing_market.ipynb."""
    model_data = analysis_data.copy()
    X = model_data[FEATURE_COLUMNS].copy()
    y = model_data["ListPrice"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    baseline_numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    baseline_categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore")),
    ])
    baseline_preprocessor = ColumnTransformer([
        ("num", baseline_numeric, MODEL_NUMERIC_FEATURES),
        ("cat", baseline_categorical, CATEGORICAL_FEATURES),
    ])
    baseline_model = Pipeline([
        ("preprocessor", baseline_preprocessor),
        ("regressor", LinearRegression()),
    ])

    start_time = time.perf_counter()
    baseline_model.fit(X_train, y_train)
    baseline_time = time.perf_counter() - start_time

    y_train_pred_base = baseline_model.predict(X_train)
    y_pred_base = baseline_model.predict(X_test)
    baseline_train_r2 = r2_score(y_train, y_train_pred_base)
    baseline_mae = mean_absolute_error(y_test, y_pred_base)
    baseline_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred_base)))
    baseline_r2 = r2_score(y_test, y_pred_base)

    hgb_numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
    ])
    hgb_categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "encoder",
            OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                encoded_missing_value=-2,
            ),
        ),
    ])
    hgb_preprocessor = ColumnTransformer([
        ("num", hgb_numeric, MODEL_NUMERIC_FEATURES),
        ("cat", hgb_categorical, CATEGORICAL_FEATURES),
    ])
    categorical_indices = list(range(len(MODEL_NUMERIC_FEATURES), len(FEATURE_COLUMNS)))
    hgb_regressor = HistGradientBoostingRegressor(
        categorical_features=categorical_indices,
        learning_rate=0.05,
        max_iter=400,
        max_depth=3,
        min_samples_leaf=15,
        l2_regularization=1.0,
        random_state=42,
    )
    hgb_model = Pipeline([
        ("preprocessor", hgb_preprocessor),
        ("regressor", hgb_regressor),
    ])

    start_time = time.perf_counter()
    hgb_model.fit(X_train, y_train)
    hgb_time = time.perf_counter() - start_time

    y_train_pred_hgb = hgb_model.predict(X_train)
    y_pred_hgb = hgb_model.predict(X_test)
    hgb_train_r2 = r2_score(y_train, y_train_pred_hgb)
    hgb_mae = mean_absolute_error(y_test, y_pred_hgb)
    hgb_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred_hgb)))
    hgb_r2 = r2_score(y_test, y_pred_hgb)

    model_comparison = pd.DataFrame({
        "Model": ["LinearRegression (Baseline)", "HistGradientBoostingRegressor"],
        "Train_R2": [baseline_train_r2, hgb_train_r2],
        "Test_MAE": [baseline_mae, hgb_mae],
        "Test_RMSE": [baseline_rmse, hgb_rmse],
        "Test_R2": [baseline_r2, hgb_r2],
        "TrainTime_s": [baseline_time, hgb_time],
    })

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }
    base_cv = cross_validate(baseline_model, X, y, cv=cv, scoring=scoring)
    hgb_cv = cross_validate(hgb_model, X, y, cv=cv, scoring=scoring)
    cv_comparison = pd.DataFrame({
        "Model": ["LinearRegression (Baseline)", "HistGradientBoostingRegressor"],
        "CV_MAE": [-base_cv["test_mae"].mean(), -hgb_cv["test_mae"].mean()],
        "CV_RMSE": [-base_cv["test_rmse"].mean(), -hgb_cv["test_rmse"].mean()],
        "CV_R2": [base_cv["test_r2"].mean(), hgb_cv["test_r2"].mean()],
    })

    perm_result = permutation_importance(
        hgb_model,
        X_test,
        y_test,
        n_repeats=10,
        random_state=42,
        scoring="r2",
    )
    feature_importance = pd.DataFrame({
        "Feature": FEATURE_COLUMNS,
        "Importance": perm_result.importances_mean,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)

    prediction_comparison = pd.DataFrame({
        "ActualPrice": y_test.to_numpy(),
        "BaselinePred": y_pred_base.round(0),
        "HGBPred": y_pred_hgb.round(0),
        "BaselineAbsErr": np.abs(y_test.to_numpy() - y_pred_base).round(0),
        "HGBAbsErr": np.abs(y_test.to_numpy() - y_pred_hgb).round(0),
    })

    return {
        "baseline_model": baseline_model,
        "hgb_model": hgb_model,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred_base": y_pred_base,
        "y_pred_hgb": y_pred_hgb,
        "baseline_mae": baseline_mae,
        "baseline_rmse": baseline_rmse,
        "baseline_r2": baseline_r2,
        "hgb_mae": hgb_mae,
        "hgb_rmse": hgb_rmse,
        "hgb_r2": hgb_r2,
        "mae_reduction_pct": (baseline_mae - hgb_mae) / baseline_mae * 100,
        "rmse_reduction_pct": (baseline_rmse - hgb_rmse) / baseline_rmse * 100,
        "r2_gain": hgb_r2 - baseline_r2,
        "model_comparison": model_comparison,
        "cv_comparison": cv_comparison,
        "feature_importance": feature_importance,
        "prediction_comparison": prediction_comparison,
    }


def _style_axis(ax: plt.Axes) -> None:
    """Apply clean blue-and-white visual styling to a Matplotlib axis."""
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(GRID_COLOR)
    ax.spines["bottom"].set_color(GRID_COLOR)
    ax.tick_params(colors=TEXT_COLOR, labelsize=10)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.title.set_color(BLUE_DARK)
    ax.grid(True, linestyle="--", alpha=0.55, color=GRID_COLOR)
    ax.set_axisbelow(True)


def plot_city_median_price(city_summary: pd.DataFrame) -> plt.Figure:
    city_median = city_summary["MedianPrice"].sort_values()
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    fig.patch.set_facecolor("#FFFFFF")
    colors = [BLUE_LIGHT, "#42A5F5", BLUE_MID, BLUE_MAIN, BLUE_DARK][-len(city_median):]
    bars = ax.barh(city_median.index, city_median.values, color=colors, edgecolor="none", height=0.6)
    _style_axis(ax)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(USD_FORMATTER)
    ax.set_title("Giá niêm yết trung vị theo thành phố (USD)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Giá niêm yết trung vị (USD)", fontsize=10.5)
    ax.set_ylabel("Thành phố", fontsize=10.5)
    for bar in bars:
        width = bar.get_width()
        ax.text(width + max(city_median.values) * 0.015, bar.get_y() + bar.get_height() / 2, f"${width:,.0f}", va="center", fontsize=9.5, color=TEXT_COLOR, fontweight="bold")
    ax.set_xlim(0, max(city_median.values) * 1.18)
    fig.tight_layout()
    return fig


def plot_monthly_trend(monthly_summary: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    fig.patch.set_facecolor("#FFFFFF")
    ax.plot(
        monthly_summary["ListingDate"],
        monthly_summary["MedianPrice"],
        marker="o",
        color=BLUE_MAIN,
        linewidth=2.3,
        markersize=5,
        markerfacecolor="#FFFFFF",
        markeredgewidth=1.8,
    )
    ax.fill_between(
        monthly_summary["ListingDate"],
        monthly_summary["MedianPrice"],
        monthly_summary["MedianPrice"].min() * 0.95,
        color=BLUE_SOFT,
        alpha=0.35,
    )
    _style_axis(ax)
    ax.yaxis.set_major_formatter(USD_FORMATTER)
    ax.set_title("Biến động giá niêm yết trung vị theo tháng (USD)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Tháng đăng tin", fontsize=10.5)
    ax.set_ylabel("Giá trung vị (USD)", fontsize=10.5)
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    return fig


def plot_price_distribution(data: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    fig.patch.set_facecolor("#FFFFFF")
    ax.hist(data["ListPrice"], bins=30, color=BLUE_MID, edgecolor="#FFFFFF", alpha=0.9)
    median_val = data["ListPrice"].median()
    ax.axvline(median_val, color=BLUE_DARK, linestyle="--", linewidth=1.8, label=f"Trung vị: ${median_val:,.0f}")
    _style_axis(ax)
    ax.xaxis.set_major_formatter(USD_FORMATTER)
    ax.set_title("Phân phối giá niêm yết (USD)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Giá niêm yết (USD)", fontsize=10.5)
    ax.set_ylabel("Số tin đăng", fontsize=10.5)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COLOR)
    fig.tight_layout()
    return fig


def plot_property_type_boxplot(data: pd.DataFrame) -> plt.Figure:
    property_order = data.groupby("PropertyType")["ListPrice"].median().sort_values().index
    box_data = [data.loc[data["PropertyType"] == prop, "ListPrice"] for prop in property_order]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    fig.patch.set_facecolor("#FFFFFF")
    bp = ax.boxplot(box_data, showfliers=True, patch_artist=True)
    ax.set_xticks(range(1, len(property_order) + 1))
    ax.set_xticklabels(property_order)
    for patch in bp["boxes"]:
        patch.set_facecolor(BLUE_SOFT)
        patch.set_edgecolor(BLUE_MAIN)
        patch.set_linewidth(1.5)
    for median in bp["medians"]:
        median.set_color(BLUE_DARK)
        median.set_linewidth(2)
    for whisker in bp["whiskers"]:
        whisker.set_color(BLUE_MAIN)
    for cap in bp["caps"]:
        cap.set_color(BLUE_MAIN)
    for flier in bp["fliers"]:
        flier.set(marker="o", markerfacecolor=BLUE_LIGHT, markeredgecolor=BLUE_MAIN, markersize=4, alpha=0.6)
    _style_axis(ax)
    ax.yaxis.set_major_formatter(USD_FORMATTER)
    ax.set_title("Giá niêm yết theo loại bất động sản (USD)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Loại bất động sản", fontsize=10.5)
    ax.set_ylabel("Giá niêm yết (USD)", fontsize=10.5)
    fig.tight_layout()
    return fig


def plot_sqft_vs_price(data: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    fig.patch.set_facecolor("#FFFFFF")
    ax.scatter(data["SqFt"], data["ListPrice"], color=BLUE_MID, alpha=0.55, edgecolors="#FFFFFF", linewidth=0.4, s=36)
    _style_axis(ax)
    ax.yaxis.set_major_formatter(USD_FORMATTER)
    ax.set_title("Mối liên hệ giữa Diện tích (SqFt) và Giá niêm yết (USD)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Diện tích sử dụng (SqFt)", fontsize=10.5)
    ax.set_ylabel("Giá niêm yết (USD)", fontsize=10.5)
    fig.tight_layout()
    return fig


def plot_dom_by_condition(data: pd.DataFrame) -> plt.Figure:
    condition_levels = ["Poor", "Fair", "Good", "Excellent"]
    unique_conditions = data["Condition"].unique()
    condition_order = [c for c in condition_levels if c in unique_conditions]
    dom_data = [data.loc[data["Condition"] == cond, "DaysOnMarket"] for cond in condition_order]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    fig.patch.set_facecolor("#FFFFFF")
    bp = ax.boxplot(dom_data, showfliers=True, patch_artist=True)
    ax.set_xticks(range(1, len(condition_order) + 1))
    ax.set_xticklabels(condition_order)
    for patch in bp["boxes"]:
        patch.set_facecolor("#DCECFB")
        patch.set_edgecolor(BLUE_MAIN)
        patch.set_linewidth(1.5)
    for median in bp["medians"]:
        median.set_color(BLUE_DARK)
        median.set_linewidth(2)
    for flier in bp["fliers"]:
        flier.set(marker="o", markerfacecolor=BLUE_LIGHT, markeredgecolor=BLUE_MAIN, markersize=4, alpha=0.6)
    _style_axis(ax)
    ax.set_title("Số ngày trên thị trường theo tình trạng nhà", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Tình trạng bất động sản", fontsize=10.5)
    ax.set_ylabel("Số ngày trên thị trường", fontsize=10.5)
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(correlation_matrix: pd.DataFrame) -> plt.Figure:
    cols = list(correlation_matrix.columns)
    fig, ax = plt.subplots(figsize=(8.8, 6.6))
    fig.patch.set_facecolor("#FFFFFF")
    image = ax.imshow(correlation_matrix, cmap="Blues", aspect="auto", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=40, ha="right", fontsize=9.5, color=TEXT_COLOR)
    ax.set_yticklabels(cols, fontsize=9.5, color=TEXT_COLOR)
    ax.set_title("Ma trận tương quan các biến số", fontsize=13, fontweight="bold", color=BLUE_DARK, pad=12)
    for i in range(len(cols)):
        for j in range(len(cols)):
            val = correlation_matrix.iloc[i, j]
            txt_color = "#FFFFFF" if val > 0.55 else TEXT_COLOR
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_color, fontsize=8.5)
    cbar = fig.colorbar(image, ax=ax, label="Hệ số tương quan")
    cbar.ax.yaxis.label.set_color(TEXT_COLOR)
    fig.tight_layout()
    return fig


def plot_model_error_comparison(eval_results: dict) -> plt.Figure:
    metric_names = ["MAE", "RMSE"]
    baseline_errors = [eval_results["baseline_mae"], eval_results["baseline_rmse"]]
    hgb_errors = [eval_results["hgb_mae"], eval_results["hgb_rmse"]]
    x_pos = np.arange(len(metric_names))
    bar_width = 0.34

    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    fig.patch.set_facecolor("#FFFFFF")
    bars1 = ax.bar(x_pos - bar_width / 2, baseline_errors, width=bar_width, color=BLUE_LIGHT, label="LinearRegression (Baseline)")
    bars2 = ax.bar(x_pos + bar_width / 2, hgb_errors, width=bar_width, color=BLUE_DARK, label="HistGradientBoostingRegressor")
    _style_axis(ax)
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(USD_FORMATTER)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(metric_names, fontsize=11, fontweight="bold")
    ax.set_ylabel("Sai số (USD)", fontsize=10.5)
    ax.set_title("So sánh sai số dự đoán trên tập kiểm tra (USD)", fontsize=13, fontweight="bold", pad=12)
    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + max(baseline_errors) * 0.02, f"${h:,.0f}", ha="center", va="bottom", fontsize=9.5, color=TEXT_COLOR, fontweight="bold")
    ax.set_ylim(0, max(baseline_errors) * 1.18)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COLOR)
    fig.tight_layout()
    return fig


def plot_actual_vs_predicted(eval_results: dict) -> plt.Figure:
    y_test = eval_results["y_test"]
    y_pred_base = eval_results["y_pred_base"]
    y_pred_hgb = eval_results["y_pred_hgb"]
    min_price = min(y_test.min(), y_pred_base.min(), y_pred_hgb.min())
    max_price = max(y_test.max(), y_pred_base.max(), y_pred_hgb.max())

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    fig.patch.set_facecolor("#FFFFFF")

    axes[0].scatter(y_test, y_pred_base, alpha=0.58, color=BLUE_LIGHT, edgecolors=BLUE_MAIN, linewidth=0.4)
    axes[0].plot([min_price, max_price], [min_price, max_price], linestyle="--", color=BLUE_DARK, linewidth=1.6)
    _style_axis(axes[0])
    axes[0].xaxis.set_major_formatter(USD_FORMATTER)
    axes[0].yaxis.set_major_formatter(USD_FORMATTER)
    axes[0].set_title(f"Baseline: LinearRegression (R² = {eval_results['baseline_r2']:.4f})", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Giá thực tế (USD)")
    axes[0].set_ylabel("Giá dự đoán (USD)")

    axes[1].scatter(y_test, y_pred_hgb, alpha=0.62, color=BLUE_MAIN, edgecolors="#FFFFFF", linewidth=0.4)
    axes[1].plot([min_price, max_price], [min_price, max_price], linestyle="--", color=BLUE_DARK, linewidth=1.6)
    _style_axis(axes[1])
    axes[1].xaxis.set_major_formatter(USD_FORMATTER)
    axes[1].yaxis.set_major_formatter(USD_FORMATTER)
    axes[1].set_title(f"Mô hình chính: HistGradientBoosting (R² = {eval_results['hgb_r2']:.4f})", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Giá thực tế (USD)")
    axes[1].set_ylabel("Giá dự đoán (USD)")

    fig.tight_layout()
    return fig


def plot_residual_comparison(eval_results: dict) -> plt.Figure:
    y_arr = eval_results["y_test"].to_numpy()
    baseline_residuals = y_arr - eval_results["y_pred_base"]
    hgb_residuals = y_arr - eval_results["y_pred_hgb"]

    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    fig.patch.set_facecolor("#FFFFFF")
    ax.hist(baseline_residuals, bins=30, alpha=0.55, color=BLUE_LIGHT, edgecolor="#FFFFFF", label="LinearRegression (Baseline)")
    ax.hist(hgb_residuals, bins=30, alpha=0.65, color=BLUE_DARK, edgecolor="#FFFFFF", label="HistGradientBoostingRegressor")
    ax.axvline(0, linestyle="--", color="#0F2942", linewidth=1.6)
    _style_axis(ax)
    ax.xaxis.set_major_formatter(USD_FORMATTER)
    ax.set_title("Phân phối sai số phần dư (Thực tế - Dự đoán, USD)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Phần dư (USD)")
    ax.set_ylabel("Số lượng mẫu kiểm tra")
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor=GRID_COLOR)
    fig.tight_layout()
    return fig


def plot_feature_importance(feature_importance: pd.DataFrame) -> plt.Figure:
    sorted_df = feature_importance.sort_values("Importance", ascending=True)
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    fig.patch.set_facecolor("#FFFFFF")
    bars = ax.barh(sorted_df["Feature"], sorted_df["Importance"], color=BLUE_MAIN, height=0.62)
    _style_axis(ax)
    ax.grid(axis="y", visible=False)
    ax.set_title("Mức độ quan trọng của các đặc trưng (HistGradientBoosting)", fontsize=12.5, fontweight="bold", pad=12)
    ax.set_xlabel("Mức giảm R² trung bình khi hoán vị")
    ax.set_ylabel("Đặc trưng")
    max_imp = max(sorted_df["Importance"].max(), 0.01)
    for bar in bars:
        w = bar.get_width()
        ax.text(max(w, 0) + max_imp * 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=9, color=TEXT_COLOR)
    ax.set_xlim(min(sorted_df["Importance"].min() * 1.1, -0.02), max_imp * 1.18)
    fig.tight_layout()
    return fig
