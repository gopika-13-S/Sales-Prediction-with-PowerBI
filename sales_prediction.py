"""
SALES PREDICTION + POWER BI READY OUTPUT
----------------------------------------
This single Python file combines the original sales prediction project
with the feature-importance chart.

When you run it in VS Code, it will:
1. Load advertising.csv
2. Check the data
3. Train Linear Regression and Random Forest models
4. Evaluate both models
5. Create correlation_heatmap.png
6. Create spend_vs_sales.png
7. Create feature_importance.png
8. Create actual_vs_predicted.png
9. Create dashboard_summary.png
10. Create a Power BI-style feature importance chart
11. Export Power BI-ready CSV files

IMPORTANT:
Power BI Desktop itself cannot run inside VS Code.
This program creates the Power BI-ready CSV files and also creates
the same Power BI-style chart in VS Code.
"""

from pathlib import Path
import sys

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    r2_score,
    mean_squared_error,
    mean_absolute_error
)


# ============================================================
# SETTINGS
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20
DATA_FILE = "advertising.csv"

# Always save files beside this Python file.
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / DATA_FILE


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_data():
    if not DATA_PATH.exists():
        print("\nERROR: advertising.csv was not found.")
        print("Put advertising.csv in the same folder as this Python file.")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)

    # Remove accidental index columns
    df = df.loc[:, ~df.columns.astype(str).str.contains("^Unnamed")]

    required_columns = ["TV", "Radio", "Newspaper", "Sales"]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        print("\nERROR: Required columns are missing:")
        print(missing_columns)
        print("\nYour advertising.csv must contain:")
        print(required_columns)
        sys.exit(1)

    # Convert required columns to numbers
    for col in required_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove invalid rows
    before = len(df)
    df = df.dropna(subset=required_columns).reset_index(drop=True)
    removed = before - len(df)

    if removed > 0:
        print(f"\nRemoved {removed} invalid row(s).")

    if len(df) < 10:
        print("\nERROR: Not enough valid rows to train the model.")
        sys.exit(1)

    print("\n============================================")
    print("DATA LOADED SUCCESSFULLY")
    print("============================================")
    print(f"Rows    : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}")

    print("\nFirst 5 rows:")
    print(df.head())

    return df


# ============================================================
# 2. DATA CHECK
# ============================================================

def check_data(df):
    print("\n============================================")
    print("DATA CHECK")
    print("============================================")

    print("\nMissing values:")
    print(df[["TV", "Radio", "Newspaper", "Sales"]].isnull().sum())

    print("\nStatistics:")
    print(df[["TV", "Radio", "Newspaper", "Sales"]].describe().round(2))


# ============================================================
# 3. EDA - CORRELATION HEATMAP
# ============================================================

def create_correlation_heatmap(df):
    columns = ["TV", "Radio", "Newspaper", "Sales"]
    correlation = df[columns].corr()

    fig, ax = plt.subplots(figsize=(7, 5))

    image = ax.imshow(correlation, aspect="auto")

    ax.set_xticks(range(len(columns)))
    ax.set_yticks(range(len(columns)))
    ax.set_xticklabels(columns)
    ax.set_yticklabels(columns)

    for i in range(len(columns)):
        for j in range(len(columns)):
            ax.text(
                j,
                i,
                f"{correlation.iloc[i, j]:.2f}",
                ha="center",
                va="center"
            )

    ax.set_title("Correlation Between Ad Spend and Sales")

    fig.colorbar(image, ax=ax)
    plt.tight_layout()

    output = BASE_DIR / "correlation_heatmap.png"
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()

    print(f"\nCreated: {output.name}")


# ============================================================
# 4. EDA - SPEND VS SALES
# ============================================================

def create_spend_vs_sales(df):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    channels = ["TV", "Radio", "Newspaper"]

    for ax, channel in zip(axes, channels):
        ax.scatter(
            df[channel],
            df["Sales"],
            alpha=0.6
        )

        # Regression line
        slope, intercept = np.polyfit(
            df[channel],
            df["Sales"],
            1
        )

        x_values = np.linspace(
            df[channel].min(),
            df[channel].max(),
            100
        )

        y_values = slope * x_values + intercept

        ax.plot(
            x_values,
            y_values,
            linewidth=2
        )

        ax.set_xlabel(f"{channel} Spend")
        ax.set_ylabel("Sales")
        ax.set_title(f"{channel} Spend vs Sales")

    plt.tight_layout()

    output = BASE_DIR / "spend_vs_sales.png"
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()

    print(f"Created: {output.name}")


# ============================================================
# 5. TRAIN MODELS
# ============================================================

def train_models(X_train, y_train):

    linear_model = LinearRegression()
    linear_model.fit(X_train, y_train)

    random_forest = RandomForestRegressor(
        n_estimators=200,
        random_state=RANDOM_STATE
    )

    random_forest.fit(X_train, y_train)

    return linear_model, random_forest


# ============================================================
# 6. EVALUATE MODEL
# ============================================================

def evaluate_model(model, X_test, y_test, model_name):

    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    print("\n--------------------------------------------")
    print(model_name)
    print("--------------------------------------------")
    print(f"R2 Score : {r2:.4f}")
    print(f"RMSE     : {rmse:.4f}")
    print(f"MAE      : {mae:.4f}")

    return predictions, r2, rmse, mae


# ============================================================
# 7. FEATURE IMPORTANCE
# ============================================================

def create_feature_importance(random_forest):

    channels = ["TV", "Radio", "Newspaper"]

    importance = random_forest.feature_importances_

    feature_df = pd.DataFrame({
        "Channel": channels,
        "Importance": importance
    })

    # Highest importance first for the CSV
    feature_df = feature_df.sort_values(
        "Importance",
        ascending=False
    ).reset_index(drop=True)

    # Power BI-ready CSV
    output_csv = BASE_DIR / "bi_feature_importance.csv"
    feature_df.to_csv(output_csv, index=False)

    print("\n============================================")
    print("FEATURE IMPORTANCE")
    print("============================================")
    print(feature_df.to_string(index=False))

    print(f"\nCreated: {output_csv.name}")

    return feature_df


# ============================================================
# 8. POWER BI-STYLE FEATURE IMPORTANCE CHART
# ============================================================

def create_powerbi_style_chart(feature_df):

    # Sort ascending because barh draws the first item at bottom.
    # This makes the largest bar appear at the top.
    chart_df = feature_df.sort_values(
        "Importance",
        ascending=True
    )

    fig, ax = plt.subplots(figsize=(6, 3.5))

    ax.barh(
        chart_df["Channel"],
        chart_df["Importance"],
        color="#2272C9",
        height=0.5
    )

    # 0% to 100%
    ax.set_xlim(0, 1)

    ax.xaxis.set_major_formatter(
        mticker.PercentFormatter(xmax=1)
    )

    # Vertical gridlines only
    ax.xaxis.grid(
        True,
        color="#E6E6E6",
        linewidth=0.8
    )

    ax.yaxis.grid(False)
    ax.set_axisbelow(True)

    # Remove borders
    for spine in [
        "top",
        "right",
        "left",
        "bottom"
    ]:
        ax.spines[spine].set_visible(False)

    ax.tick_params(
        left=False,
        bottom=False
    )

    ax.set_xlabel("")
    ax.set_ylabel("")

    plt.tight_layout()

    output = BASE_DIR / "feature_importance.png"
    plt.savefig(output, dpi=150, bbox_inches="tight")

    print(f"Created: {output.name}")

    # Show in VS Code / Python output
    plt.show()
    plt.close()


# ============================================================
# 9. ACTUAL VS PREDICTED
# ============================================================

def create_actual_vs_predicted(y_test, rf_predictions):

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.scatter(
        y_test,
        rf_predictions,
        alpha=0.6
    )

    minimum = min(
        y_test.min(),
        rf_predictions.min()
    )

    maximum = max(
        y_test.max(),
        rf_predictions.max()
    )

    ax.plot(
        [minimum, maximum],
        [minimum, maximum],
        "--",
        linewidth=2
    )

    ax.set_xlabel("Actual Sales")
    ax.set_ylabel("Predicted Sales")
    ax.set_title("Random Forest: Actual vs Predicted Sales")

    plt.tight_layout()

    output = BASE_DIR / "actual_vs_predicted.png"
    plt.savefig(output, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()

    print(f"Created: {output.name}")


# ============================================================
# 10. POWER BI PREDICTIONS CSV
# ============================================================

def create_predictions_csv(
    X_test,
    y_test,
    linear_predictions,
    rf_predictions
):

    result = X_test.copy()

    result["Actual_Sales"] = y_test.values

    result["Predicted_Sales_Linear"] = (
        linear_predictions
    )

    result["Predicted_Sales_RF"] = (
        rf_predictions
    )

    result["Residual_RF"] = (
        result["Actual_Sales"]
        - result["Predicted_Sales_RF"]
    )

    output = BASE_DIR / "bi_predictions.csv"

    result.to_csv(
        output,
        index=False
    )

    print(f"Created: {output.name}")


# ============================================================
# 11. POWER BI MODEL METRICS CSV
# ============================================================

def create_metrics_csv(
    linear_r2,
    linear_rmse,
    linear_mae,
    rf_r2,
    rf_rmse,
    rf_mae
):

    metrics = pd.DataFrame({
        "Model": [
            "Linear Regression",
            "Random Forest"
        ],
        "R2": [
            linear_r2,
            rf_r2
        ],
        "RMSE": [
            linear_rmse,
            rf_rmse
        ],
        "MAE": [
            linear_mae,
            rf_mae
        ]
    })

    output = BASE_DIR / "bi_model_metrics.csv"

    metrics.to_csv(
        output,
        index=False
    )

    print(f"Created: {output.name}")


# ============================================================
# 12. CHANNEL SPEND CSV
# ============================================================

def create_channel_spend_csv(df):

    channel_spend = pd.DataFrame({
        "Channel": [
            "TV",
            "Radio",
            "Newspaper"
        ],
        "Total_Spend": [
            df["TV"].sum(),
            df["Radio"].sum(),
            df["Newspaper"].sum()
        ],
        "Average_Spend": [
            df["TV"].mean(),
            df["Radio"].mean(),
            df["Newspaper"].mean()
        ]
    })

    output = BASE_DIR / "bi_channel_spend.csv"

    channel_spend.to_csv(
        output,
        index=False
    )

    print(f"Created: {output.name}")


# ============================================================
# 13. BUSINESS INSIGHT
# ============================================================

def show_business_insight(feature_df):

    top_channel = feature_df.iloc[0]["Channel"]
    top_importance = feature_df.iloc[0]["Importance"] * 100

    print("\n============================================")
    print("BUSINESS INSIGHT")
    print("============================================")

    print(
        f"{top_channel} is the most important advertising "
        f"channel according to the Random Forest model."
    )

    print(
        f"Feature importance: {top_importance:.2f}%"
    )


# ============================================================
# 14. NEW SALES PREDICTION
# ============================================================

def predict_new_sales(
    random_forest,
    tv,
    radio,
    newspaper
):

    new_data = pd.DataFrame({
        "TV": [tv],
        "Radio": [radio],
        "Newspaper": [newspaper]
    })

    prediction = random_forest.predict(
        new_data
    )[0]

    print("\n============================================")
    print("NEW SALES PREDICTION")
    print("============================================")

    print(f"TV Spend        : {tv}")
    print(f"Radio Spend     : {radio}")
    print(f"Newspaper Spend : {newspaper}")
    print(f"Predicted Sales : {prediction:.2f}")


# ============================================================
# 15. CREATE COMBINED DASHBOARD IMAGE
# ============================================================

def create_dashboard_summary():

    image_names = [
        "correlation_heatmap.png",
        "spend_vs_sales.png",
        "feature_importance.png",
        "actual_vs_predicted.png"
    ]

    titles = [
        "Correlation",
        "Spend vs Sales",
        "Feature Importance",
        "Actual vs Predicted"
    ]

    image_paths = [
        BASE_DIR / name
        for name in image_names
    ]

    # Make sure all images exist
    for path in image_paths:
        if not path.exists():
            print(
                f"\nWarning: {path.name} was not found. "
                "Dashboard image was not created."
            )
            return

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 10)
    )

    for ax, path, title in zip(
        axes.flat,
        image_paths,
        titles
    ):

        image = plt.imread(path)

        ax.imshow(image)
        ax.axis("off")
        ax.set_title(
            title,
            fontsize=12,
            fontweight="bold"
        )

    plt.tight_layout()

    output = BASE_DIR / "dashboard_summary.png"

    plt.savefig(
        output,
        dpi=150,
        bbox_inches="tight"
    )

    print(f"Created: {output.name}")

    plt.show()
    plt.close()


# ============================================================
# 16. MAIN PROGRAM
# ============================================================

def main():

    print("\n")
    print("============================================")
    print("       SALES PREDICTION PROJECT")
    print("       POWER BI READY VERSION")
    print("============================================")

    # Load data
    df = load_data()

    # Check data
    check_data(df)

    # Create EDA charts
    create_correlation_heatmap(df)
    create_spend_vs_sales(df)

    # Inputs and target
    X = df[
        [
            "TV",
            "Radio",
            "Newspaper"
        ]
    ]

    y = df["Sales"]

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE
    )

    print("\n============================================")
    print("MODEL TRAINING")
    print("============================================")

    # Train models
    linear_model, random_forest = train_models(
        X_train,
        y_train
    )

    print("Linear Regression: trained")
    print("Random Forest    : trained")

    # Evaluate Linear Regression
    (
        linear_predictions,
        linear_r2,
        linear_rmse,
        linear_mae
    ) = evaluate_model(
        linear_model,
        X_test,
        y_test,
        "LINEAR REGRESSION"
    )

    # Evaluate Random Forest
    (
        rf_predictions,
        rf_r2,
        rf_rmse,
        rf_mae
    ) = evaluate_model(
        random_forest,
        X_test,
        y_test,
        "RANDOM FOREST"
    )

    # Feature importance
    feature_df = create_feature_importance(
        random_forest
    )

    # Power BI-style chart
    create_powerbi_style_chart(
        feature_df
    )

    # Actual vs predicted chart
    create_actual_vs_predicted(
        y_test,
        rf_predictions
    )

    # Power BI CSV files
    create_predictions_csv(
        X_test,
        y_test,
        linear_predictions,
        rf_predictions
    )

    create_metrics_csv(
        linear_r2,
        linear_rmse,
        linear_mae,
        rf_r2,
        rf_rmse,
        rf_mae
    )

    create_channel_spend_csv(df)

    # Business insight
    show_business_insight(feature_df)

    # Example prediction
    predict_new_sales(
        random_forest,
        tv=150,
        radio=25,
        newspaper=10
    )

    # Combined dashboard
    create_dashboard_summary()

    # Final message
    print("\n")
    print("============================================")
    print("             PROJECT COMPLETED")
    print("============================================")

    print("\nGenerated files:")

    files = [
        "correlation_heatmap.png",
        "spend_vs_sales.png",
        "feature_importance.png",
        "actual_vs_predicted.png",
        "dashboard_summary.png",
        "bi_feature_importance.csv",
        "bi_predictions.csv",
        "bi_model_metrics.csv",
        "bi_channel_spend.csv"
    ]

    for file in files:
        print("✓", file)

    print("\nPower BI:")
    print("Import bi_feature_importance.csv")
    print("Use Channel on Y-axis")
    print("Use Importance on X-axis")
    print("Format Importance as Percentage")
    print("Set X-axis from 0 to 1")
    print("Sort Importance ascending")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    main()
