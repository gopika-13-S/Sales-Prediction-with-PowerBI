# Sales Prediction with Power BI

> A machine-learning workflow that compares predictive models, explains advertising drivers, and prepares business-ready outputs for Power BI analysis.

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Machine Learning](https://img.shields.io/badge/ML-Regression%20%7C%20Random%20Forest-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Power BI](https://img.shields.io/badge/Analytics-Power%20BI-F2C811?logo=powerbi&logoColor=111827)](https://powerbi.microsoft.com/)

## Business question

How can advertising investment across TV, radio, and newspaper channels be used to estimate sales and identify the strongest drivers of performance?

## What this project does

1. Loads advertising-spend and sales data.
2. Explores relationships between channels and sales.
3. Trains Linear Regression and Random Forest models.
4. Compares models using R², RMSE, and MAE.
5. Exports predictions, feature importance, and summary CSVs for Power BI.
6. Visualizes spend, correlation, model performance, and actual-versus-predicted results.

## Tech stack

- Python
- Pandas and NumPy
- Matplotlib
- Scikit-learn
- Power BI

## Run the analysis

```bash
git clone https://github.com/gopika-13-S/Sales-Prediction-with-PowerBI.git
cd Sales-Prediction-with-PowerBI
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install pandas numpy matplotlib scikit-learn
python sales_prediction.py
```

Generated analysis files are available in [`sales excution/`](sales%20excution/).

## Visual outputs

![Actual versus predicted sales](sales%20excution/actual_vs_predicted.png)

![Feature importance](sales%20excution/feature_importance.png)

## Outputs

- Correlation heatmap
- Advertising spend versus sales chart
- Feature-importance analysis
- Actual versus predicted sales
- Model metrics: R², RMSE, and MAE
- CSV outputs ready for Power BI dashboards

## Power BI workflow

Import the generated CSV files from [`sales excution/`](sales%20excution/) into Power BI, then build visuals for channel performance, feature importance, predicted versus actual sales, and model comparison.

## Scope

This is an educational modeling project based on the included dataset. Predictions should be validated with current business data before being used for planning or investment decisions.

## Author

**Gopika S** · [GitHub](https://github.com/gopika-13-S)
