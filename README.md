# House Price Prediction — Linear Regression

Predicting residential property sale prices (`SalePrice`) on the Ames Housing dataset using Linear Regression in Python.

## Overview
- **Dataset:** Ames Housing (`data/train.csv`, 1,460 raw rows -> 1,338 cleaned rows)
- **Preprocessing:** Missing value imputation (`None` for structural absence features such as `PoolQC`, `Alley`, `Fence`, `FireplaceQu`; neighborhood-level median imputation for `LotFrontage`)
- **Feature Engineering:** Created `TotalSF`, `HouseAge`, and `TotalBathrooms`, and applied a log transformation to `SalePrice` (`np.log`) to handle right-skewed property prices
- **Tools:** `pandas`, `NumPy`, `scikit-learn`, `Matplotlib`, `seaborn`

## Model Performance (80/20 Train-Test Split)

| Model | Features | R² | RMSE | MAE |
|---|---|---|---|---|
| Baseline Linear Regression | `OverallQual` | 0.6053 | \$41,097 | \$31,365 |
| Core Log-Linear Regression | 5 core features | 0.7977 | \$29,419 | \$20,453 |
| **Engineered Log-Linear Regression** | **7 engineered + core features** | **0.8169** | **\$27,995** | **\$19,569** |

## Project Structure
```
house-price-prediction/
├── data/train.csv
├── images/
│   ├── actual_vs_predicted.png
│   └── correlation_heatmap.png
├── notebooks/house_price_prediction.ipynb
├── src/train.py
└── requirements.txt
```

## Run Locally
```bash
pip install -r requirements.txt
python src/train.py
```

## Visualizations
![Correlation Heatmap](images/correlation_heatmap.png)
![Actual vs Predicted](images/actual_vs_predicted.png)
