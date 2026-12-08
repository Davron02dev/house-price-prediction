"""House Price Prediction using Linear Regression."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "train.csv"
IMAGES_DIR = BASE_DIR / "images"


def load_and_clean_data(path: Path) -> pd.DataFrame:
    """Load Ames housing dataset and handle missing values."""
    df = pd.read_csv(path)
    none_cols = ["PoolQC", "MiscFeature", "Alley", "Fence", "MasVnrType", "FireplaceQu"]
    for col in none_cols:
        df[col] = df[col].fillna("None")

    df["LotFrontage"] = df.groupby("Neighborhood")["LotFrontage"].transform(
        lambda s: s.fillna(s.median())
    )
    df = df.dropna().drop(columns=["Id"])
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific property features."""
    df = df.copy()
    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["HouseAge"] = df["YrSold"] - df["YearBuilt"]
    df["TotalBathrooms"] = (
        df["FullBath"]
        + 0.5 * df["HalfBath"]
        + df["BsmtFullBath"]
        + 0.5 * df["BsmtHalfBath"]
    )
    return df


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute regression evaluation metrics."""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def main() -> None:
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_and_clean_data(DATA_PATH)
    df = engineer_features(df)

    # Top correlated numeric features
    num_df = df.select_dtypes(include="number")
    top_cols = num_df.corr()["SalePrice"].sort_values(ascending=False).head(8).index

    plt.figure(figsize=(9, 6))
    sns.heatmap(num_df[top_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Top Correlated Features with SalePrice")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()

    # Baseline single-feature model (OverallQual)
    X_base = df[["OverallQual"]]
    y = df["SalePrice"]
    Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(X_base, y, test_size=0.2, random_state=42)
    base_model = LinearRegression().fit(Xb_tr, yb_tr)
    base_metrics = evaluate_predictions(yb_te, base_model.predict(Xb_te))

    # Multi-feature Linear Regression with engineered features and log-transformed target
    features = [
        "OverallQual",
        "GrLivArea",
        "TotalSF",
        "GarageCars",
        "TotalBathrooms",
        "YearBuilt",
        "HouseAge",
    ]
    X = df[features]
    y_log = np.log(df["SalePrice"])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y_log, test_size=0.2, random_state=42)

    model = LinearRegression().fit(X_tr, y_tr)
    pred_price = np.exp(model.predict(X_te))
    actual_price = np.exp(y_te)
    metrics = evaluate_predictions(actual_price, pred_price)

    # Also evaluate core 5-feature log-target model from initial exploration
    core_features = ["GrLivArea", "OverallQual", "GarageCars", "TotalBsmtSF", "YearBuilt"]
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
        df[core_features], y_log, test_size=0.2, random_state=42
    )
    core_model = LinearRegression().fit(Xc_tr, yc_tr)
    core_metrics = evaluate_predictions(np.exp(yc_te), np.exp(core_model.predict(Xc_te)))

    # Actual vs Predicted plot
    plt.figure(figsize=(7, 5))
    plt.scatter(actual_price, pred_price, alpha=0.6, edgecolors="k", linewidth=0.4)
    lims = [actual_price.min(), actual_price.max()]
    plt.plot(lims, lims, "r--", linewidth=1.5, label="Ideal Fit")
    plt.xlabel("Actual SalePrice ($)")
    plt.ylabel("Predicted SalePrice ($)")
    plt.title(f"Actual vs Predicted SalePrice (R² = {metrics['R2']:.4f})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()

    print(f"Cleaned dataset shape: {df.shape}")
    print(f"Baseline (OverallQual only): {base_metrics}")
    print(f"Core 5-feature log-LinearRegression: {core_metrics}")
    print(f"Engineered 7-feature log-LinearRegression: {metrics}")


if __name__ == "__main__":
    main()
