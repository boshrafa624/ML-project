import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from .model_utils import OUTPUT_DIR, load_data, monthly_range, save_evaluation
except ImportError:
    from model_utils import OUTPUT_DIR, load_data, monthly_range, save_evaluation


def build_product_sales_rows(product_info, items, target_month):
    cutoff = pd.Timestamp(target_month) - pd.DateOffset(months=1)
    old = items[items["month"] <= cutoff]
    rows = product_info.copy()
    rows["target_month"] = pd.Timestamp(target_month)
    for window in [1, 3, 6]:
        start = cutoff - pd.DateOffset(months=window - 1)
        history = old[old["month"] >= start].groupby("product_id").agg(
            **{
                f"units_{window}m": ("quantity", "sum"),
                f"orders_{window}m": ("order_id", "nunique"),
                f"customers_{window}m": ("customer_id", "nunique"),
            }
        )
        rows = rows.merge(history, on="product_id", how="left")
    average_price = old.groupby("product_id")["unit_price"].mean().rename(
        "historical_avg_price"
    )
    rows = rows.merge(average_price, on="product_id", how="left")
    rows["month_number"] = pd.Timestamp(target_month).month
    rows["quarter"] = pd.Timestamp(target_month).quarter
    rows["is_summer"] = int(pd.Timestamp(target_month).month in [6, 7, 8])
    rows["is_winter"] = int(pd.Timestamp(target_month).month in [12, 1, 2])
    rows["is_ramadan_period"] = int(pd.Timestamp(target_month).month in [2, 3])
    return rows.replace([np.inf, -np.inf], np.nan).fillna(0)


def prepare_product_sales_features(product_info, items, product_id, target_month):
    rows = build_product_sales_rows(product_info, items, target_month)
    row = rows[rows["product_id"] == int(product_id)]
    if row.empty:
        raise ValueError("Product ID does not exist in the prediction data.")
    return row


def train_product_sales_model():
    _, orders, items, products, _ = load_data()
    months = monthly_range(orders)
    product_info = products[["product_id", "category_id", "price"]].copy()
    product_info["price"] = pd.to_numeric(
        product_info["price"], errors="coerce"
    ).fillna(0)

    frames = []
    for target_month in months[1:]:
        rows = build_product_sales_rows(product_info, items, target_month)
        current = items[items["month"] == target_month]
        target_units = current.groupby("product_id")["quantity"].sum()
        rows["units_sold_next_month"] = rows["product_id"].map(
            target_units
        ).fillna(0)
        frames.append(rows)
    data = pd.concat(frames, ignore_index=True)
    feature_columns = [
        column
        for column in data.columns
        if column not in ["product_id", "target_month", "units_sold_next_month"]
    ]

    last_months = sorted(data["target_month"].unique())[-6:]
    train = data[~data["target_month"].isin(last_months)]
    test = data[data["target_month"].isin(last_months)]
    X_train, y_train = train[feature_columns], train["units_sold_next_month"]
    X_test, y_test = test[feature_columns], test["units_sold_next_month"]
    model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        max_features=0.9,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test).clip(min=0)
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)
    evaluation = {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "training_rows": int(len(train)),
        "testing_rows": int(len(test)),
        "test_months": [str(month)[:10] for month in last_months],
    }

    model_file = OUTPUT_DIR / "product_sales_model.pkl"
    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "products": product_info.to_dict(orient="records"),
            "description": "Predicts units sold for a product in the following month.",
            "evaluation": evaluation,
        },
        model_file,
    )
    save_evaluation(
        "product_sales_evaluation.txt",
        [
            "Model: Product Next-Month Units Regression",
            f"Training rows: {len(train)}",
            f"Testing rows: {len(test)}",
            f"Test months: {[str(month)[:10] for month in last_months]}",
            f"MAE (units): {mae:.4f}",
            f"RMSE (units): {rmse:.4f}",
            f"R2: {r2:.4f}",
        ],
    )
    saved = joblib.load(model_file)
    saved["model"].predict(X_test.iloc[[0]][saved["feature_columns"]])
    print("===== Product Sales Model =====")
    print(f"Rows: train={len(train)}, test={len(test)}")
    print(f"MAE: {mae:.2f} units | RMSE: {rmse:.2f} | R2: {r2:.4f}")
    print("Saved:", model_file)


if __name__ == "__main__":
    train_product_sales_model()
