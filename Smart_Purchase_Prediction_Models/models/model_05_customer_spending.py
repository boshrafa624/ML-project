import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from .model_utils import (
        OUTPUT_DIR,
        customer_snapshot_features,
        load_data,
        monthly_range,
        save_evaluation,
    )
except ImportError:
    from model_utils import (
        OUTPUT_DIR,
        customer_snapshot_features,
        load_data,
        monthly_range,
        save_evaluation,
    )


def build_customer_spending_data(customers, orders, items):
    frames = []
    for cutoff in monthly_range(orders)[:-1]:
        target_month = cutoff + pd.DateOffset(months=1)
        features = customer_snapshot_features(customers, orders, items, cutoff)
        target_spending = orders[orders["month"] == target_month].groupby(
            "customer_id"
        )["total_amount"].sum()
        features["next_month_spending"] = features["customer_id"].map(
            target_spending
        ).fillna(0)
        features["target_month"] = target_month
        frames.append(features)
    data = pd.concat(frames, ignore_index=True)
    feature_columns = [
        column
        for column in data.columns
        if column not in ["customer_id", "target_month", "next_month_spending"]
    ]
    return data, feature_columns


def train_customer_spending_model():
    customers, orders, items, _, _ = load_data()
    data, feature_columns = build_customer_spending_data(customers, orders, items)
    last_months = sorted(data["target_month"].unique())[-6:]
    train = data[~data["target_month"].isin(last_months)]
    test = data[data["target_month"].isin(last_months)]
    X_train, y_train = train[feature_columns], train["next_month_spending"]
    X_test, y_test = test[feature_columns], test["next_month_spending"]

    model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=3,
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

    model_file = OUTPUT_DIR / "customer_spending_model.pkl"
    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "description": "Predicts a customer's total order value in the following month.",
            "evaluation": evaluation,
        },
        model_file,
    )
    save_evaluation(
        "customer_spending_evaluation.txt",
        [
            "Model: Customer Next-Month Spending Regression",
            f"Training rows: {len(train)}",
            f"Testing rows: {len(test)}",
            f"Test months: {[str(month)[:10] for month in last_months]}",
            f"MAE: {mae:.4f}",
            f"RMSE: {rmse:.4f}",
            f"R2: {r2:.4f}",
            f"Actual mean spending: {y_test.mean():.4f}",
            f"Predicted mean spending: {predictions.mean():.4f}",
        ],
    )
    saved = joblib.load(model_file)
    saved["model"].predict(X_test.iloc[[0]][saved["feature_columns"]])
    print("===== Customer Spending Model =====")
    print(f"Rows: train={len(train)}, test={len(test)}")
    print(f"MAE: {mae:.3f} | RMSE: {rmse:.3f} | R2: {r2:.4f}")
    print("Saved:", model_file)


if __name__ == "__main__":
    train_customer_spending_model()
