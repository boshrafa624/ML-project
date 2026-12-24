import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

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


def train_age_model():
    customers, orders, items, _, _ = load_data()
    latest_month = max(monthly_range(orders))
    features = customer_snapshot_features(customers, orders, items, latest_month)
    features = features.set_index("customer_id")
    targets = customers.set_index("customer_id")["age"]
    valid_ids = features.index.intersection(targets.dropna().index)
    features = features.loc[valid_ids]
    targets = targets.loc[valid_ids]
    feature_columns = list(features.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        targets,
        test_size=0.20,
        random_state=42,
    )
    model = RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        max_features=0.9,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)
    evaluation = {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
    }

    model_file = OUTPUT_DIR / "age_model.pkl"
    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "description": "Estimates customer age using purchase-history features.",
            "evaluation": evaluation,
        },
        model_file,
    )
    save_evaluation(
        "age_evaluation.txt",
        [
            "Model: Customer Age Regression",
            f"Customers: {len(features)}",
            f"Training customers: {len(X_train)}",
            f"Testing customers: {len(X_test)}",
            f"MAE (years): {mae:.4f}",
            f"RMSE (years): {rmse:.4f}",
            f"R2: {r2:.4f}",
        ],
    )
    saved = joblib.load(model_file)
    saved["model"].predict(X_test.iloc[[0]][saved["feature_columns"]])
    print("===== Customer Age Model =====")
    print(f"Customers: {len(features)} | Features: {len(feature_columns)}")
    print(f"MAE: {mae:.2f} years | RMSE: {rmse:.2f} | R2: {r2:.4f}")
    print("Saved:", model_file)


if __name__ == "__main__":
    train_age_model()
