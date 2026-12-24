import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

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


def build_next_purchase_data(customers, orders, items):
    months = monthly_range(orders)
    rows = []
    for cutoff in months[:-1]:
        target_month = cutoff + pd.DateOffset(months=1)
        features = customer_snapshot_features(customers, orders, items, cutoff)
        bought_ids = set(
            orders.loc[orders["month"] == target_month, "customer_id"].astype(int)
        )
        features["target_month"] = target_month
        features["will_buy"] = features["customer_id"].isin(bought_ids).astype(int)
        rows.append(features)
    data = pd.concat(rows, ignore_index=True)
    feature_columns = [
        column
        for column in data.columns
        if column not in ["customer_id", "target_month", "will_buy"]
    ]
    return data, feature_columns


def train_next_purchase_model():
    customers, orders, items, _, _ = load_data()
    data, feature_columns = build_next_purchase_data(customers, orders, items)
    last_months = sorted(data["target_month"].unique())[-6:]
    train = data[~data["target_month"].isin(last_months)]
    test = data[data["target_month"].isin(last_months)]
    X_train, y_train = train[feature_columns], train["will_buy"]
    X_test, y_test = test[feature_columns], test["will_buy"]

    model = RandomForestClassifier(
        n_estimators=250,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    auc = roc_auc_score(y_test, probabilities)
    report = classification_report(y_test, predictions, zero_division=0)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    evaluation = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(auc),
        "confusion_matrix": matrix.tolist(),
        "labels": [0, 1],
        "training_rows": int(len(train)),
        "testing_rows": int(len(test)),
        "test_months": [str(month)[:10] for month in last_months],
    }

    model_file = OUTPUT_DIR / "next_purchase_model.pkl"
    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "description": "Predicts whether a customer buys in the following month.",
            "evaluation": evaluation,
        },
        model_file,
    )
    save_evaluation(
        "next_purchase_evaluation.txt",
        [
            "Model: Next Month Purchase Classification",
            f"Training rows: {len(train)}",
            f"Testing rows: {len(test)}",
            f"Test target months: {[str(month)[:10] for month in last_months]}",
            f"Accuracy: {accuracy:.4f}",
            f"Precision: {precision:.4f}",
            f"Recall: {recall:.4f}",
            f"F1: {f1:.4f}",
            f"ROC-AUC: {auc:.4f}",
            "Classification report:",
            report,
            "Confusion matrix (labels 0, 1):",
            matrix,
        ],
    )
    saved = joblib.load(model_file)
    saved["model"].predict(X_test.iloc[[0]][saved["feature_columns"]])
    print("===== Next Purchase Model =====")
    print(f"Rows: train={len(train)}, test={len(test)} | Features: {len(feature_columns)}")
    print(f"Accuracy: {accuracy:.2%} | ROC-AUC: {auc:.4f}")
    print("Saved:", model_file)


if __name__ == "__main__":
    train_next_purchase_model()
