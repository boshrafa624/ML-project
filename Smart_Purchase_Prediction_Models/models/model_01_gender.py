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
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

try:
    from .model_utils import OUTPUT_DIR, load_data, save_evaluation
except ImportError:
    from model_utils import OUTPUT_DIR, load_data, save_evaluation


def build_gender_features(customers, orders, items, products, categories):
    detail_columns = ["order_id", "order_date", "total_amount"]
    if "customer_id" not in items.columns:
        detail_columns.append("customer_id")
    details = items.merge(
        orders[detail_columns],
        on="order_id",
        how="inner",
    )
    if "category_id" not in details.columns:
        details = details.merge(
            products[["product_id", "category_id"]],
            on="product_id",
            how="left",
        )
    details = details.merge(
        categories[["category_id", "category_name"]],
        on="category_id",
        how="left",
    )

    order_features = orders.groupby("customer_id").agg(
        total_orders=("order_id", "nunique"),
        avg_order_value=("total_amount", "mean"),
        max_order_value=("total_amount", "max"),
        min_order_value=("total_amount", "min"),
        first_order=("order_date", "min"),
        last_order=("order_date", "max"),
    )
    item_source = items
    if "customer_id" not in item_source.columns:
        item_source = items.merge(
            orders[["order_id", "customer_id"]],
            on="order_id",
            how="inner",
        )
    item_features = item_source.groupby("customer_id").agg(
        total_quantity=("quantity", "sum"),
        total_spending=("Total", "sum"),
        unique_products=("product_id", "nunique"),
        total_item_lines=("order_item_id", "count"),
        avg_unit_price=("unit_price", "mean"),
    )
    category_features = details.pivot_table(
        index="customer_id",
        columns="category_name",
        values="Total",
        aggfunc="sum",
        fill_value=0,
    )
    category_features.columns = [f"spend_{name}" for name in category_features.columns]

    features = order_features.join(item_features)
    features["active_days"] = (features["last_order"] - features["first_order"]).dt.days
    features = features.drop(columns=["first_order", "last_order"])
    features = features.join(category_features, how="left").fillna(0)
    return features


def train_gender_model():
    customers, orders, items, products, categories = load_data()
    features = build_gender_features(customers, orders, items, products, categories)
    targets = customers.set_index("customer_id").loc[features.index, "gender"]
    feature_columns = list(features.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        targets,
        test_size=0.20,
        random_state=42,
        stratify=targets,
    )
    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, average="weighted", zero_division=0)
    recall = recall_score(y_test, predictions, average="weighted", zero_division=0)
    f1 = f1_score(y_test, predictions, average="weighted", zero_division=0)
    auc = roc_auc_score(y_test, probabilities)
    report = classification_report(y_test, predictions, zero_division=0)
    matrix = confusion_matrix(y_test, predictions, labels=model.classes_)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, features, targets, cv=cv, scoring="accuracy", n_jobs=-1)
    evaluation = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(auc),
        "confusion_matrix": matrix.tolist(),
        "labels": [str(label) for label in model.classes_],
        "cv_accuracy_mean": float(cv_scores.mean()),
        "cv_accuracy_scores": cv_scores.tolist(),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
    }
    model_file = OUTPUT_DIR / "gender_model.pkl"
    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "description": "Predicts customer gender using purchase-history features.",
            "evaluation": evaluation,
        },
        model_file,
    )
    save_evaluation(
        "evaluation.txt",
        [
            f"Customers used: {len(features)}",
            f"Feature count: {features.shape[1]}",
            f"Accuracy: {accuracy:.4f}",
            f"Precision (weighted): {precision:.4f}",
            f"Recall (weighted): {recall:.4f}",
            f"F1 (weighted): {f1:.4f}",
            f"ROC-AUC: {auc:.4f}",
            f"5-Fold CV mean: {cv_scores.mean():.4f}",
            f"5-Fold CV scores: {cv_scores}",
            "Classification report:",
            report,
            "Confusion matrix:",
            matrix,
        ],
    )

    saved = joblib.load(model_file)
    sample = X_test.iloc[[0]][saved["feature_columns"]]
    saved["model"].predict(sample)
    print("===== Gender Model =====")
    print(f"Customers: {len(features)} | Features: {len(feature_columns)}")
    print(f"Accuracy: {accuracy:.2%} | ROC-AUC: {auc:.4f}")
    print("Saved:", model_file)


if __name__ == "__main__":
    train_gender_model()
