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
    from .model_utils import OUTPUT_DIR, load_data, monthly_range, save_evaluation
except ImportError:
    from model_utils import OUTPUT_DIR, load_data, monthly_range, save_evaluation


def build_product_purchase_pairs(
    customers,
    items,
    products_base,
    target_month,
    customer_ids=None,
):
    cutoff = pd.Timestamp(target_month) - pd.DateOffset(months=1)
    active = customers[
        customers["signup_date"].isna() | (customers["signup_date"] <= cutoff)
    ]
    if customer_ids is None:
        selected_ids = active["customer_id"].dropna().astype(int).tolist()
    else:
        selected_ids = [
            int(customer_id)
            for customer_id in customer_ids
            if int(customer_id) in set(active["customer_id"].dropna().astype(int))
        ]
    if not selected_ids:
        return pd.DataFrame()

    old_items = items[items["month"] <= cutoff]
    customer_hist = old_items.groupby("customer_id").agg(
        customer_total_qty=("quantity", "sum"),
        customer_total_spend=("Total", "sum"),
        customer_unique_products=("product_id", "nunique"),
        customer_order_lines=("order_item_id", "count"),
    )
    pair_hist = old_items.groupby(["customer_id", "product_id"]).agg(
        pair_previous_qty=("quantity", "sum"),
        pair_previous_lines=("order_item_id", "count"),
        pair_last_purchase=("order_date", "max"),
    ).reset_index()
    pair_hist["pair_recency_days"] = (
        cutoff + pd.offsets.MonthEnd(0) - pair_hist["pair_last_purchase"]
    ).dt.days
    pair_hist = pair_hist.drop(columns="pair_last_purchase")
    product_hist = old_items.groupby("product_id").agg(
        product_previous_qty=("quantity", "sum"),
        product_previous_customers=("customer_id", "nunique"),
    )

    pairs = pd.MultiIndex.from_product(
        [selected_ids, products_base["product_id"].astype(int)],
        names=["customer_id", "product_id"],
    ).to_frame(index=False)
    pairs = pairs.merge(products_base, on="product_id", how="left")
    pairs = pairs.merge(customer_hist.reset_index(), on="customer_id", how="left")
    pairs = pairs.merge(pair_hist, on=["customer_id", "product_id"], how="left")
    pairs = pairs.merge(product_hist, on="product_id", how="left")
    pairs = pairs.fillna(0)
    pairs["month_number"] = pd.Timestamp(target_month).month
    pairs["is_summer"] = int(pd.Timestamp(target_month).month in [6, 7, 8])
    pairs["is_winter"] = int(pd.Timestamp(target_month).month in [12, 1, 2])
    return pairs


def prepare_product_purchase_features(
    customers,
    items,
    products_base,
    customer_id,
    product_id,
    target_month,
):
    pairs = build_product_purchase_pairs(
        customers,
        items,
        products_base,
        target_month,
        customer_ids=[customer_id],
    )
    if pairs.empty:
        raise ValueError("Customer is not active for the prediction month.")
    row = pairs[pairs["product_id"] == int(product_id)]
    if row.empty:
        raise ValueError("Product ID does not exist in the prediction data.")
    return row


def train_product_purchase_model():
    customers, orders, items, products, _ = load_data()
    months = monthly_range(orders)
    products_base = products[["product_id", "category_id", "price"]].copy()
    products_base["price"] = pd.to_numeric(
        products_base["price"], errors="coerce"
    ).fillna(0)

    frames_train, frames_test = [], []
    test_months = set(months[-6:])
    for target_month in months[1:]:
        pairs = build_product_purchase_pairs(
            customers,
            items,
            products_base,
            target_month,
        )
        if pairs.empty:
            continue
        bought = items[items["month"] == target_month].groupby(
            ["customer_id", "product_id"]
        )["quantity"].sum()
        pair_index = pd.MultiIndex.from_arrays(
            [pairs["customer_id"].astype(int), pairs["product_id"].astype(int)]
        )
        pairs["will_buy_product"] = pair_index.isin(bought.index).astype(int)
        if target_month in test_months:
            frames_test.append(pairs)
        else:
            positive = pairs[pairs["will_buy_product"] == 1]
            negative = pairs[pairs["will_buy_product"] == 0]
            if len(positive):
                negative_count = min(len(negative), len(positive) * 4)
                negative_sample = negative.sample(n=negative_count, random_state=42)
                frames_train.append(
                    pd.concat([positive, negative_sample], ignore_index=True)
                )

    train = pd.concat(frames_train, ignore_index=True)
    test = pd.concat(frames_test, ignore_index=True)
    feature_columns = [
        column
        for column in train.columns
        if column not in ["customer_id", "product_id", "will_buy_product"]
    ]
    X_train, y_train = train[feature_columns], train["will_buy_product"]
    X_test, y_test = test[feature_columns], test["will_buy_product"]

    model = RandomForestClassifier(
        n_estimators=140,
        max_depth=18,
        min_samples_leaf=3,
        max_features="sqrt",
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
        "test_months": [str(month)[:10] for month in sorted(test_months)],
    }

    model_file = OUTPUT_DIR / "product_purchase_model.pkl"
    joblib.dump(
        {
            "model": model,
            "feature_columns": feature_columns,
            "products": products_base.to_dict(orient="records"),
            "description": "Predicts whether a customer buys a selected product next month.",
            "evaluation": evaluation,
        },
        model_file,
    )
    save_evaluation(
        "product_purchase_evaluation.txt",
        [
            "Model: Customer-Product Purchase Classification",
            f"Training rows (sampled): {len(train)}",
            f"Testing rows (all pairs): {len(test)}",
            f"Test months: {[str(month)[:10] for month in sorted(test_months)]}",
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
    print("===== Product Purchase Model =====")
    print(f"Train rows: {len(train)} | Test rows: {len(test)}")
    print(f"Accuracy: {accuracy:.2%} | ROC-AUC: {auc:.4f}")
    print("Saved:", model_file)


if __name__ == "__main__":
    train_product_purchase_model()
