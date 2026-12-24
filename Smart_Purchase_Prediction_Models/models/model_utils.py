from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_DIR / "data" / "ML - Data Project.xlsx"
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def _require_columns(frame, required, sheet_name):
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing columns in {sheet_name}: {missing}")


def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Data file not found: {DATA_FILE}")

    customers = pd.read_excel(DATA_FILE, sheet_name="v2_customers")
    orders = pd.read_excel(DATA_FILE, sheet_name="v2_orders")
    items = pd.read_excel(DATA_FILE, sheet_name="v2_order_items")
    products = pd.read_excel(DATA_FILE, sheet_name="v2_products")
    categories = pd.read_excel(DATA_FILE, sheet_name="v2_categories")

    _require_columns(customers, ["customer_id", "gender", "age", "signup_date"], "v2_customers")
    _require_columns(orders, ["order_id", "order_date", "total_amount", "customer_id"], "v2_orders")
    _require_columns(items, ["order_item_id", "order_id", "product_id", "quantity", "unit_price", "Total"], "v2_order_items")
    _require_columns(products, ["product_id", "category_id", "price"], "v2_products")
    _require_columns(categories, ["category_id", "category_name"], "v2_categories")

    customers["customer_id"] = pd.to_numeric(customers["customer_id"], errors="coerce")
    customers["signup_date"] = pd.to_datetime(customers["signup_date"], errors="coerce")
    customers["age"] = pd.to_numeric(customers["age"], errors="coerce")
    orders["order_id"] = pd.to_numeric(orders["order_id"], errors="coerce")
    orders["customer_id"] = pd.to_numeric(orders["customer_id"], errors="coerce")
    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")
    orders["total_amount"] = pd.to_numeric(orders["total_amount"], errors="coerce")
    items["order_id"] = pd.to_numeric(items["order_id"], errors="coerce")
    items["product_id"] = pd.to_numeric(items["product_id"], errors="coerce")
    items["quantity"] = pd.to_numeric(items["quantity"], errors="coerce")
    items["unit_price"] = pd.to_numeric(items["unit_price"], errors="coerce")
    items["Total"] = pd.to_numeric(items["Total"], errors="coerce")
    products["product_id"] = pd.to_numeric(products["product_id"], errors="coerce")
    products["category_id"] = pd.to_numeric(products["category_id"], errors="coerce")
    products["price"] = pd.to_numeric(products["price"], errors="coerce")

    customers = customers.dropna(subset=["customer_id"]).copy()
    orders = orders.dropna(subset=["customer_id", "order_id", "order_date"]).copy()
    items = items.dropna(subset=["order_id", "product_id", "quantity"]).copy()
    products = products.dropna(subset=["product_id"]).copy()

    orders["month"] = orders["order_date"].dt.to_period("M").dt.to_timestamp()
    items = items.merge(
        orders[["order_id", "customer_id", "order_date", "month"]],
        on="order_id",
        how="inner",
    )
    items["Total"] = items["Total"].fillna(items["quantity"] * items["unit_price"])
    items = items.merge(
        products[["product_id", "category_id", "price"]],
        on="product_id",
        how="left",
    )
    return customers, orders, items, products, categories


def customer_snapshot_features(customers, orders, items, cutoff):
    cutoff = pd.Timestamp(cutoff)
    start_1 = cutoff
    start_3 = cutoff - pd.DateOffset(months=2)
    start_6 = cutoff - pd.DateOffset(months=5)
    old_orders = orders[orders["month"] <= cutoff]
    old_items = items[items["month"] <= cutoff]
    active_customers = customers[
        customers["signup_date"].isna() | (customers["signup_date"] <= cutoff)
    ].copy()
    ids = active_customers["customer_id"].dropna().astype(int)
    result = pd.DataFrame(index=ids)
    result.index.name = "customer_id"

    def add_window(label, start):
        window_orders = old_orders[old_orders["month"] >= start]
        window_items = old_items[old_items["month"] >= start]
        order_group = window_orders.groupby("customer_id").agg(
            **{
                f"orders_{label}": ("order_id", "nunique"),
                f"spend_orders_{label}": ("total_amount", "sum"),
                f"avg_order_{label}": ("total_amount", "mean"),
            }
        )
        item_group = window_items.groupby("customer_id").agg(
            **{
                f"quantity_{label}": ("quantity", "sum"),
                f"unique_products_{label}": ("product_id", "nunique"),
                f"avg_unit_price_{label}": ("unit_price", "mean"),
            }
        )
        return order_group.join(item_group, how="outer")

    for label, start in [("1m", start_1), ("3m", start_3), ("6m", start_6)]:
        result = result.join(add_window(label, start), how="left")

    all_orders = old_orders.groupby("customer_id").agg(
        total_orders=("order_id", "nunique"),
        lifetime_spending=("total_amount", "sum"),
        avg_order_value=("total_amount", "mean"),
        last_order_date=("order_date", "max"),
        first_order_date=("order_date", "min"),
    )
    all_items = old_items.groupby("customer_id").agg(
        total_quantity=("quantity", "sum"),
        unique_products=("product_id", "nunique"),
        unique_categories=("category_id", "nunique"),
        total_item_lines=("order_item_id", "count"),
        avg_unit_price=("unit_price", "mean"),
    )
    result = result.join(all_orders, how="left").join(all_items, how="left")
    month_end = cutoff + pd.offsets.MonthEnd(0)
    result["days_since_last_order"] = (month_end - result["last_order_date"]).dt.days
    signup = active_customers.set_index("customer_id").reindex(result.index)["signup_date"]
    result["customer_tenure_days"] = (month_end - signup).dt.days
    result = result.drop(columns=["last_order_date", "first_order_date"], errors="ignore")
    result = result.replace([np.inf, -np.inf], np.nan).fillna(0)
    return result.reset_index()


def monthly_range(orders):
    return [pd.Timestamp(month) for month in sorted(orders["month"].dropna().unique())]


def save_evaluation(filename, lines):
    path = OUTPUT_DIR / filename
    path.write_text("\n".join(str(line) for line in lines) + "\n", encoding="utf-8")
    return path
