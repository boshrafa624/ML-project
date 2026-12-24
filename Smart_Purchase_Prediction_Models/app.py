import pandas as pd
import streamlit as st

from utils.prediction_utils import (
    MODEL_SPECS,
    actual_age,
    actual_customer_spending,
    actual_gender,
    actual_next_purchase,
    actual_product_purchase,
    actual_product_sales,
    customer_options,
    latest_cutoff,
    load_model,
    load_project_data,
    model_exists,
    next_target_month,
    predict_model,
    prepare_gender_features,
    prepare_product_purchase_features,
    prepare_product_sales_features,
    prepare_snapshot_features,
    product_options,
)


st.set_page_config(
    page_title="التنبؤ الذكي بالمشتريات",
    layout="wide",
)

st.markdown(
    """
    <style>
    html, body, [class*="css"] {
        direction: rtl;
        text-align: right;
    }
    [data-testid="stHeading"],
    [data-testid="stHeading"] *,
    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] *,
    [data-testid="stCaptionContainer"],
    [data-testid="stMetricLabel"],
    [data-testid="stMetricValue"] {
        direction: rtl !important;
        text-align: right !important;
    }
    [data-testid="stHeading"] {
        width: 100%;
        justify-content: flex-start !important;
    }
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 3rem;
        max-width: 1180px;
    }
    #MainMenu, footer {
        visibility: hidden;
    }
    .app-header {
        background: #202326;
        border: 1px solid #383C40;
        border-top: 5px solid #82AE46;
        border-radius: 14px;
        padding: 22px 26px;
        margin-bottom: 16px;
        display: flex;
        align-items: center;
        gap: 18px;
    }
    .app-header h1 {
        color: #9CC95E;
        font-size: 28px;
        margin: 0 0 4px;
    }
    .app-header p {
        color: #B4B9BE;
        margin: 0;
        line-height: 1.8;
    }
    .section-title {
        color: #9CC95E;
        font-weight: 700;
        font-size: 20px;
        margin: 8px 0 12px;
    }
    .prediction-card {
        background: #202326;
        border: 1px solid #383C40;
        border-radius: 14px;
        padding: 18px 20px;
        margin-bottom: 16px;
    }
    .prediction-card h3 {
        color: #9CC95E;
        font-size: 18px;
        margin: 0 0 14px;
    }
    .status-note {
        color: #B4B9BE;
        font-size: 13px;
        margin-top: 8px;
    }
    @media (max-width: 760px) {
        .app-header {
            align-items: flex-start;
            padding: 18px;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


AR_MONTHS = [
    "",
    "يناير",
    "فبراير",
    "مارس",
    "أبريل",
    "مايو",
    "يونيو",
    "يوليو",
    "أغسطس",
    "سبتمبر",
    "أكتوبر",
    "نوفمبر",
    "ديسمبر",
]


@st.cache_data(show_spinner=False)
def get_data():
    return load_project_data()


@st.cache_resource(show_spinner=False)
def get_model(model_key):
    return load_model(model_key)


def format_month(month):
    month = pd.Timestamp(month)
    return f"{AR_MONTHS[month.month]} {month.year}"


def customer_selector(customers, label="اختر الزبون", key_prefix="customer"):
    options = customer_options(customers)
    option_ids = options["customer_id"].astype(int).tolist()
    names = dict(zip(option_ids, options["display_name"]))
    selected = st.selectbox(
        label,
        options=option_ids,
        key=f"{key_prefix}_select",
        index=None,
        placeholder="اختر اسم الزبون",
        format_func=lambda customer_id: (
            f"{names.get(customer_id, '')} - {customer_id}".strip(" -")
        ),
    )
    entered = st.text_input(
        "أو أدخل معرف الزبون",
        key=f"{key_prefix}_entered",
    )
    if entered.strip():
        try:
            entered_id = int(entered.strip())
        except ValueError:
            st.error("معرف الزبون يجب أن يكون رقماً صحيحاً.")
            return None
        if entered_id not in option_ids:
            st.error("معرف الزبون المدخل غير موجود في بيانات Excel.")
            return None
        return entered_id
    if selected is None:
        return None
    return int(selected)


def product_selector(products, label="اختر المنتج", key_prefix="product"):
    options = product_options(products)
    option_ids = options["product_id"].astype(int).tolist()
    names = dict(zip(option_ids, options["display_name"]))
    selected = st.selectbox(
        label,
        options=option_ids,
        key=f"{key_prefix}_select",
        format_func=lambda product_id: (
            f"{product_id} - {names.get(product_id, '')}".strip(" -")
        ),
    )
    entered = st.text_input(
        "أو أدخل معرف المنتج",
        key=f"{key_prefix}_entered",
    )
    if entered.strip():
        try:
            entered_id = int(entered.strip())
        except ValueError:
            st.error("معرف المنتج يجب أن يكون رقماً صحيحاً.")
            return None
        if entered_id not in option_ids:
            st.error("معرف المنتج المدخل غير موجود في بيانات Excel.")
            return None
        return entered_id
    return int(selected)


def model_package(model_key):
    try:
        return get_model(model_key)
    except FileNotFoundError:
        st.error(
            "النموذج المحفوظ غير موجود. يجب تشغيل سكربت التدريب الخاص بهذا النموذج."
        )
        return None
    except Exception:
        st.error("تعذر تحميل النموذج المحفوظ. تحقق من ملف PKL وصحة البيانات.")
        return None


def friendly_prediction_error(error):
    message = str(error)
    if "not exist" in message or "غير موجود" in message:
        return "المعرف المختار غير موجود في بيانات Excel."
    if "no purchase history" in message or "purchase history" in message:
        return "لا يوجد سجل مشتريات كافٍ لهذا الزبون."
    if "missing" in message or "ناقص" in message:
        return "بعض خصائص التنبؤ غير متاحة لهذا السجل."
    return "تعذر تنفيذ التنبؤ. تحقق من اختيار الزبون والمنتج والبيانات المتاحة."


def probability_for_class(result, target_class):
    classes = result.get("classes")
    probabilities = result.get("probabilities")
    if classes is None or probabilities is None:
        return None
    for index, label in enumerate(classes):
        if str(label) == str(target_class):
            return float(probabilities[index])
    return None


def render_probability_chart(result):
    if result.get("probabilities") is None:
        return
    labels = {
        "0": "غير متوقع",
        "1": "متوقع",
    }
    values = {
        labels.get(str(label), str(label)): float(probability)
        for label, probability in zip(result["classes"], result["probabilities"])
    }
    st.write("احتمالات الفئات")
    st.bar_chart(pd.Series(values, name="الاحتمال"))


def render_comparison(
    actual_label,
    actual_value,
    predicted_label,
    predicted_value,
    actual_caption=None,
    predicted_caption=None,
):
    actual_column, predicted_column = st.columns(2)
    actual_column.metric(actual_label, actual_value, border=True)
    predicted_column.metric(predicted_label, predicted_value, border=True)
    if actual_caption:
        actual_column.caption(actual_caption)
    if predicted_caption:
        predicted_column.caption(predicted_caption)


def render_evaluation(package):
    evaluation = package.get("evaluation")
    if not evaluation:
        st.warning("مقاييس التقييم غير متاحة لهذا النموذج المحفوظ.")
        return
    if "accuracy" in evaluation:
        columns = st.columns(5)
        labels = [
            ("accuracy", "الدقة"),
            ("precision", "الدقة الإيجابية"),
            ("recall", "الاسترجاع"),
            ("f1", "مقياس F1"),
            ("roc_auc", "مساحة ROC"),
        ]
        for column, (key, label) in zip(columns, labels):
            if key in evaluation:
                column.metric(label, f"{evaluation[key]:.3f}", border=True)
        matrix = evaluation.get("confusion_matrix")
        labels = evaluation.get("labels")
        if matrix and labels:
            st.write("مصفوفة الالتباس")
            st.table(pd.DataFrame(matrix, index=labels, columns=labels))
    elif "mae" in evaluation:
        columns = st.columns(3)
        columns[0].metric("MAE", f"{evaluation['mae']:.3f}", border=True)
        columns[1].metric("RMSE", f"{evaluation['rmse']:.3f}", border=True)
        columns[2].metric("R²", f"{evaluation['r2']:.3f}", border=True)


def evaluation_summary():
    rows = []
    for key, spec in MODEL_SPECS.items():
        try:
            package = get_model(key)
            evaluation = package.get("evaluation", {})
            if "accuracy" in evaluation:
                main_metric = f"الدقة: {evaluation['accuracy']:.3f}"
                secondary = f"ROC-AUC: {evaluation.get('roc_auc', float('nan')):.3f}"
            else:
                main_metric = f"MAE: {evaluation.get('mae', float('nan')):.3f}"
                secondary = f"R²: {evaluation.get('r2', float('nan')):.3f}"
            rows.append(
                {
                    "النموذج": spec["title"],
                    "المقياس الرئيسي": main_metric,
                    "المقياس الإضافي": secondary,
                }
            )
        except Exception:
            rows.append(
                {
                    "النموذج": spec["title"],
                    "المقياس الرئيسي": "غير متاح",
                    "المقياس الإضافي": "النموذج غير جاهز",
                }
            )
    return pd.DataFrame(rows)


def render_dashboard():
    st.title("التنبؤ الذكي بالمشتريات")
    st.write(
        "تطبيق عربي موحد لتحليل سلوك الزبائن والمنتجات باستخدام ستة نماذج "
        "تعلم آلي محفوظة ومحمّلة مباشرة من ملفات PKL."
    )
    customers, orders, _, _, _ = get_data()
    ready = sum(model_exists(key) for key in MODEL_SPECS)
    first, second, third = st.columns(3)
    first.metric("عدد نماذج التنبؤ", "6", border=True)
    second.metric("النماذج الجاهزة", f"{ready} / 6", border=True)
    third.metric("عدد الزبائن في البيانات", f"{len(customers):,}", border=True)

    st.subheader("حالة النماذج")
    status_rows = []
    for key, spec in MODEL_SPECS.items():
        try:
            get_model(key)
            status = "جاهز"
        except Exception:
            status = "غير موجود أو غير صالح"
        status_rows.append(
            {
                "النموذج": spec["title"],
                "الحالة": status,
                "وظيفة النموذج": spec["description"],
            }
        )
    st.dataframe(pd.DataFrame(status_rows), hide_index=True)

    st.subheader("ملخص تقييم النماذج")
    st.dataframe(evaluation_summary(), hide_index=True)

    st.subheader("نماذج التنبؤ")
    keys = list(MODEL_SPECS)
    for start in range(0, len(keys), 3):
        columns = st.columns(3)
        for column, key in zip(columns, keys[start : start + 3]):
            spec = MODEL_SPECS[key]
            column.markdown(
                f"<div class='model-card'><h4>{spec['title']}</h4>"
                f"<p>{spec['description']}</p></div>",
                unsafe_allow_html=True,
            )

    st.info(
        f"آخر شهر متاح في البيانات: {format_month(latest_cutoff(orders))}"
    )


def render_gender(customers, orders, items, products, categories):
    st.header("توقع جنس الزبون")
    customer_id = customer_selector(customers, key_prefix="gender")
    if st.button("تنفيذ توقع الجنس", type="primary"):
        package = model_package("gender")
        if package is None or customer_id is None:
            return
        try:
            features = prepare_gender_features(
                customer_id,
                customers,
                orders,
                items,
                products,
                categories,
                package["feature_columns"],
            )
            result = predict_model("gender", features)
            actual = actual_gender(customers, customer_id)
            render_comparison(
                "الجنس الحقيقي من البيانات",
                str(actual),
                "الجنس المتوقع",
                str(result["prediction"]),
            )
            render_probability_chart(result)
        except Exception as error:
            st.error(friendly_prediction_error(error))


def render_next_purchase(customers, orders, items):
    st.header("توقع الشراء القادم")
    customer_id = customer_selector(customers, key_prefix="next_purchase")
    if st.button("تنفيذ توقع الشراء القادم", type="primary"):
        package = model_package("next_purchase")
        if package is None or customer_id is None:
            return
        try:
            cutoff = latest_cutoff(orders)
            features = prepare_snapshot_features(
                customer_id,
                cutoff,
                customers,
                orders,
                items,
                package["feature_columns"],
            )
            result = predict_model("next_purchase", features)
            actual = actual_next_purchase(orders, customer_id, cutoff)
            predicted = int(result["prediction"])
            render_comparison(
                "الشراء الحقيقي في آخر شهر",
                "اشترى" if actual else "لم يشتر",
                "الشراء المتوقع للشهر القادم",
                "متوقع أن يشتري" if predicted else "غير متوقع أن يشتري",
                actual_caption=format_month(cutoff),
                predicted_caption=format_month(next_target_month(orders)),
            )
            probability = probability_for_class(result, 1)
            if probability is not None:
                st.metric("احتمال الشراء", f"{probability:.1%}", border=True)
        except Exception as error:
            st.error(friendly_prediction_error(error))


def render_age(customers, orders, items):
    st.header("توقع عمر الزبون")
    customer_id = customer_selector(customers, key_prefix="age")
    if st.button("تنفيذ تقدير العمر", type="primary"):
        package = model_package("age")
        if package is None or customer_id is None:
            return
        try:
            features = prepare_snapshot_features(
                customer_id,
                latest_cutoff(orders),
                customers,
                orders,
                items,
                package["feature_columns"],
            )
            result = predict_model("age", features)
            actual = actual_age(customers, customer_id)
            render_comparison(
                "العمر الحقيقي من البيانات",
                f"{actual:.0f} سنة",
                "العمر المتوقع",
                f"{float(result['prediction']):.1f} سنة",
            )
            st.caption("النتيجة المتوقعة تقديرية وليست العمر الحقيقي.")
        except Exception as error:
            st.error(friendly_prediction_error(error))


def render_product_purchase(customers, orders, items, products):
    st.header("توقع شراء منتج محدد")
    customer_id = customer_selector(
        customers,
        key_prefix="product_purchase_customer",
    )
    product_id = product_selector(
        products,
        key_prefix="product_purchase_product",
    )
    if st.button("تنفيذ توقع شراء المنتج", type="primary"):
        package = model_package("product_purchase")
        if package is None or customer_id is None or product_id is None:
            return
        try:
            target_month = next_target_month(orders)
            features = prepare_product_purchase_features(
                customer_id,
                product_id,
                target_month,
                customers,
                items,
                products,
                package["feature_columns"],
            )
            result = predict_model("product_purchase", features)
            actual = actual_product_purchase(
                items,
                customer_id,
                product_id,
                latest_cutoff(orders),
            )
            predicted = int(result["prediction"])
            render_comparison(
                "الشراء الحقيقي في آخر شهر",
                "اشترى المنتج" if actual else "لم يشتر المنتج",
                "الشراء المتوقع للشهر القادم",
                "متوقع أن يشتري" if predicted else "غير متوقع أن يشتري",
                actual_caption=format_month(latest_cutoff(orders)),
                predicted_caption=format_month(target_month),
            )
            probability = probability_for_class(result, 1)
            if probability is not None:
                st.metric("احتمال شراء المنتج", f"{probability:.1%}", border=True)
        except Exception as error:
            st.error(friendly_prediction_error(error))


def render_customer_spending(customers, orders, items):
    st.header("توقع إنفاق الزبون")
    customer_id = customer_selector(customers, key_prefix="customer_spending")
    if st.button("تنفيذ توقع الإنفاق", type="primary"):
        package = model_package("customer_spending")
        if package is None or customer_id is None:
            return
        try:
            cutoff = latest_cutoff(orders)
            features = prepare_snapshot_features(
                customer_id,
                cutoff,
                customers,
                orders,
                items,
                package["feature_columns"],
            )
            result = predict_model("customer_spending", features)
            actual = actual_customer_spending(orders, customer_id, cutoff)
            predicted = max(0.0, float(result["prediction"]))
            render_comparison(
                "الإنفاق الحقيقي في آخر شهر",
                f"${actual:,.2f}",
                "الإنفاق المتوقع للشهر القادم",
                f"${predicted:,.2f}",
                actual_caption=format_month(cutoff),
                predicted_caption=format_month(next_target_month(orders)),
            )
            st.caption("القيمة بالدولار الأمريكي حسب بيانات ملف Excel.")
        except Exception as error:
            st.error(friendly_prediction_error(error))


def render_product_sales(orders, items, products):
    st.header("توقع مبيعات المنتج")
    product_id = product_selector(products, key_prefix="product_sales")
    if st.button("تنفيذ توقع مبيعات المنتج", type="primary"):
        package = model_package("product_sales")
        if package is None or product_id is None:
            return
        try:
            target_month = next_target_month(orders)
            features = prepare_product_sales_features(
                product_id,
                target_month,
                items,
                products,
                package["feature_columns"],
            )
            result = predict_model("product_sales", features)
            actual = actual_product_sales(
                items,
                product_id,
                latest_cutoff(orders),
            )
            predicted = max(0.0, float(result["prediction"]))
            render_comparison(
                "الوحدات الحقيقية في آخر شهر",
                f"{actual:.0f} وحدة",
                "الوحدات المتوقعة للشهر القادم",
                f"{predicted:.1f} وحدة",
                actual_caption=format_month(latest_cutoff(orders)),
                predicted_caption=format_month(target_month),
            )
        except Exception as error:
            st.error(friendly_prediction_error(error))


def render_evaluation_page():
    st.markdown(
        '<div class="section-title">تقييم النماذج</div>',
        unsafe_allow_html=True,
    )
    st.write(
        "المقاييس المعروضة ناتجة عن تشغيل سكربتات التدريب الفعلية "
        "ومحفوظة داخل ملفات النماذج."
    )
    for key, spec in MODEL_SPECS.items():
        with st.expander(spec["title"], expanded=False):
            algorithm = MODEL_ALGORITHMS[key]
            st.markdown(
                f"<b>الغرض:</b> {spec['description']}<br>"
                f"<b>الخوارزمية:</b> {algorithm['name']}<br>"
                f"<b>طريقة العمل:</b> {algorithm['workflow']}",
                unsafe_allow_html=True,
            )
            package = model_package(key)
            if package is not None:
                render_evaluation(package)


MODEL_ALGORITHMS = {
    "gender": {
        "name": "غابة عشوائية للتصنيف — RandomForestClassifier",
        "workflow": (
            "يُبنى صف خصائص من سجل مشتريات الزبون ثم تُستخدم 300 شجرة "
            "لاتخاذ تصنيف الجنس من نتائجها المجمّعة"
        ),
    },
    "next_purchase": {
        "name": "غابة عشوائية للتصنيف — RandomForestClassifier",
        "workflow": (
            "يُبنى لقطة شهرية لسلوك الزبون ثم تستخدم 250 شجرة لتصنيف "
            "هل سيشتري في الشهر التالي أم لا"
        ),
    },
    "age": {
        "name": "غابة عشوائية للانحدار — RandomForestRegressor",
        "workflow": (
            "يُبنى صف خصائص من سجل مشتريات الزبون ثم يأخذ النموذج متوسط "
            "تقديرات 300 شجرة لإرجاع عمر تقديري"
        ),
    },
    "product_purchase": {
        "name": "غابة عشوائية للتصنيف — RandomForestClassifier",
        "workflow": (
            "يُبنى صف مشترك للزبون والمنتج من السلوك السابق ثم تستخدم "
            "140 شجرة لتصنيف احتمال شراء ذلك المنتج في الشهر المستهدف"
        ),
    },
    "customer_spending": {
        "name": "غابة عشوائية للانحدار — RandomForestRegressor",
        "workflow": (
            "يُبنى لقطة شهرية للزبون ثم يأخذ النموذج متوسط تقديرات "
            "300 شجرة لإرجاع إجمالي الإنفاق المتوقع للدولار"
        ),
    },
    "product_sales": {
        "name": "غابة عشوائية للانحدار — RandomForestRegressor",
        "workflow": (
            "يُبنى صف خصائص تاريخية للمنتج ثم يأخذ النموذج متوسط تقديرات "
            "300 شجرة لإرجاع عدد الوحدات المتوقعة في الشهر التالي"
        ),
    },
}


def render_unified_page():
    customers, orders, items, products, categories = get_data()
    ready = sum(model_exists(key) for key in MODEL_SPECS)

    st.markdown(
        """
        <div class="app-header">
            <div>
                <h1>التنبؤ الذكي بالمشتريات</h1>
                <p>اختر الزبون أو المنتج، ثم نفّذ التنبؤ المطلوب من النماذج الستة في صفحة واحدة.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    first, second, third = st.columns(3)
    first.metric("عدد نماذج التنبؤ", "6", border=True)
    second.metric("النماذج الجاهزة", f"{ready} / 6", border=True)
    third.metric("عدد الزبائن", f"{len(customers):,}", border=True)

    st.markdown(
        '<div class="section-title">التنبؤات المتاحة</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"آخر شهر متاح في البيانات: {format_month(latest_cutoff(orders))}"
    )

    with st.container(border=True):
        render_gender(customers, orders, items, products, categories)
    with st.container(border=True):
        render_next_purchase(customers, orders, items)
    with st.container(border=True):
        render_age(customers, orders, items)
    with st.container(border=True):
        render_product_purchase(customers, orders, items, products)
    with st.container(border=True):
        render_customer_spending(customers, orders, items)
    with st.container(border=True):
        render_product_sales(orders, items, products)

    render_evaluation_page()


def main():
    render_unified_page()


if __name__ == "__main__":
    main()
