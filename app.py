"""Telco customer churn dashboard and predictor.

Run with: streamlit run app.py
"""
from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, RobustScaler


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "best_logistic_regression_model.pkl"
DATASET_NAME = "Telco-Customer-Churn.csv"
DATASET_PATHS = (
    PROJECT_DIR / DATASET_NAME,
    PROJECT_DIR.parent.parent / "DataSets" / DATASET_NAME,
)

CATEGORICAL_COLUMNS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
ROBUST_COLUMNS = ["tenure", "MonthlyCharges", "TotalCharges"]
REQUIRED_COLUMNS = {
    *CATEGORICAL_COLUMNS,
    "SeniorCitizen",
    *ROBUST_COLUMNS,
    "Churn",
}
ADD_ON_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
ADD_ON_LABELS = {
    "OnlineSecurity": "Online security",
    "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection",
    "TechSupport": "Tech support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming movies",
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data(max_entries=4)
def load_dataset(csv_bytes: bytes) -> pd.DataFrame:
    data = pd.read_csv(BytesIO(csv_bytes))
    missing_columns = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {', '.join(missing_columns)}")
    if not data["Churn"].isin(["Yes", "No"]).all():
        raise ValueError("The Churn column must contain only 'Yes' and 'No'.")
    return data


@st.cache_resource
def fit_preprocessor(data: pd.DataFrame):
    features = data.drop(columns=["customerID", "Churn"], errors="ignore").copy()
    target = data["Churn"].map({"No": 0, "Yes": 1})
    train_features, test_features, _, test_target = train_test_split(
        features,
        target,
        test_size=0.20,
        random_state=42,
        stratify=target,
    )

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    encoder.set_output(transform="pandas")
    train_encoded = encoder.fit_transform(train_features[CATEGORICAL_COLUMNS])
    test_encoded = encoder.transform(test_features[CATEGORICAL_COLUMNS])
    train_features = pd.concat(
        [train_features.drop(columns=CATEGORICAL_COLUMNS), train_encoded],
        axis=1,
    )
    test_features = pd.concat(
        [test_features.drop(columns=CATEGORICAL_COLUMNS), test_encoded],
        axis=1,
    )

    for frame in (train_features, test_features):
        frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"], errors="coerce")

    medians = train_features[ROBUST_COLUMNS].median()
    train_features[ROBUST_COLUMNS] = train_features[ROBUST_COLUMNS].fillna(medians)
    test_features[ROBUST_COLUMNS] = test_features[ROBUST_COLUMNS].fillna(medians)

    scaler = RobustScaler()
    train_features[ROBUST_COLUMNS] = scaler.fit_transform(
        train_features[ROBUST_COLUMNS]
    )
    test_features[ROBUST_COLUMNS] = scaler.transform(test_features[ROBUST_COLUMNS])
    return encoder, scaler, medians, test_features, test_target


def make_model_features(
    customers: pd.DataFrame,
    encoder: OneHotEncoder,
    scaler: RobustScaler,
    medians: pd.Series,
    feature_order: list[str],
) -> pd.DataFrame:
    features = customers.copy()
    features["TotalCharges"] = pd.to_numeric(features["TotalCharges"], errors="coerce")
    features[ROBUST_COLUMNS] = features[ROBUST_COLUMNS].fillna(medians)
    encoded = encoder.transform(features[CATEGORICAL_COLUMNS])
    features = pd.concat(
        [features.drop(columns=CATEGORICAL_COLUMNS), encoded],
        axis=1,
    )
    features[ROBUST_COLUMNS] = scaler.transform(features[ROBUST_COLUMNS])
    return features.reindex(columns=feature_order, fill_value=0)


st.set_page_config(
    page_title="Telco churn analytics",
    page_icon=":material/monitoring:",
    layout="wide",
)
st.title("Telco customer churn")
st.write("Explore churn patterns and estimate the risk for an individual customer.")

with st.sidebar:
    st.header("Customer data")
    uploaded_file = st.file_uploader("Upload the notebook's CSV dataset", type="csv")

if uploaded_file is not None:
    csv_bytes = uploaded_file.getvalue()
    data_source = uploaded_file.name
else:
    dataset_path = next((path for path in DATASET_PATHS if path.is_file()), None)
    if dataset_path is None:
        st.info(
            "Upload the same `Telco-Customer-Churn.csv` file used by the notebook "
            "to view insights and make predictions."
        )
        st.stop()
    csv_bytes = dataset_path.read_bytes()
    data_source = str(dataset_path)

try:
    data = load_dataset(csv_bytes)
except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as error:
    st.error(f"Could not load the customer dataset: {error}", icon=":material/error:")
    st.stop()

if not MODEL_PATH.is_file():
    st.error(
        f"Model artifact not found at `{MODEL_PATH}`. Run the notebook's final "
        "model-training and save cells first.",
        icon=":material/error:",
    )
    st.stop()

model = load_model()
estimator = model.best_estimator_
feature_order = estimator.feature_names_in_.tolist()
encoder, scaler, medians, test_features, test_target = fit_preprocessor(data)
test_features = test_features.reindex(columns=feature_order, fill_value=0)
test_predictions = model.predict(test_features)

with st.sidebar:
    st.caption(f"Data source: {data_source}")
    st.caption(
        "The model artifact contains the trained classifier only. Use the same "
        "CSV used in the notebook so its encoder and scaler can be recreated."
    )
    selected_view = st.selectbox("View", ["Overview", "Predict churn"])

if selected_view == "Overview":
    churn_rate = data["Churn"].eq("Yes").mean()
    average_monthly_charge = pd.to_numeric(
        data["MonthlyCharges"], errors="coerce"
    ).mean()
    average_tenure = pd.to_numeric(data["tenure"], errors="coerce").mean()

    metric_columns = st.columns(4)
    metric_columns[0].metric("Customers", f"{len(data):,}", border=True)
    metric_columns[1].metric("Churn rate", f"{churn_rate:.1%}", border=True)
    metric_columns[2].metric(
        "Average monthly charge",
        f"${average_monthly_charge:,.2f}",
        border=True,
    )
    metric_columns[3].metric(
        "Average tenure",
        f"{average_tenure:.1f} months",
        border=True,
    )

    st.subheader("Where churn is highest")
    chart_columns = st.columns(2)
    churn_data = data.assign(Churned=data["Churn"].eq("Yes"))

    contract_rates = (
        churn_data.groupby("Contract", as_index=False)["Churned"]
        .mean()
        .assign(**{"Churn rate": lambda frame: frame["Churned"] * 100})
        .sort_values("Churn rate", ascending=False)
    )
    with chart_columns[0]:
        st.bar_chart(
            contract_rates,
            x="Contract",
            y="Churn rate",
            y_label="Customers who churned (%)",
            alt="Churn rate is highest among month-to-month contracts",
        )

    tenure_data = churn_data.assign(
        **{
            "Tenure group": pd.cut(
                pd.to_numeric(churn_data["tenure"], errors="coerce"),
                bins=[-1, 12, 24, 48, 72],
                labels=["0-12 months", "13-24 months", "25-48 months", "49-72 months"],
            )
        }
    )
    tenure_rates = (
        tenure_data.groupby("Tenure group", observed=False, as_index=False)["Churned"]
        .mean()
        .assign(**{"Churn rate": lambda frame: frame["Churned"] * 100})
    )
    with chart_columns[1]:
        st.bar_chart(
            tenure_rates,
            x="Tenure group",
            y="Churn rate",
            y_label="Customers who churned (%)",
            alt="Churn rates across customer tenure groups",
        )

    st.subheader("Notebook model performance")
    accuracy = (test_predictions == test_target).mean()
    performance_columns = st.columns(3)
    performance_columns[0].metric("Holdout accuracy", f"{accuracy:.1%}", border=True)
    performance_columns[1].metric(
        "Best cross-validation accuracy",
        f"{model.best_score_:.1%}",
        border=True,
    )
    performance_columns[2].metric(
        "Test customers",
        f"{len(test_target):,}",
        border=True,
    )
    st.caption("Evaluation uses the notebook's stratified 20% holdout split.")

    with st.expander("Preview customer data"):
        preview = data.drop(columns=["customerID"], errors="ignore").head(20)
        st.dataframe(
            preview,
            hide_index=True,
            alt="First 20 customer records without customer identifiers",
        )
else:
    st.subheader("Estimate churn risk")
    st.caption("Complete the customer profile and submit for a model estimate.")

    with st.form("customer_profile"):
        st.markdown("**Account information**")
        account_columns = st.columns(2)
        contract = account_columns[0].selectbox(
            "Contract type",
            ["Month-to-month", "One year", "Two year"],
        )
        tenure = account_columns[0].slider("Tenure (months)", 0, 72, 12)
        paperless = account_columns[0].selectbox("Paperless billing", ["Yes", "No"])
        payment = account_columns[1].selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = account_columns[1].number_input(
            "Monthly charges ($)",
            min_value=0.0,
            max_value=200.0,
            value=70.0,
            step=0.5,
        )
        manual_total = account_columns[1].checkbox("Enter total charges manually")
        if manual_total:
            total_charges = account_columns[1].number_input(
                "Total charges ($)",
                min_value=0.0,
                max_value=100000.0,
                value=float(round(tenure * monthly_charges, 2)),
                step=10.0,
            )
        else:
            total_charges = round(tenure * monthly_charges, 2)
            account_columns[1].caption(
                f"Estimated total charges: ${total_charges:,.2f}"
            )

        st.markdown("**Services**")
        service_columns = st.columns(2)
        phone_service = service_columns[0].selectbox("Phone service", ["Yes", "No"])
        multiple_lines = (
            service_columns[0].selectbox("Multiple lines", ["No", "Yes"])
            if phone_service == "Yes"
            else "No phone service"
        )
        internet_service = service_columns[1].selectbox(
            "Internet service",
            ["Fiber optic", "DSL", "No"],
        )

        add_ons = {}
        if internet_service == "No":
            add_ons = {column: "No internet service" for column in ADD_ON_COLUMNS}
            st.caption("Internet add-ons are set to unavailable.")
        else:
            add_on_columns = st.columns(2)
            for index, column in enumerate(ADD_ON_COLUMNS):
                add_ons[column] = add_on_columns[index % 2].selectbox(
                    ADD_ON_LABELS[column],
                    ["No", "Yes"],
                    key=f"input_{column}",
                )

        st.markdown("**Demographics**")
        demographic_columns = st.columns(2)
        gender = demographic_columns[0].selectbox("Gender", ["Female", "Male"])
        senior_citizen = (
            1
            if demographic_columns[0].selectbox("Senior citizen", ["No", "Yes"])
            == "Yes"
            else 0
        )
        partner = demographic_columns[1].selectbox("Has a partner", ["No", "Yes"])
        dependents = demographic_columns[1].selectbox(
            "Has dependents",
            ["No", "Yes"],
        )
        submitted = st.form_submit_button(
            "Estimate churn risk",
            type="primary",
            width="stretch",
        )

    if submitted:
        customer = pd.DataFrame(
            [
                {
                    "gender": gender,
                    "SeniorCitizen": senior_citizen,
                    "Partner": partner,
                    "Dependents": dependents,
                    "tenure": tenure,
                    "PhoneService": phone_service,
                    "MultipleLines": multiple_lines,
                    "InternetService": internet_service,
                    **add_ons,
                    "Contract": contract,
                    "PaperlessBilling": paperless,
                    "PaymentMethod": payment,
                    "MonthlyCharges": monthly_charges,
                    "TotalCharges": total_charges,
                }
            ]
        )
        model_features = make_model_features(
            customer,
            encoder,
            scaler,
            medians,
            feature_order,
        )
        prediction = int(model.predict(model_features)[0])
        churn_probability = float(model.predict_proba(model_features)[0, 1])

        if prediction == 1:
            st.warning(
                "The model flags this customer as at risk of leaving.",
                title="Higher churn risk",
            )
        else:
            st.success(
                "The model predicts this customer is likely to stay.",
                title="Lower churn risk",
            )
        st.metric("Estimated churn probability", f"{churn_probability:.1%}")
        st.progress(churn_probability)
        st.caption("This is a model estimate, not a guarantee of customer behavior.")
