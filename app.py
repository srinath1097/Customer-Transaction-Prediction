```python
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import json
import hashlib
from pathlib import Path

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Customer Transaction Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "Customer_Transaction_Final_Model.pkl"
SAMPLE_PATH = BASE_DIR / "customer_sample.csv"
SUMMARY_PATH = BASE_DIR / "dashboard_summary.json"

# =========================================================
# 2. BANKING DASHBOARD STYLE
# =========================================================

st.markdown("""
<style>
    .stApp {
        background-color: #F4F7FB;
    }

    [data-testid="stSidebar"] {
        background-color: #10243A;
    }

    [data-testid="stSidebar"] * {
        color: white;
    }

    .main-title {
        color: #10243A;
        font-size: 30px;
        font-weight: 700;
    }

    .sub-title {
        color: #64748B;
        font-size: 14px;
    }

    div[data-testid="stMetric"] {
        background-color: white;
        border: 1px solid #E2E8F0;
        padding: 18px;
        border-radius: 12px;
    }

    .stButton button {
        background-color: #123B5D;
        color: white;
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)

# =========================================================
# 3. LOAD TRAINED MODEL
# =========================================================

@st.cache_resource
def load_model_package():
    return joblib.load(MODEL_PATH)


try:
    package = load_model_package()

    model = package["model"]
    scaler = package["scaler"]
    feature_columns = package["feature_columns"]
    model_name = package["model_name"]

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# =========================================================
# 4. LOAD DASHBOARD SAMPLE AND SUMMARY
# =========================================================

@st.cache_data
def load_dashboard_data():

    sample = pd.read_csv(SAMPLE_PATH)

    with open(SUMMARY_PATH, "r") as file:
        summary = json.load(file)

    return sample, summary


try:
    if not SAMPLE_PATH.exists():
        st.error("customer_sample.csv is missing from the GitHub repository.")
        st.stop()

    if not SUMMARY_PATH.exists():
        st.error("dashboard_summary.json is missing from the GitHub repository.")
        st.stop()

    analysis_df, summary = load_dashboard_data()

except Exception as e:
    st.error(f"Dashboard data loading failed: {e}")
    st.stop()


# =========================================================
# 5. HELPER FUNCTIONS
# =========================================================

def prepare_features(data):

    missing = [
        col for col in feature_columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"{len(missing)} required features are missing: "
            + ", ".join(missing[:10])
        )

    X_input = data[feature_columns].copy()

    X_input = X_input.apply(
        pd.to_numeric,
        errors="coerce"
    )

    if X_input.isnull().any().any():
        raise ValueError(
            "Some feature values are missing or non-numeric."
        )

    if not np.isfinite(X_input.to_numpy()).all():
        raise ValueError("Input contains infinite values.")

    return X_input


def predict_customers(data):

    X_input = prepare_features(data)

    if scaler is not None:
        X_model = scaler.transform(X_input)
    else:
        X_model = X_input

    predictions = model.predict(X_model)

    probabilities = model.predict_proba(X_model)

    positive_index = list(model.classes_).index(1)

    transaction_probability = probabilities[:, positive_index]

    results = data.copy()

    results["Predicted_Target"] = predictions

    results["Transaction_Probability"] = (
        transaction_probability * 100
    )

    results["Prediction_Result"] = np.where(
        predictions == 1,
        "Transaction",
        "No Transaction"
    )

    return results


def format_number(value):
    return f"{value:,.0f}"


# =========================================================
# 6. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("🏦 Banking Analytics")

st.sidebar.caption("CUSTOMER INTELLIGENCE PLATFORM")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Executive Summary",
        "Customer Search",
        "Customer Prediction",
        "Data Analysis Report",
        "Model Performance",
        "Download Reports"
    ]
)

st.sidebar.divider()

st.sidebar.success("Machine Learning Model Active")

st.sidebar.write("Model:", model_name)
st.sidebar.write("Features:", len(feature_columns))

st.sidebar.divider()

st.sidebar.subheader("New Customer Predictions")

prediction_file = st.sidebar.file_uploader(
    "Upload new customers CSV",
    type=["csv"],
    key="prediction_upload",
    help="Upload a CSV containing all 200 model features. ID_code is optional."
)

st.sidebar.caption(
    "Historical analysis uses the automatically loaded 10,000-customer sample."
)


# =========================================================
# 7. PROCESS BULK PREDICTIONS
# =========================================================

if prediction_file is not None:

    file_bytes = prediction_file.getvalue()

    file_signature = hashlib.md5(file_bytes).hexdigest()

    if st.session_state.get("prediction_file_signature") != file_signature:

        try:
            uploaded_df = pd.read_csv(
                pd.io.common.BytesIO(file_bytes)
            )

            prediction_results = predict_customers(uploaded_df)

            st.session_state["prediction_results"] = prediction_results
            st.session_state["prediction_file_signature"] = file_signature

        except Exception as e:
            st.sidebar.error(f"Prediction error: {e}")

            st.session_state.pop("prediction_results", None)
            st.session_state.pop("prediction_file_signature", None)


prediction_results = st.session_state.get(
    "prediction_results",
    None
)


# =========================================================
# 8. EXECUTIVE SUMMARY
# =========================================================

if page == "Executive Summary":

    st.markdown(
        '<div class="main-title">Executive Summary</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="sub-title">Customer transaction intelligence and banking insights</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.caption("ORIGINAL DATASET OVERVIEW")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Total Customers",
        format_number(summary["total_customers"])
    )

    c2.metric(
        "Historical Transactions",
        format_number(summary["target_1"])
    )

    c3.metric(
        "Historical No Transactions",
        format_number(summary["target_0"])
    )

    historical_rate = (
        summary["target_1"] /
        summary["total_customers"] * 100
    )

    c4.metric(
        "Historical Transaction Rate",
        f"{historical_rate:.2f}%"
    )

    st.caption(
        "Historical counts are from the complete 200,000-record dataset. "
        "Charts and customer search below use a 10,000-record sample."
    )

    st.divider()

    if prediction_results is not None:

        st.subheader("Current Batch Prediction Summary")

        total = len(prediction_results)

        transaction_count = int(
            (prediction_results["Predicted_Target"] == 1).sum()
        )

        no_transaction_count = total - transaction_count

        transaction_rate = (
            transaction_count / total * 100 if total else 0
        )

        average_probability = (
            prediction_results["Transaction_Probability"].mean()
            if total else 0
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Batch Customers", format_number(total))
        c2.metric("Predicted Transactions", format_number(transaction_count))
        c3.metric("Predicted No Transactions", format_number(no_transaction_count))
        c4.metric("Batch Prediction Rate", f"{transaction_rate:.2f}%")

        left, right = st.columns(2)

        with left:

            distribution = pd.DataFrame({
                "Prediction": ["Transaction", "No Transaction"],
                "Customers": [transaction_count, no_transaction_count]
            })

            fig = px.pie(
                distribution,
                names="Prediction",
                values="Customers",
                hole=0.55,
                color="Prediction",
                color_discrete_map={
                    "Transaction": "#16A36A",
                    "No Transaction": "#123B5D"
                }
            )

            st.plotly_chart(fig, use_container_width=True)

        with right:

            fig = px.histogram(
                prediction_results,
                x="Transaction_Probability",
                nbins=20,
                color_discrete_sequence=["#167D9A"]
            )

            st.plotly_chart(fig, use_container_width=True)

        st.metric(
            "Average Transaction Probability",
            f"{average_probability:.2f}%"
        )

    else:

        st.info(
            "Upload a new customer CSV in the sidebar to see live batch predictions."
        )

    st.divider()

    st.subheader("Dashboard Data Status")

    c1, c2 = st.columns(2)

    c1.metric(
        "Sample Records Available",
        format_number(len(analysis_df))
    )

    c2.metric(
        "Model Features",
        format_number(len(feature_columns))
    )


# =========================================================
# 9. CUSTOMER SEARCH
# =========================================================

elif page == "Customer Search":

    st.title("🔍 Customer Search")

    st.write(
        "Search for a customer using the customer ID (ID_code)."
    )

    st.info(
        "Customer search currently covers the 10,000 sample records."
    )

    customer_id = st.text_input(
        "Enter Customer ID",
        placeholder="Example: train_1"
    )

    if st.button("Search Customer"):

        matched = analysis_df[
            analysis_df["ID_code"].astype(str) == customer_id.strip()
        ]

        if matched.empty:

            st.warning(
                "Customer ID not found in the 10,000-record sample."
            )

        else:

            customer = matched.iloc[[0]]

            st.success("Customer found!")

            st.write("Customer ID:", customer_id)

            if "target" in customer.columns:

                actual_target = int(customer["target"].iloc[0])

                st.write(
                    "Historical Target:",
                    "Transaction" if actual_target == 1
                    else "No Transaction"
                )

            try:

                customer_result = predict_customers(customer)

                prediction = customer_result.iloc[0]

                if prediction["Predicted_Target"] == 1:
                    st.success("Model Prediction: Transaction")
                else:
                    st.info("Model Prediction: No Transaction")

                st.metric(
                    "Transaction Probability",
                    f"{prediction['Transaction_Probability']:.2f}%"
                )

            except Exception as e:

                st.error(f"Prediction failed: {e}")

            with st.expander("View Customer Feature Details"):

                st.dataframe(
                    customer[feature_columns].T.rename(
                        columns={customer.index[0]: "Value"}
                    ),
                    use_container_width=True
                )


# =========================================================
# 10. CUSTOMER PREDICTION
# =========================================================

elif page == "Customer Prediction":

    st.title("👥 Customer Prediction")

    st.write(
        "Upload a CSV file containing the 200 customer features "
        "to predict transaction activity."
    )

    st.info(
        "All 200 model features are required. ID_code is optional. "
        "The target column is not required."
    )

    if prediction_results is not None:

        st.success("Customer predictions are ready.")

        st.metric(
            "Total Predicted Customers",
            format_number(len(prediction_results))
        )

        st.dataframe(
            prediction_results.head(100),
            use_container_width=True
        )

    else:

        st.warning(
            "Upload a new customer prediction CSV using the sidebar."
        )


# =========================================================
# 11. DATA ANALYSIS REPORT
# =========================================================

elif page == "Data Analysis Report":

    st.title("📈 Data Analysis Report")

    st.caption(
        "Analysis below uses a representative sample of 10,000 customers."
    )

    st.subheader("1. Dataset Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Full Dataset Records", format_number(summary["total_customers"]))

    c2.metric("Sample Records", format_number(len(analysis_df)))

    c3.metric(
        "Sample Missing Values",
        format_number(int(analysis_df.isnull().sum().sum()))
    )

    st.write("Sample Dataset Preview")

    st.dataframe(
        analysis_df.head(10),
        use_container_width=True
    )

    st.divider()

    st.subheader("2. Data Types")

    dtype_df = (
        analysis_df.dtypes.astype(str)
        .value_counts()
        .reset_index()
    )

    dtype_df.columns = ["Data Type", "Column Count"]

    st.dataframe(dtype_df, use_container_width=True)

    st.divider()

    st.subheader("3. Historical Target Distribution")

    target_counts = pd.DataFrame({
        "Customer Class": [
            "No Transaction (0)",
            "Transaction (1)"
        ],
        "Count": [
            summary["target_0"],
            summary["target_1"]
        ]
    })

    left, right = st.columns(2)

    with left:

        fig = px.pie(
            target_counts,
            names="Customer Class",
            values="Count",
            hole=0.5,
            title="Full Dataset Target Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        fig = px.bar(
            target_counts,
            x="Customer Class",
            y="Count",
            color="Customer Class",
            title="Full Dataset Customer Classes"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("4. Statistical Summary")

    numeric_df = analysis_df.select_dtypes(include=np.number)

    st.dataframe(
        numeric_df.describe().T,
        use_container_width=True
    )

    st.divider()

    st.subheader("5. Feature Distribution")

    available_features = [
        col for col in feature_columns
        if col in numeric_df.columns
    ]

    selected_feature = st.selectbox(
        "Select a feature",
        available_features
    )

    fig = px.histogram(
        analysis_df,
        x=selected_feature,
        nbins=40,
        title=f"Distribution of {selected_feature}",
        color_discrete_sequence=["#167D9A"]
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("6. Correlation Analysis")

    if "target" in numeric_df.columns:

        correlation = (
            numeric_df.corr()["target"]
            .drop("target")
            .abs()
            .sort_values(ascending=False)
            .head(15)
        )

        corr_df = correlation.reset_index()

        corr_df.columns = [
            "Feature",
            "Absolute Correlation"
        ]

        fig = px.bar(
            corr_df,
            x="Absolute Correlation",
            y="Feature",
            orientation="h",
            title="Top 15 Features by Absolute Correlation with Target"
        )

        st.plotly_chart(fig, use_container_width=True)


# =========================================================
# 12. MODEL PERFORMANCE
# =========================================================

elif page == "Model Performance":

    st.title("🧠 Model Performance")

    st.subheader("Selected Machine Learning Model")

    c1, c2, c3 = st.columns(3)

    c1.metric("Algorithm", model_name)
    c2.metric("Features Used", len(feature_columns))
    c3.metric("Classes", len(model.classes_))

    st.divider()

    st.subheader("Model Information")

    st.write("Algorithm:", model_name)
    st.write(
        "Preprocessing:",
        "StandardScaler" if scaler is not None else "No scaler"
    )
    st.write("Prediction classes: 0 = No Transaction, 1 = Transaction")
    st.write("Model output: Predicted class and transaction probability.")

    st.divider()

    st.subheader("Evaluation Metrics")

    st.warning(
        "Accuracy, precision, recall, F1-score, ROC-AUC and confusion "
        "matrix are not stored in the saved model package. "
        "They are not displayed as invented values."
    )

    st.write(
        "The model predicts transaction class and probability. "
        "It does not predict transaction amount."
    )


# =========================================================
# 13. DOWNLOAD REPORTS
# =========================================================

elif page == "Download Reports":

    st.title("📥 Download Reports")

    if prediction_results is not None:

        st.success("Prediction report is available.")

        csv_data = prediction_results.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Customer Prediction Report",
            data=csv_data,
            file_name="Customer_Transaction_Prediction_Report.csv",
            mime="text/csv",
            use_container_width=True
        )

        st.subheader("Report Summary")

        st.write(
            "Total Customers:",
            format_number(len(prediction_results))
        )

        st.write(
            "Predicted Transactions:",
            int((prediction_results["Predicted_Target"] == 1).sum())
        )

        st.write(
            "Predicted No Transactions:",
            int((prediction_results["Predicted_Target"] == 0).sum())
        )

    else:

        st.info(
            "Upload a new customer CSV and complete prediction "
            "to download the report."
        )


# =========================================================
# 14. FOOTER
# =========================================================

st.divider()

st.caption(
    "Customer Transaction Prediction | Banking Analytics Dashboard | "
    "Gaussian Naive Bayes Machine Learning Model"
)
```
