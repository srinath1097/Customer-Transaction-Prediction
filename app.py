
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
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
# 3. LOAD TRAINED MODEL PACKAGE
# =========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "Customer_Transaction_Final_Model.pkl"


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
# 4. HELPER FUNCTIONS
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
            "Some feature values are missing or non-numeric. "
            "Please check your CSV."
        )

    if not np.isfinite(X_input.to_numpy()).all():
        raise ValueError("Input contains infinite values.")

    return X_input


def predict_customers(data):

    X_input = prepare_features(data)

    # Apply saved scaler for Gaussian Naive Bayes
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
# 5. SIDEBAR NAVIGATION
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

st.sidebar.write(
    "Features:",
    len(feature_columns)
)

# =========================================================
# 6. DATA UPLOAD
# =========================================================

st.sidebar.subheader("Customer Data")

analysis_file = st.sidebar.file_uploader(
    "Upload dataset for search and analysis",
    type=["csv"],
    key="analysis_upload"
)

prediction_file = st.sidebar.file_uploader(
    "Upload customers for prediction",
    type=["csv"],
    key="prediction_upload"
)

analysis_df = None

if analysis_file is not None:
    try:
        analysis_df = pd.read_csv(analysis_file)

        st.sidebar.success(
            f"Dataset loaded: {len(analysis_df):,} rows"
        )

    except Exception as e:
        st.sidebar.error(f"Dataset error: {e}")


# =========================================================
# 7. PROCESS BULK PREDICTIONS
# =========================================================

if prediction_file is not None:

    if st.session_state.get("prediction_file_name") != prediction_file.name:

        try:
            uploaded_df = pd.read_csv(prediction_file)

            prediction_results = predict_customers(uploaded_df)

            st.session_state["prediction_results"] = prediction_results

            st.session_state["prediction_file_name"] = prediction_file.name

        except Exception as e:
            st.sidebar.error(f"Prediction error: {e}")

            st.session_state.pop("prediction_results", None)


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

    if prediction_results is not None:

        total_customers = len(prediction_results)

        transaction_count = int(
            (prediction_results["Predicted_Target"] == 1).sum()
        )

        no_transaction_count = total_customers - transaction_count

        transaction_rate = (
            transaction_count / total_customers * 100
            if total_customers else 0
        )

        average_probability = (
            prediction_results["Transaction_Probability"].mean()
            if total_customers else 0
        )

        st.caption("CURRENT BATCH PREDICTION SUMMARY")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Customers", format_number(total_customers))

        c2.metric("Transaction Predicted", format_number(transaction_count))

        c3.metric("No Transaction Predicted", format_number(no_transaction_count))

        c4.metric("Transaction Prediction Rate", f"{transaction_rate:.2f}%")

        st.write("")

        left, right = st.columns(2)

        with left:
            st.subheader("Prediction Distribution")

            distribution = pd.DataFrame({
                "Prediction": [
                    "Transaction",
                    "No Transaction"
                ],
                "Customers": [
                    transaction_count,
                    no_transaction_count
                ]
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
            st.subheader("Prediction Probability")

            fig = px.histogram(
                prediction_results,
                x="Transaction_Probability",
                nbins=20,
                color_discrete_sequence=["#167D9A"],
                labels={
                    "Transaction_Probability": "Transaction Probability (%)"
                }
            )

            st.plotly_chart(fig, use_container_width=True)

        st.metric(
            "Average Transaction Probability",
            f"{average_probability:.2f}%"
        )

    else:

        st.info(
            "Upload a customer CSV in the sidebar under "
            "'Upload customers for prediction' to display live KPIs."
        )

        if analysis_df is not None:

            st.subheader("Uploaded Dataset Overview")

            c1, c2, c3 = st.columns(3)

            c1.metric("Dataset Rows", format_number(len(analysis_df)))

            c2.metric("Dataset Columns", format_number(len(analysis_df.columns)))

            c3.metric("Model Features", format_number(len(feature_columns)))

            if "target" in analysis_df.columns:

                target_counts = analysis_df["target"].value_counts()

                st.write("Original Target Distribution")

                st.bar_chart(target_counts)

        else:

            st.write(
                "Upload your original dataset to begin customer analysis."
            )


# =========================================================
# 9. CUSTOMER SEARCH
# =========================================================

elif page == "Customer Search":

    st.title("🔍 Customer Search")

    st.write(
        "Search for a customer using the customer ID (ID_code)."
    )

    if analysis_df is None:

        st.warning(
            "Please upload a customer dataset in the sidebar first."
        )

    elif "ID_code" not in analysis_df.columns:

        st.error("The uploaded dataset must contain ID_code.")

    else:

        customer_id = st.text_input(
            "Enter Customer ID",
            placeholder="Example: train_1"
        )

        if st.button("Search Customer"):

            matched = analysis_df[
                analysis_df["ID_code"].astype(str) == customer_id.strip()
            ]

            if matched.empty:

                st.warning("Customer ID not found.")

            else:

                customer = matched.iloc[[0]]

                st.success("Customer found!")

                st.subheader("Customer Information")

                st.write("Customer ID:", customer_id)

                try:

                    customer_result = predict_customers(customer)

                    prediction = customer_result.iloc[0]

                    if prediction["Predicted_Target"] == 1:

                        st.success("Prediction: Transaction")

                    else:

                        st.info("Prediction: No Transaction")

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
        "to predict future transaction activity."
    )

    st.info(
        "The prediction CSV must contain all 200 model features. "
        "ID_code is optional. The target column is not required."
    )

    if prediction_results is not None:

        st.success("Customer predictions are ready.")

        st.dataframe(
            prediction_results.head(100),
            use_container_width=True
        )

        st.metric(
            "Total Predicted Customers",
            format_number(len(prediction_results))
        )

    else:

        st.warning(
            "Upload your customer prediction CSV using the sidebar."
        )


# =========================================================
# 11. DATA ANALYSIS REPORT
# =========================================================

elif page == "Data Analysis Report":

    st.title("📈 Data Analysis Report")

    if analysis_df is None:

        st.warning(
            "Upload your original dataset in the sidebar "
            "to view the analysis report."
        )

    else:

        st.subheader("1. Dataset Overview")

        c1, c2, c3 = st.columns(3)

        c1.metric("Total Records", format_number(len(analysis_df)))

        c2.metric("Total Columns", format_number(len(analysis_df.columns)))

        c3.metric(
            "Missing Values",
            format_number(int(analysis_df.isnull().sum().sum()))
        )

        st.write("Dataset Preview")

        st.dataframe(
            analysis_df.head(10),
            use_container_width=True
        )

        st.divider()

        st.subheader("2. Data Types")

        dtype_df = analysis_df.dtypes.astype(str).value_counts().reset_index()

        dtype_df.columns = ["Data Type", "Column Count"]

        st.dataframe(dtype_df, use_container_width=True)

        st.divider()

        st.subheader("3. Target Variable Analysis")

        if "target" in analysis_df.columns:

            target_counts = (
                analysis_df["target"]
                .value_counts()
                .sort_index()
                .rename(index={
                    0: "No Transaction (0)",
                    1: "Transaction (1)"
                })
            )

            target_data = target_counts.reset_index()

            target_data.columns = ["Customer Class", "Count"]

            left, right = st.columns(2)

            with left:

                fig = px.pie(
                    target_data,
                    names="Customer Class",
                    values="Count",
                    hole=0.5
                )

                st.plotly_chart(fig, use_container_width=True)

            with right:

                fig = px.bar(
                    target_data,
                    x="Customer Class",
                    y="Count",
                    color="Customer Class"
                )

                st.plotly_chart(fig, use_container_width=True)

        else:

            st.info(
                "The uploaded dataset has no target column. "
                "Target analysis requires labeled data."
            )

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

        if available_features:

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

            corr_df.columns = ["Feature", "Absolute Correlation"]

            fig = px.bar(
                corr_df,
                x="Absolute Correlation",
                y="Feature",
                orientation="h",
                title="Top 15 Features by Absolute Correlation with Target"
            )

            st.plotly_chart(fig, use_container_width=True)

        else:

            st.info(
                "Correlation with target requires a labeled dataset."
            )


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

    st.write(
        "Algorithm: Gaussian Naive Bayes"
    )

    st.write(
        "Preprocessing: StandardScaler"
    )

    st.write(
        "Prediction classes: 0 = No Transaction, 1 = Transaction"
    )

    st.write(
        "Model output: Predicted class and transaction probability."
    )

    st.divider()

    st.subheader("Evaluation Metrics")

    st.warning(
        "Accuracy, precision, recall, F1-score, ROC-AUC and "
        "confusion matrix are not stored in the saved model package. "
        "They are intentionally not displayed as invented values. "
        "We can add your actual Phase 12 test results in a later update."
    )

    st.write(
        "The model predicts whether a customer is likely to make "
        "a future transaction. It does not predict transaction amount."
    )


# =========================================================
# 13. DOWNLOAD REPORTS
# =========================================================

elif page == "Download Reports":

    st.title("📥 Download Reports")

    if prediction_results is not None:

        st.success("Prediction report is available.")

        st.write(
            "Download the complete customer transaction prediction report."
        )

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
            len(prediction_results)
        )

        st.write(
            "Predicted Transactions:",
            int(
                (prediction_results["Predicted_Target"] == 1).sum()
            )
        )

        st.write(
            "Predicted No Transactions:",
            int(
                (prediction_results["Predicted_Target"] == 0).sum()
            )
        )

    else:

        st.info(
            "Upload a customer CSV in the sidebar and complete "
            "the prediction to download a report."
        )


# =========================================================
# 14. FOOTER
# =========================================================

st.divider()

st.caption(
    "Customer Transaction Prediction | Banking Analytics Dashboard | "
    "Gaussian Naive Bayes Machine Learning Model"
)