
from dotenv import load_dotenv
import os

from openai import OpenAI

import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="AI Data Analyst",
    layout="wide"
)

st.title("AI Data Analyst App")


# =========================
# LOAD ENV VARIABLES
# =========================

load_dotenv()

client = OpenAI()


# =========================
# FILE UPLOAD
# =========================

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)


# =========================
# MAIN APP
# =========================

if uploaded_file is not None:

    # READ DATA
    df = pd.read_csv(uploaded_file)

    st.success("Dataset uploaded successfully!")

    # =========================
    # DATA PREVIEW
    # =========================

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # =========================
    # BASIC INFO
    # =========================

    st.subheader("Dataset Shape")
    st.write(df.shape)

    st.subheader("Column Names")
    st.write(df.columns.tolist())

    st.subheader("Missing Values")
    st.write(df.isnull().sum())

    st.subheader("Data Types")
    st.write(df.dtypes)

    # =========================
    # SUMMARY STATS
    # =========================

    st.subheader("Summary Statistics")
    st.dataframe(df.describe())

    # =========================
    # VISUALIZATION
    # =========================

    numeric_columns = df.select_dtypes(include='number').columns

    if len(numeric_columns) > 0:

        selected_column = st.selectbox(
            "Select Numeric Column",
            numeric_columns
        )

        fig = px.histogram(
            df,
            x=selected_column,
            title=f"Distribution of {selected_column}"
        )

        st.plotly_chart(fig, use_container_width=True)

        # CORRELATION HEATMAP
        correlation = df[numeric_columns].corr()

        fig = px.imshow(
            correlation,
            text_auto=True,
            title="Correlation Heatmap"
        )

        st.plotly_chart(fig, use_container_width=True)

    # =========================
    # MACHINE LEARNING
    # =========================

    st.subheader("Machine Learning")

    target_column = st.selectbox(
        "Select Target Column",
        df.columns
    )

    try:

        # PREPARE DATA
        X = df.drop(columns=[target_column])
        y = df[target_column]

        # HANDLE CATEGORICAL VARIABLES
        X = pd.get_dummies(X)

        # REMOVE MISSING VALUES
        X = X.fillna(0)

        # TRAIN TEST SPLIT
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        # MODEL
        model = RandomForestClassifier()

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        st.success(f"Model Accuracy: {accuracy:.2f}")

    except Exception as e:
        st.error(f"ML Error: {e}")

    # =========================
    # AI INSIGHTS
    # =========================

    st.subheader("AI Insights")

    if st.button("Generate AI Insights"):

        sample_data = df.head(10).to_string()

        try:

            response = client.chat.completions.create(
                model="gpt-4.1-mini",
                messages=[
                    {
                        "role": "user",
                        "content": f"""
                        Analyze this dataset sample:

                        {sample_data}

                        Provide business insights,
                        trends, anomalies, and recommendations.
                        """
                    }
                ]
            )

            st.write(response.choices[0].message.content)

        except Exception as e:
            st.error(f"OpenAI Error: {e}")

else:
    st.info("Please upload a CSV file.")