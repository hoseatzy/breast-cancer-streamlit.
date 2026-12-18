import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    RocCurveDisplay
)

st.set_page_config(
    page_title="Breast Cancer Classification",
    page_icon="🎗️",
    layout="wide"
)

@st.cache_data
def load_data():
    """Load Wisconsin Diagnostic Breast Cancer data (569 rows, 30 features)."""
    bunch = load_breast_cancer()
    X = pd.DataFrame(bunch.data, columns=bunch.feature_names)
    # Scikit-learn encodes malignant=0 and benign=1.
    # Convert to the more intuitive target: malignant=1, benign=0.
    y = pd.Series((bunch.target == 0).astype(int), name="diagnosis")
    df = X.copy()
    df["diagnosis"] = y.map({0: "Benign", 1: "Malignant"})
    return X, y, df

X, y, df = load_data()

@st.cache_resource
def train_model(model_name):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    if model_name == "Logistic Regression":
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=3000, random_state=42))
        ])
    else:
        model = RandomForestClassifier(
            n_estimators=300, random_state=42, class_weight="balanced"
        )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc")

    return model, X_train, X_test, y_train, y_test, predictions, probabilities, cv_scores

st.title("🎗️ Breast Cancer Wisconsin Classification")
st.caption("Aplikasi Machine Learning untuk klasifikasi tumor jinak (Benign) dan ganas (Malignant).")
st.info(
    "Catatan: Aplikasi ini dibuat untuk tujuan pembelajaran dan demonstrasi machine learning, "
    "bukan untuk diagnosis atau pengambilan keputusan medis."
)

with st.sidebar:
    st.header("Pengaturan Model")
    model_name = st.selectbox(
        "Pilih algoritma",
        ["Logistic Regression", "Random Forest"]
    )
    st.markdown("---")
    st.write("**Dataset:** Wisconsin Diagnostic Breast Cancer")
    st.write("**Jumlah data:** 569")
    st.write("**Jumlah fitur:** 30")
    st.write("**Target:** Benign / Malignant")

model, X_train, X_test, y_train, y_test, y_pred, y_prob, cv_scores = train_model(model_name)

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Dashboard & EDA",
    "🧹 Preprocessing",
    "📈 Evaluasi Model",
    "🔎 Prediksi"
])

with tab1:
    st.subheader("Ringkasan Dataset")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Data", f"{len(df):,}")
    c2.metric("Jumlah Fitur", f"{X.shape[1]}")
    c3.metric("Benign", f"{(y == 0).sum():,}")
    c4.metric("Malignant", f"{(y == 1).sum():,}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Distribusi kelas tumor**")
        counts = df["diagnosis"].value_counts().reindex(["Benign", "Malignant"])
        fig, ax = plt.subplots()
        ax.bar(counts.index, counts.values)
        ax.set_ylabel("Jumlah data")
        ax.set_xlabel("Diagnosis")
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown("**Distribusi fitur mean radius**")
        fig, ax = plt.subplots()
        sns.histplot(
            data=df, x="mean radius", hue="diagnosis",
            bins=25, kde=True, element="step", ax=ax
        )
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("**Statistik deskriptif**")
    st.dataframe(X.describe().T, use_container_width=True)

    st.markdown("**Korelasi antarfitur (10 fitur pertama)**")
    corr = X.iloc[:, :10].corr()
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("Lihat contoh data"):
        preview = df.copy()
        st.dataframe(preview.head(10), use_container_width=True)

with tab2:
    st.subheader("Data Preprocessing")
    st.write("Target diubah menjadi angka: **Benign = 0** dan **Malignant = 1**.")
    st.write("Pemeriksaan missing value:")
    missing = X.isnull().sum().sum()
    st.metric("Total missing values", int(missing))
    st.write(
        "Data dibagi menggunakan train-test split sebesar 80:20 dengan "
        "`stratify=y` dan `random_state=42` agar proporsi kelas tetap terjaga."
    )
    a, b = st.columns(2)
    a.metric("Data training", len(X_train))
    b.metric("Data testing", len(X_test))
    st.write(
        "Pada Logistic Regression, StandardScaler diterapkan melalui Pipeline "
        "agar proses scaling hanya dipelajari dari data training dan menghindari data leakage. "
        "Random Forest menggunakan fitur asli tanpa scaling."
    )

with tab3:
    st.subheader(f"Evaluasi {model_name}")
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_prob)
    }
    cols = st.columns(5)
    for col, (label, value) in zip(cols, metrics.items()):
        col.metric(label, f"{value:.3f}")

    left, right = st.columns(2)
    with left:
        st.markdown("**Confusion Matrix**")
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        fig, ax = plt.subplots()
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Benign", "Malignant"],
            yticklabels=["Benign", "Malignant"]
        )
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.markdown("**ROC Curve**")
        fig, ax = plt.subplots()
        RocCurveDisplay.from_predictions(y_test, y_prob, ax=ax)
        ax.set_title("ROC Curve")
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("**Classification Report**")
    report = classification_report(
        y_test, y_pred, target_names=["Benign", "Malignant"],
        output_dict=True, zero_division=0
    )
    st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)
    st.metric("Rata-rata ROC-AUC 5-Fold Cross Validation", f"{cv_scores.mean():.3f}")
    st.caption(f"Standar deviasi ROC-AUC CV: {cv_scores.std():.3f}")

with tab4:
    st.subheader("Prediksi Data Tumor")
    st.write(
        "Masukkan nilai 30 fitur karakteristik sel tumor. Nilai awal menggunakan "
        "rata-rata dataset sebagai contoh; ubah nilainya untuk mencoba prediksi."
    )
    defaults = X.median()
    with st.form("prediction_form"):
        values = {}
        feature_names = list(X.columns)
        for start in range(0, len(feature_names), 3):
            cols = st.columns(3)
            for col, feature in zip(cols, feature_names[start:start+3]):
                with col:
                    values[feature] = st.number_input(
                        feature,
                        min_value=0.0,
                        value=float(defaults[feature]),
                        format="%.4f",
                        help="Masukkan nilai numerik sesuai fitur dataset."
                    )
        submitted = st.form_submit_button("Prediksi Tumor", type="primary")

    if submitted:
        input_df = pd.DataFrame([values], columns=X.columns)
        prediction = int(model.predict(input_df)[0])
        probability = float(model.predict_proba(input_df)[0, 1])
        if prediction == 1:
            st.error("Hasil model: MALIGNANT (indikasi kelas tumor ganas)")
        else:
            st.success("Hasil model: BENIGN (indikasi kelas tumor jinak)")
        st.write(f"Probabilitas kelas Malignant menurut model: **{probability:.2%}**")
        st.warning(
            "Hasil ini hanya prediksi model dari dataset penelitian. "
            "Hasil tidak boleh digunakan sebagai diagnosis medis."
        )

st.markdown("---")
st.caption("Project pembelajaran Machine Learning • Breast Cancer Wisconsin Diagnostic Dataset")
