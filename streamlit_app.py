import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, classification_report
import time
import joblib
import os
import io

# Konfigurasi halaman
st.set_page_config(page_title="Sistem Kelayakan Pinjaman - SVM", layout="wide")

# Sidebar untuk navigasi
menu = st.sidebar.radio(
    "Pilih Tahap CRISP-DM:",
    ["Business Understanding", "Data Understanding", "Data Preparation",
     "Modeling", "Evaluation", "Prediksi Baru"]
)

if os.path.exists("svm_model.pkl"):
    st.session_state["model"] = joblib.load("svm_model.pkl")
    st.session_state["scaler"] = joblib.load("scaler.pkl")
    st.session_state["encoder_cols"] = joblib.load("encoder_cols.pkl")
    st.session_state["num_cols"] = joblib.load("num_cols.pkl")
# -----------------------------------------
# BUSINESS UNDERSTANDING
# -----------------------------------------
if menu == "Business Understanding":
    st.title("Business Understanding")
    st.write("""
    Penentuan kelayakan pinjaman merupakan aspek penting dalam dunia perbankan 
    untuk meminimalkan risiko kredit macet. 
    Aplikasi ini bertujuan untuk:
    1. Mengimplementasikan algoritma Support Vector Machine (SVM) 
       dalam menentukan kelayakan pinjaman.
    2. Memberikan evaluasi akurasi model pada data historis.
    """)

# -----------------------------------------
# DATA UNDERSTANDING
# -----------------------------------------
elif menu == "Data Understanding":
    st.title("Data Understanding")
    uploaded_file = st.file_uploader("Upload Dataset CSV", type=["csv"])
    
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
        st.session_state["raw_data"] = df
        
        # --- Info dataset
        st.subheader("Informasi Dataset")
        buffer = io.StringIO()
        df.info(buf=buffer)
        info_str = buffer.getvalue()
        st.text(info_str)
        
        # --- Dimensi dataset
        st.write(f"Jumlah baris: **{df.shape[0]}**")
        st.write(f"Jumlah kolom: **{df.shape[1]}**")

        # --- Cek duplikasi
        duplicate_count = df.duplicated().sum()
        st.write(f"Jumlah data duplikat: {duplicate_count}")

        # Jika ada duplikasi, tampilkan tombol untuk menghapus
        if duplicate_count > 0:
            if st.button("Hapus Duplikasi"):
                df = df.drop_duplicates()
                st.success(f"Data duplikat berhasil dihapus. Jumlah data sekarang: {df.shape[0]}")

        
        # --- Missing values
        st.subheader("Jumlah Missing Value per Kolom")
        missing = df.isnull().sum()
        st.write(missing[missing > 0] if missing.sum() > 0 else "Tidak ada missing value")
        
        # --- Statistik deskriptif
        st.subheader("Statistik Deskriptif")
        st.write(df.describe())
        
        # --- Distribusi target
        if "loan_status" in df.columns:
            st.subheader("Distribusi Target (loan_status)")
            st.bar_chart(df["loan_status"].value_counts())
        
        # --- Korelasi numerik
        st.subheader("Korelasi Antar Variabel Numerik")
        numeric_df = df.select_dtypes(include=[np.number])
        if not numeric_df.empty:
            corr = numeric_df.corr()
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.heatmap(corr, annot=True, cmap="coolwarm", ax=ax)
            st.pyplot(fig)
        
        # --- Distribusi variabel numerik
        st.subheader("Distribusi Variabel Numerik (Histogram & Boxplot)")
        numeric_cols = numeric_df.columns.tolist()
        if numeric_cols:
            selected_num = st.selectbox("Pilih fitur numerik", numeric_cols)
            fig2, ax2 = plt.subplots(1, 2, figsize=(12, 5))
            sns.histplot(df[selected_num], kde=True, ax=ax2[0])
            ax2[0].set_title("Histogram")
            sns.boxplot(x=df[selected_num], ax=ax2[1])
            ax2[1].set_title("Boxplot")
            st.pyplot(fig2)
        
        # --- Distribusi variabel kategorikal
        st.subheader("Distribusi Variabel Kategorikal")
        categorical_df = df.select_dtypes(include=["object"])
        if not categorical_df.empty:
            selected_cat = st.selectbox("Pilih fitur kategorikal", categorical_df.columns)
            fig3, ax3 = plt.subplots()
            sns.countplot(data=df, x=selected_cat, ax=ax3)
            plt.xticks(rotation=45)
            st.pyplot(fig3)
        
        st.success(f"Dataset berhasil dimuat dengan {df.shape[0]} baris dan {df.shape[1]} kolom.")
    else:
        st.info("Silakan upload dataset CSV.")


# -----------------------------------------
# DATA PREPARATION
# -----------------------------------------
elif menu == "Data Preparation":
    st.title("Data Preparation (Cleaning & Transformasi)")

    if "raw_data" in st.session_state:
        df = st.session_state["raw_data"].copy()

        # --- Cleaning: hapus duplikasi
        df.drop_duplicates(inplace=True)

        # --- Missing values
        for col in df.select_dtypes(include=['float64', 'int64']).columns:
            df[col].fillna(df[col].median(), inplace=True)
        for col in df.select_dtypes(include=['object']).columns:
            df[col].fillna(df[col].mode()[0], inplace=True)

        # --- Feature Engineering
        df['loan_to_credit_ratio'] = df['loan_amnt'] / df['credit_score']

        # --- Binary Encoding
        df['person_gender'] = df['person_gender'].map({'female': 0, 'male': 1})
        df['previous_loan_defaults_on_file'] = df['previous_loan_defaults_on_file'].map({'No': 0, 'Yes': 1})

        # --- One Hot Encoding
        df = pd.get_dummies(df, columns=['person_education', 'person_home_ownership', 'loan_intent'], drop_first=True)

        # --- Normalisasi
        numerical_columns = [
            'person_age', 'person_income', 'person_emp_exp',
            'loan_amnt', 'loan_int_rate', 'loan_percent_income',
            'cb_person_cred_hist_length', 'credit_score', 'loan_to_credit_ratio'
        ]
        scaler = MinMaxScaler()
        df[numerical_columns] = scaler.fit_transform(df[numerical_columns])
        st.session_state["scaler"] = scaler
        st.session_state["encoder_cols"] = df.columns
        st.session_state["num_cols"] = numerical_columns
        st.session_state["prepared_data"] = df

        st.subheader("Data setelah transformasi")
        st.dataframe(df.head())

        # Tombol download
        st.download_button(
            "Download Dataset yang Sudah Diproses",
            df.to_csv(index=False).encode('utf-8'),
            "prepared_data.csv",
            "text/csv"
        )

        st.success(f"Jumlah data setelah preprocessing: {df.shape[0]} baris, {df.shape[1]} kolom")
    else:
        st.warning("Lakukan Data Understanding terlebih dahulu dan upload dataset.")

# -----------------------------------------
# MODELING
# -----------------------------------------

elif menu == "Modeling":
    st.title("Modeling dengan SVM")

    if "prepared_data" in st.session_state:
        df = st.session_state["prepared_data"]
        X = df.drop('loan_status', axis=1)
        y = df['loan_status']

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        model_path = "svm_model.pkl"

        # --- Cek apakah model sudah ada ---
        if os.path.exists(model_path):
            st.info("Model sudah ada, memuat model yang tersimpan...")
            model = joblib.load(model_path)
            scaler = joblib.load("scaler.pkl")
            encoder_cols = joblib.load("encoder_cols.pkl")
            num_cols = joblib.load("num_cols.pkl")

            st.session_state["model"] = model
            st.session_state["scaler"] = scaler
            st.session_state["encoder_cols"] = encoder_cols
            st.session_state["num_cols"] = num_cols
            st.session_state["X_test"] = X_test
            st.session_state["y_test"] = y_test

        else:
            # Param Grid
            param_grid = [
                {'kernel': ['linear'], 'C': [0.1, 1, 10]},
                {'kernel': ['rbf'], 'C': [0.1, 1, 10], 'gamma': ['scale', 0.1, 1]},
                {'kernel': ['poly'], 'C': [0.1, 1], 'degree': [2, 3], 'gamma': ['scale']}
            ]

            with st.spinner('Sedang melatih model... Mohon tunggu'):
                grid = GridSearchCV(SVC(), param_grid, cv=3, n_jobs=-1)
                grid.fit(X_train, y_train)

            # Simpan model dan komponen preprocessing
            joblib.dump(grid.best_estimator_, model_path)
            joblib.dump(st.session_state["scaler"], "scaler.pkl")
            joblib.dump(st.session_state["encoder_cols"], "encoder_cols.pkl")
            joblib.dump(st.session_state["num_cols"], "num_cols.pkl")

            st.success(f"Model berhasil dilatih dan disimpan. Best Parameters: {grid.best_params_}")

            st.session_state["model"] = grid.best_estimator_
            st.session_state["X_test"] = X_test
            st.session_state["y_test"] = y_test
    else:
        st.warning("Lakukan Data Preparation terlebih dahulu.")


# -----------------------------------------
# EVALUATION
# -----------------------------------------
elif menu == "Evaluation":
    st.title("Evaluation")
    if "model" in st.session_state:
        model = st.session_state["model"]
        X_test = st.session_state["X_test"]
        y_test = st.session_state["y_test"]

        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)

        st.subheader("Confusion Matrix")
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["Default", "Paid"],
                    yticklabels=["Default", "Paid"])
        st.pyplot(fig)

        st.subheader("Classification Report")
        report = classification_report(y_test, y_pred, target_names=["Default", "Paid"])
        st.text(report)
    else:
        st.warning("Model belum tersedia. Jalankan tahap Modeling dahulu.")

# ========================
# 6. PREDIKSI BARU
# ========================
elif menu == "Prediksi Baru":
    st.title("Prediksi Kelayakan Pinjaman Baru")
    if "model" in st.session_state:
        # Form input mentah
        gender = st.selectbox("Jenis Kelamin", ["female", "male"])
        previous_default = st.selectbox("Pernah Gagal Bayar?", ["No", "Yes"])
        education = st.selectbox("Pendidikan", ["High School", "Bachelor", "Master"])
        home_ownership = st.selectbox("Status Rumah", ["RENT", "OWN", "MORTGAGE"])
        loan_intent = st.selectbox("Tujuan Pinjaman", ["PERSONAL", "EDUCATION", "MEDICAL"])

        person_age = st.number_input("Usia Pemohon", 18, 100, 30)
        person_income = st.number_input("Pendapatan (USD)", 0, 1000000, 50000)
        person_emp_exp = st.number_input("Pengalaman Kerja (tahun)", 0, 60, 5)
        loan_amnt = st.number_input("Jumlah Pinjaman (USD)", 0, 1000000, 10000)
        loan_int_rate = st.number_input("Suku Bunga (%)", 0.0, 50.0, 10.0)
        loan_percent_income = loan_amnt / max(person_income, 1)
        cb_person_cred_hist_length = st.number_input("Lama Histori Kredit (tahun)", 0, 50, 5)
        credit_score = st.number_input("Skor Kredit", 0, 850, 700)

        if st.button("Prediksi"):
            # Buat dataframe input mentah
            raw_input = pd.DataFrame([{
                "person_age": person_age,
                "person_income": person_income,
                "person_emp_exp": person_emp_exp,
                "loan_amnt": loan_amnt,
                "loan_int_rate": loan_int_rate,
                "loan_percent_income": loan_percent_income,
                "cb_person_cred_hist_length": cb_person_cred_hist_length,
                "credit_score": credit_score,
                "loan_to_credit_ratio": loan_amnt / max(credit_score, 1),
                "person_gender": 1 if gender == "male" else 0,
                "previous_loan_defaults_on_file": 1 if previous_default == "Yes" else 0,
                "person_education": education,
                "person_home_ownership": home_ownership,
                "loan_intent": loan_intent
            }])

            # One Hot Encoding untuk fitur kategorikal (selain gender & default)
            raw_input = pd.get_dummies(
                raw_input,
                columns=["person_education", "person_home_ownership", "loan_intent"],
                drop_first=True
            )

            # Tambahkan kolom yang hilang agar sama dengan model
            for col in st.session_state["encoder_cols"]:
                if col != "loan_status" and col not in raw_input.columns:
                    raw_input[col] = 0

            # Susun ulang kolom sesuai urutan training
            raw_input = raw_input[st.session_state["encoder_cols"].drop("loan_status")]

            # Normalisasi kolom numerik
            raw_input[st.session_state["num_cols"]] = st.session_state["scaler"].transform(
                raw_input[st.session_state["num_cols"]]
            )

            # Prediksi
            prediction = st.session_state["model"].predict(raw_input)[0]
            st.success("Pinjaman Layak" if prediction == 1 else "Pinjaman Tidak Layak")
    else:
        st.warning("Model belum tersedia. Lakukan modeling terlebih dahulu.")


