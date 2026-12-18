# Breast Cancer Wisconsin Classification — Streamlit

Aplikasi klasifikasi biner tumor menggunakan dataset Breast Cancer Wisconsin Diagnostic (WDBC).

## Fitur
- Dashboard dan Exploratory Data Analysis (EDA)
- Statistik deskriptif, distribusi kelas, histogram, dan heatmap korelasi
- Preprocessing dan stratified train-test split 80:20
- Logistic Regression dan Random Forest
- Accuracy, Precision, Recall, F1-Score, ROC-AUC
- Confusion Matrix, ROC Curve, dan 5-fold cross-validation
- Form prediksi dengan 30 fitur

## Dataset
Aplikasi memakai dataset Wisconsin Diagnostic Breast Cancer bawaan `scikit-learn`:
- 569 sampel
- 30 fitur numerik
- 2 kelas: Benign dan Malignant

Target dikodekan ulang menjadi Benign=0 dan Malignant=1.

## Menjalankan di komputer
Disarankan menggunakan Python 3.10 atau 3.11.

```bash
python -m venv venv
```

Windows:
```bash
venv\Scripts\activate
```

Install library:
```bash
pip install -r requirements.txt
```

Jalankan:
```bash
streamlit run app.py
```

Browser biasanya terbuka otomatis di `http://localhost:8501`.

## Upload ke GitHub
1. Buat repository baru di GitHub, misalnya `breast-cancer-streamlit`.
2. Upload `app.py`, `requirements.txt`, `README.md`, dan `.gitignore`.
3. Pastikan file `app.py` berada di root repository.

## Deploy gratis dengan Streamlit Community Cloud
1. Buka https://share.streamlit.io/ dan login menggunakan akun GitHub.
2. Pilih **Create app**.
3. Pilih repository `breast-cancer-streamlit`.
4. Branch: `main`.
5. Main file path: `app.py`.
6. Klik **Deploy**.
7. Tunggu proses instalasi dan deployment selesai. Aplikasi akan mendapatkan URL publik `*.streamlit.app`.

## Catatan
Aplikasi ini untuk pembelajaran, bukan alat diagnosis medis. Dataset publik memiliki keterbatasan dan hasil model tidak menggantikan pemeriksaan tenaga medis.
