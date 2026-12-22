# Dashboard Sentimen MBG (SVM Linear dan SVM RBF)

## Isi folder
- `app.py`                  aplikasi Streamlit (Dashboard, Prediksi Sentimen, Informasi Model, Tentang)
- `praproses.py`            cleaning, normalisasi, stopword, stemming (sama dengan Notebook 2)
- `latih_simpan_model.py`   melatih dan menyimpan model akhir (jalankan sekali)
- `.streamlit/config.toml`  tema gelap
- `requirements.txt`

## Langkah
1. Jalankan `3_labeling_final.py` dan `4_hasil_bab4.py` (menghasilkan `data_labeled.csv` dan `hasil_bab4.json`).
2. Simpan kamus normalisasi Notebook 2 sebagai `kamus_normalisasi.json`
   (lihat `../deployment_streamlit/1_simpan_kamus_notebook2.py`).
3. Jalankan `python latih_simpan_model.py` dengan `FOLDER_PROJECT` menunjuk ke folder berisi tiga berkas di atas.
   Hasilnya: `model_linear.joblib`, `model_rbf.joblib`, `info_model.json`, `kamus_normalisasi.json` di folder ini.
4. Isi `requirements.txt` dengan versi scikit-learn yang tercetak pada langkah 3.
5. `pip install -r requirements.txt`, lalu `streamlit run app.py`.

## Deploy ke Streamlit Community Cloud
Unggah seluruh isi folder ini (termasuk berkas .joblib, .json, dan `.streamlit`) ke repositori GitHub,
lalu pilih `app.py` sebagai berkas utama di share.streamlit.io.
