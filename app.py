"""Dashboard klasifikasi sentimen komentar YouTube tentang program MBG.

SVM kernel linear dan SVM kernel RBF dengan fitur TF-IDF. Alur: pengguna mengetik teks,
teks diproses (cleaning -> normalisasi -> stopword -> stemming), lalu model memberi sentimen
Positif atau Negatif.   Jalankan:  streamlit run app.py
"""
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

import praproses                                   # fungsi praproses yang sama dengan penelitian

FOLDER = Path(__file__).parent
MODEL_BERKAS = {'SVM Kernel Linear': 'model_linear.joblib', 'SVM Kernel RBF': 'model_rbf.joblib'}
KUNCI_INFO = {'SVM Kernel Linear': 'SVM Linear', 'SVM Kernel RBF': 'SVM RBF'}   # nama di info_model.json
IKON = {'Positif': '🟢', 'Negatif': '🔴'}
WARNA = {'Positif': '#2ECC71', 'Negatif': '#E74C3C'}

st.set_page_config(page_title='Analisis Sentimen MBG', page_icon='📊', layout='wide')

# ----------------------------------------------------------------------- gaya
# CSS kecil agar tampilan rapi: kartu metrik, kartu hasil, dan jarak antar bagian.
st.markdown("""
<style>
.block-container {padding-top: 2.2rem; max-width: 1150px;}
h1 {font-weight: 700; letter-spacing: -0.5px;}
.kartu {background:#161B26; border:1px solid #232A3A; border-radius:14px; padding:18px 20px;}
.kartu .judul {color:#8B93A7; font-size:0.82rem; margin-bottom:4px;}
.kartu .nilai {font-size:1.9rem; font-weight:700;}
.hasil {border-radius:16px; padding:26px; text-align:center; border:1px solid #232A3A; background:#161B26;}
.hasil .label {font-size:2.2rem; font-weight:800;}
.hasil .ket {color:#8B93A7; font-size:0.85rem;}
.sub {color:#8B93A7;}
hr {border-color:#232A3A;}
</style>""", unsafe_allow_html=True)


def kartu(judul, nilai):
    """Tampilkan satu kartu angka."""
    st.markdown(f'<div class="kartu"><div class="judul">{judul}</div><div class="nilai">{nilai}</div></div>',
                unsafe_allow_html=True)


# ------------------------------------------------------------ sumber daya
@st.cache_resource(show_spinner='Memuat model ...')
def muat_semua():
    """Muat model, kamus normalisasi, stopword, stemmer, dan info penelitian (sekali saja)."""
    model = {n: joblib.load(FOLDER / b) for n, b in MODEL_BERKAS.items()}
    kamus = praproses.muat_kamus(FOLDER / 'kamus_normalisasi.json')
    with open(FOLDER / 'info_model.json', encoding='utf-8') as f:
        info = json.load(f)
    return model, kamus, praproses.buat_stopword(), praproses.buat_stemmer(), info


try:
    MODEL, KAMUS, STOPWORD, STEMMER, INFO = muat_semua()
except FileNotFoundError as e:
    st.error(f'Berkas tidak ditemukan: **{Path(str(e.filename)).name}**. Jalankan `latih_simpan_model.py` '
             'dan pastikan `kamus_normalisasi.json` berada di folder yang sama dengan `app.py`.')
    st.stop()


@st.cache_data(show_spinner=False)
def proses(teks):
    """Praproses satu teks; hasil di-cache agar stemming tidak diulang."""
    return praproses.praproses_bertahap(teks, KAMUS, STOPWORD, STEMMER)


def prediksi(nama, teks_stemmed):
    """Kembalikan (label, skor keputusan, kata berpengaruh, ada_kata_dikenal).
    Skor keputusan > 0 -> Positif, < 0 -> Negatif (jarak dari batas pemisah)."""
    model = MODEL[nama]
    vektor = model.named_steps['tfidf'].transform([teks_stemmed])
    ada_kata = vektor.nnz > 0                                  # apakah ada kata yang dikenal model
    skor = float(model.decision_function([teks_stemmed])[0])
    label = str(model.classes_[1] if skor > 0 else model.classes_[0])
    kata = []
    clf = model.named_steps['clf']
    if hasattr(clf, 'coef_') and ada_kata:                     # hanya kernel linear punya bobot per kata
        nama_fitur = model.named_steps['tfidf'].get_feature_names_out()
        kontribusi = vektor.multiply(clf.coef_[0]).tocoo()      # bobot TF-IDF x koefisien model
        kata = sorted([(nama_fitur[j], float(v)) for j, v in zip(kontribusi.col, kontribusi.data)],
                      key=lambda x: -abs(x[1]))[:6]
    return label, skor, kata, ada_kata


# --------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown('### 📊 Menu')
    halaman = st.radio('Pilih halaman', ['Dashboard', 'Prediksi Sentimen', 'Informasi Model', 'Tentang'],
                       label_visibility='collapsed')
    st.success('Model berhasil dimuat')
    st.markdown('---')
    st.markdown('**Algoritma**  \nSupport Vector Machine')
    st.markdown('**Fitur**  \nTF-IDF')
    st.markdown(f'**Kelas**  \nPositif dan Negatif')

st.title('📊 Analisis Sentimen Publik terhadap Program MBG')
st.markdown('<span class="sub">Klasifikasi komentar YouTube tentang Makan Bergizi Gratis dengan '
            '<b>SVM kernel linear</b> dan <b>SVM kernel RBF</b>.</span>', unsafe_allow_html=True)
st.markdown('---')

# --------------------------------------------------------------------- Dashboard
if halaman == 'Dashboard':
    st.subheader('📈 Dashboard')
    d = INFO['data']
    m_lin, m_rbf = INFO['model']['SVM Linear'], INFO['model']['SVM RBF']
    c = st.columns(4)
    with c[0]: kartu('Total data berlabel', f"{d['total']:,}".replace(',', '.'))
    with c[1]: kartu('Data latih / uji', f"{d['latih']:,} / {d['uji']:,}".replace(',', '.'))
    with c[2]: kartu('Accuracy uji (linear)', f"{m_lin['uji_accuracy']:.2%}".replace('.', ','))
    with c[3]: kartu('Accuracy uji (RBF)', f"{m_rbf['uji_accuracy']:.2%}".replace('.', ','))
    st.write('')
    kiri, kanan = st.columns(2)
    with kiri:
        st.markdown('**Distribusi label**')
        dist = pd.Series(d['kelas_total']).reindex(['Positif', 'Negatif'])
        st.bar_chart(dist, color='#4F8BF9')
    with kanan:
        st.markdown('**Perbandingan kinerja pada data uji**')
        tabel = pd.DataFrame({
            'Model': ['SVM Kernel Linear', 'SVM Kernel RBF'],
            'Accuracy': [m_lin['uji_accuracy'], m_rbf['uji_accuracy']],
            'Macro-F1': [m_lin['uji_macro_f1'], m_rbf['uji_macro_f1']]}).set_index('Model')
        st.dataframe(tabel.style.format('{:.4f}'))
        if INFO.get('mcnemar'):
            st.caption(f"Uji McNemar: p = {INFO['mcnemar']['p_value']:.4f}. Jika p ≥ 0,05, selisih kedua "
                       "kernel tidak signifikan secara statistik.")

# ------------------------------------------------------------ Prediksi Sentimen
elif halaman == 'Prediksi Sentimen':
    st.subheader('📝 Prediksi Sentimen')
    st.markdown('<span class="sub">Masukkan komentar mengenai program MBG. Sistem memproses teks secara otomatis, '
                'lalu model SVM menentukan sentimennya.</span>', unsafe_allow_html=True)
    nama_model = st.radio('Model', list(MODEL_BERKAS), horizontal=True)
    teks = st.text_area('Teks komentar', height=130,
                        placeholder='Contoh: Programnya bagus sekali, anak-anak jadi lebih semangat sekolah')

    if 'riwayat' not in st.session_state:
        st.session_state.riwayat = []
    if st.button('🔍 Analisis Sentimen', type='primary'):
        if not teks.strip():
            st.warning('Teks masih kosong.')
        else:
            hasil = proses(teks)
            label, skor, kata, ada_kata = prediksi(nama_model, hasil['teks_stemmed'])
            if not hasil['teks_stemmed'].strip() or not ada_kata:
                st.warning('Tidak ada kata yang dikenali model setelah praproses, sehingga hasil prediksi '
                           'tidak dapat diandalkan. Coba tulis komentar yang lebih lengkap.')
            st.write('')
            kiri, kanan = st.columns([1, 1.4])
            with kiri:
                st.markdown(f'<div class="hasil"><div class="ket">Sentimen</div>'
                            f'<div class="label" style="color:{WARNA[label]}">{IKON[label]} {label}</div>'
                            f'<div class="ket">Skor keputusan: {skor:+.3f}</div></div>', unsafe_allow_html=True)
                st.progress(min(abs(skor) / 2, 1.0), text='Jarak dari batas keputusan (makin jauh, makin yakin)')
            with kanan:
                st.markdown('**Tahap pemrosesan teks**')
                st.dataframe(pd.DataFrame({
                    'Tahap': ['Teks asli', 'Cleaning, huruf kecil, normalisasi', 'Stopword removal', 'Stemming'],
                    'Hasil': list(hasil.values())}), hide_index=True)
                if kata:
                    st.markdown('**Kata yang paling berpengaruh**')
                    st.caption('Kontribusi kata pada skor (hanya untuk kernel linear). Positif mendorong ke Positif, '
                               'negatif mendorong ke Negatif.')
                    st.dataframe(pd.DataFrame(kata, columns=['Kata', 'Kontribusi']).style.format({'Kontribusi': '{:+.3f}'}),
                                 hide_index=True)
            st.session_state.riwayat.insert(0, {
                'Waktu': datetime.now().strftime('%H:%M:%S'), 'Teks': teks.strip()[:120],
                'Model': nama_model, 'Hasil': f'{IKON[label]} {label}'})

    if st.session_state.riwayat:
        st.markdown('---')
        st.markdown('**📜 Riwayat Prediksi**')
        st.dataframe(pd.DataFrame(st.session_state.riwayat), hide_index=True)
        if st.button('Hapus riwayat'):
            st.session_state.riwayat = []
            st.rerun()

# ----------------------------------------------------------------- Info Model
elif halaman == 'Informasi Model':
    st.subheader('⚙️ Informasi Model')
    kolom = st.columns(2)
    for kol, (judul, kunci) in zip(kolom, [('SVM Kernel Linear', 'SVM Linear'), ('SVM Kernel RBF', 'SVM RBF')]):
        m = INFO['model'][kunci]
        with kol:
            st.markdown(f'#### {judul}')
            p = m['param']
            baris = {'ngram_range': str(tuple(p['ngram_range'])), 'C': p['C']}
            if 'gamma' in p: baris['gamma'] = p['gamma']
            baris['Jumlah fitur TF-IDF'] = m['fitur']
            baris['Accuracy cross validation'] = f"{m['cv_accuracy_rata']:.4f} ± {m['cv_accuracy_std']:.4f}"
            baris['Accuracy data uji'] = f"{m['uji_accuracy']:.4f}"
            baris['Macro F1-Score data uji'] = f"{m['uji_macro_f1']:.4f}"
            st.dataframe(pd.DataFrame({'Nilai': {k: str(v) for k, v in baris.items()}}))
            cm = (m.get('confusion_matrix') or {}).get('matriks')
            if cm:
                st.markdown('Confusion matrix data uji')
                st.dataframe(pd.DataFrame(cm, index=['Aktual Negatif', 'Aktual Positif'],
                                          columns=['Prediksi Negatif', 'Prediksi Positif']))
    st.caption(f"Dilatih dengan scikit-learn {INFO.get('versi_sklearn', '-')} pada data latih; "
               "class_weight = balanced; TF-IDF min_df = 2 dan sublinear_tf.")

# --------------------------------------------------------------------- Tentang
else:
    st.subheader('ℹ️ Tentang')
    st.markdown("""
Aplikasi ini adalah implementasi penelitian **Perbandingan Support Vector Machine (SVM) Kernel Linear dan
Kernel Radial Basis Function (RBF) untuk Klasifikasi Sentimen Masyarakat terhadap Program Makan Bergizi
Gratis pada Komentar YouTube**.

**Alur kerja**
1. Pengguna memasukkan teks komentar.
2. Teks dibersihkan (cleaning, huruf kecil), dinormalisasi, dibuang stopword-nya, lalu di-stemming.
3. Teks diubah menjadi vektor TF-IDF.
4. Model SVM yang dipilih menghitung skor keputusan dan menentukan sentimen **Positif** atau **Negatif**.

**Catatan**
- Model dilatih dengan label hasil InSet Lexicon termodifikasi tanpa validasi manual, sehingga hasilnya
  mengikuti pola label tersebut.
- Komentar netral tidak termasuk kelas, jadi komentar tanpa muatan sentimen tetap dipaksa masuk ke salah satu kelas.
""")
