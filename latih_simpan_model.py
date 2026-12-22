# ============================================================================
# LATIH DAN SIMPAN MODEL UNTUK APLIKASI STREAMLIT (jalankan SEKALI)
# ============================================================================
# Masukan (taruh di FOLDER_PROJECT):
#   data_labeled.csv        hasil 3_labeling_final.py  (kolom teks_stemmed, label, split)
#   hasil_bab4.json         hasil 4_hasil_bab4.py      (parameter terbaik dan metrik)
#   kamus_normalisasi.json  kamus normalisasi Notebook 2 (lihat 1_simpan_kamus_notebook2.py)
# Keluaran (disalin ke folder aplikasi ini):
#   model_linear.joblib, model_rbf.joblib, info_model.json
#
# Model dilatih pada DATA LATIH saja dengan parameter terbaik dari hasil_bab4.json,
# sehingga sama dengan model yang diuji pada Bab IV.
# ============================================================================
import os, json, shutil
import joblib                                    # menyimpan model ke berkas
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC, SVC

try:
    from google.colab import drive
    drive.mount('/content/drive')
    FOLDER_PROJECT = '/content/drive/MyDrive/skripsi'
except ImportError:
    FOLDER_PROJECT = os.environ.get('FOLDER_PROJECT', '.')
FOLDER_APP = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else '.'
RANDOM_STATE = 42

df = pd.read_csv(f'{FOLDER_PROJECT}/data_labeled.csv')            # data berlabel dua kelas
df['teks_stemmed'] = df['teks_stemmed'].fillna('').astype(str)
latih = df[df['split'] == 'train']                                # hanya data latih
with open(f'{FOLDER_PROJECT}/hasil_bab4.json', encoding='utf-8') as f:
    hasil = json.load(f)                                          # parameter terbaik dari Bab IV

def bangun(nama):
    """Bangun pipeline TF-IDF + SVM dengan parameter terbaik hasil Randomized Search."""
    p = hasil['model'][nama]['param_terbaik']
    tfidf = TfidfVectorizer(min_df=2, sublinear_tf=True, ngram_range=tuple(p['ngram_range']))
    if nama == 'SVM Linear':
        clf = LinearSVC(C=p['C'], class_weight='balanced', max_iter=10000, random_state=RANDOM_STATE)
    else:
        clf = SVC(kernel='rbf', C=p['C'], gamma=p['gamma'], class_weight='balanced')
    return Pipeline([('tfidf', tfidf), ('clf', clf)])

info = {'data': hasil['data'], 'baseline': hasil.get('baseline'), 'mcnemar': hasil.get('mcnemar'),
        'versi_sklearn': sklearn.__version__, 'model': {}}
for nama, berkas in [('SVM Linear', 'model_linear.joblib'), ('SVM RBF', 'model_rbf.joblib')]:
    model = bangun(nama).fit(latih['teks_stemmed'], latih['label'])   # latih pada data latih
    joblib.dump(model, f'{FOLDER_APP}/{berkas}')
    m = hasil['model'][nama]                                          # ringkasan metrik untuk dashboard
    info['model'][nama] = {
        'param': m['param_terbaik'],
        'fitur': int(len(model.named_steps['tfidf'].vocabulary_)),
        'uji_accuracy': m['uji_accuracy'], 'uji_macro_f1': m['uji_macro_f1'],
        'uji_macro_precision': m.get('uji_macro_precision'), 'uji_macro_recall': m.get('uji_macro_recall'),
        'cv_accuracy_rata': m['cv_accuracy_rata'], 'cv_accuracy_std': m['cv_accuracy_std'],
        'per_kelas': m.get('per_kelas'), 'confusion_matrix': m.get('confusion_matrix')}
    print(f'{nama}: tersimpan {berkas} ({info["model"][nama]["fitur"]} fitur)')

with open(f'{FOLDER_APP}/info_model.json', 'w', encoding='utf-8') as f:
    json.dump(info, f, ensure_ascii=False, indent=2)
kamus_project = os.path.abspath(os.path.join(FOLDER_PROJECT, 'kamus_normalisasi.json'))
kamus_app = os.path.abspath(os.path.join(FOLDER_APP, 'kamus_normalisasi.json'))
if os.path.exists(kamus_project):                                    # salin kamus ke folder aplikasi
    if os.path.normcase(kamus_project) != os.path.normcase(kamus_app):
        shutil.copy(kamus_project, kamus_app)
print('\nVersi scikit-learn:', sklearn.__version__, '-> tulis di requirements.txt: scikit-learn==' + sklearn.__version__)
