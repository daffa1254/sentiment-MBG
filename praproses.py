"""Fungsi praproses teks untuk aplikasi.

Isinya disalin dari Notebook 2 (CELL 8, 11, 12) supaya teks yang diprediksi
diproses sama persis dengan teks yang dipakai melatih model.
"""
import json
import re
import string
from pathlib import Path

from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

KATA_NEGASI = ["tidak", "bukan", "jangan", "belum", "tanpa"]


def muat_kamus(path="kamus_normalisasi.json"):
    """Kamus normalisasi (kamus alay + tambahan MBG) hasil Notebook 2."""
    with open(Path(path), encoding="utf-8") as f:
        return json.load(f)


def buat_stopword():
    """Stopword Sastrawi tanpa kata negasi (sama dengan Notebook 2, CELL 11)."""
    return [w for w in StopWordRemoverFactory().get_stop_words() if w not in KATA_NEGASI]


def buat_stemmer():
    return StemmerFactory().create_stemmer()


def cleaning_teks(teks):
    teks = str(teks)
    teks = re.sub(r"http\S+|www\.\S+", " ", teks)
    teks = re.sub(r"@\w+", " ", teks)
    teks = re.sub(r"#", " ", teks)
    teks = teks.encode("ascii", "ignore").decode("ascii")
    teks = re.sub(r"\d+", " ", teks)
    teks = teks.translate(str.maketrans("", "", string.punctuation))
    teks = re.sub(r"(.)\1{2,}", r"\1\1", teks)
    teks = re.sub(r"\s+", " ", teks).strip()
    return teks


def normalisasi_kata(teks, kamus):
    return " ".join(kamus.get(k, k) for k in teks.split())


def hapus_stopword(teks, stopword):
    s = set(stopword)
    return " ".join(k for k in teks.split() if k not in s)


def praproses_bertahap(teks, kamus, stopword, stemmer):
    """Kembalikan keempat tahap: teks_asli, teks_bersih, teks_stopword_removed, teks_stemmed."""
    asli = str(teks)
    bersih = normalisasi_kata(cleaning_teks(asli).lower(), kamus)
    tanpa_stop = hapus_stopword(bersih, stopword)
    stemmed = stemmer.stem(tanpa_stop) if tanpa_stop else ""
    return {
        "teks_asli": asli,
        "teks_bersih": bersih,
        "teks_stopword_removed": tanpa_stop,
        "teks_stemmed": stemmed,
    }
