# Introduction to Machine Learning with Python

> **Implementasi Orisinal & Pendalaman Teoretis — *Introduction to Machine Learning with Python* (O'Reilly)**  
> Tugas Enrichment Machine Learning – Individual Task (Seluruh Bab 1–8)

---

## Identitas Mahasiswa

| Informasi | Keterangan |
|---|---|
| **Nama** | **Muammar Yaldi Fadhil** |
| **NIM** | **101032300019** |
| **Kelas** | **TK-47-03** |
| **Mata Kuliah** | **Machine Learning** |
| **Institusi** | **Telkom University** |

<a href="https://www.oreilly.com/library/view/introduction-to-machine/9781449369880/">
<img alt="Introduction to Machine Learning with Python Cover" src="./cover.png" style="width: 240px; height: auto; padding: 10px;">
</a>

> *Catatan orisinalitas:* Seluruh 8 notebook pada repositori ini ditulis ulang secara mandiri dalam Bahasa Indonesia (kode, komentar, penjelasan teori, rumus LaTeX, dan **27 visualisasi grafik**) serta **dieksekusi langsung** menggunakan `scikit-learn 1.10.0`, `numpy 2.5.5`, dan `pandas 3.1.2` dengan **0 error**.  
> *Catatan dokumen tugas:* Judul header berkas PDF tugas sempat tertulis *"Transformers in Action / Deep Learning"*, namun isi tugas (*Main Objective*, *Task Overview*), tautan Google Drive, dan repositori contoh rujukan merujuk pada buku **Introduction to Machine Learning with Python** karya Andreas C. Müller & Sarah Guido (O'Reilly Media).

---

## Status Pengerjaan

| Milestone | Cakupan Bab | Batas Waktu | Status |
|---|---|---|---|
| **All Chapters** | **Chapter 1 – 8** | Sebelum UAS / Final Exam | **SELESAI (100%, Dieksekusi Lokal)** |

---

## Daftar Isi & Akses Notebook

| # | Notebook | Jumlah Cell | Grafik | Ringkasan Topik | Akses Colab |
|---|---|---:|---:|---|---|
| 01 | [01_Introduction.ipynb](./01_Introduction.ipynb) | 25 | 3 | NumPy, SciPy sparse, matplotlib, pandas, klasifikasi Iris dengan k-NN & variasi `k` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lianaulya/Introduction-to-Machine-Learning-with-Python/blob/main/01_Introduction.ipynb) |
| 02 | [02_Supervised_Learning.ipynb](./02_Supervised_Learning.ipynb) | 24 | 6 | Bias–variance, k-NN, OLS/Ridge/Lasso, LogReg/LinearSVC, Naive Bayes, Decision Tree, `ram_price.csv`, RF, GB, RBF SVC, MLP, probabilitas | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lianaulya/Introduction-to-Machine-Learning-with-Python/blob/main/02_Supervised_Learning.ipynb) |
| 03 | [03_Unsupervised_Learning.ipynb](./03_Unsupervised_Learning.ipynb) | 20 | 7 | Scaling (`Standard`/`MinMax`/`Robust`/`Normalizer`), PCA & rekonstruksi *Digits*, NMF, t-SNE, k-Means/Elbow, Dendrogram, DBSCAN, ARI/NMI/Silhouette | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lianaulya/Introduction-to-Machine-Learning-with-Python/blob/main/03_Unsupervised_Learning.ipynb) |
| 04 | [04_Representing_Data_and_Engineering_Features.ipynb](./04_Representing_Data_and_Engineering_Features.ipynb) | 18 | 4 | One-Hot Encoding (`adult.data`), binning, interaksi/polinomial (`diabetes`), `log1p`, seleksi fitur (Univariate/RF/RFE), domain knowledge (`citibike.csv`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lianaulya/Introduction-to-Machine-Learning-with-Python/blob/main/04_Representing_Data_and_Engineering_Features.ipynb) |
| 05 | [05_Model_Evaluation_and_Improvement.ipynb](./05_Model_Evaluation_and_Improvement.ipynb) | 16 | 4 | Stratified/Shuffle/LOO/Group CV, `GridSearchCV` + heatmap, Nested CV, *imbalanced* digits (9 vs bukan 9), Confusion Matrix, PR-Curve, ROC–AUC | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lianaulya/Introduction-to-Machine-Learning-with-Python/blob/main/05_Model_Evaluation_and_Improvement.ipynb) |
| 06 | [06_Algorithm_Chains_and_Pipelines.ipynb](./06_Algorithm_Chains_and_Pipelines.ipynb) | 14 | 0 | Bukti *data leakage* (R² 0,876 palsu vs −0,079 jujur), `Pipeline`, `make_pipeline`, grid search lintas scaler & model, `ColumnTransformer` (`adult.data`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lianaulya/Introduction-to-Machine-Learning-with-Python/blob/main/06_Algorithm_Chains_and_Pipelines.ipynb) |
| 07 | [07_Working_with_Text_Data.ipynb](./07_Working_with_Text_Data.ipynb) | 16 | 2 | Bag-of-Words (`CountVectorizer`), `min_df` & stopwords, TF-IDF, n-grams + koefisien sentimen, *regex stemming*, topic modeling LDA | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lianaulya/Introduction-to-Machine-Learning-with-Python/blob/main/07_Working_with_Text_Data.ipynb) |
| 08 | [08_Wrapping_Up.ipynb](./08_Wrapping_Up.ipynb) | 13 | 1 | Alur proyek ML end-to-end, *humans in the loop* (*confidence-based routing*), simulasi A/B test (`chi2`), custom `PercentileClipper` di `Pipeline` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lianaulya/Introduction-to-Machine-Learning-with-Python/blob/main/08_Wrapping_Up.ipynb) |

---

## Ringkasan Hasil Eksperimen Utama

- **Bab 1 (Iris k-NN):** `KNeighborsClassifier(n_neighbors=1)` mencapai akurasi uji **94,74%** pada 38 sampel uji terstratifikasi.
- **Bab 2 (Supervised):**
  - Penskalaan fitur mendongkrak akurasi uji `SVC` pada Breast Cancer dari **92,31%** menjadi **97,90%**, dan `MLPClassifier` mencapai **98,60%**.
  - Pada `ram_price.csv`, `DecisionTreeRegressor` gagal mengekstrapolasi harga RAM tahun 2000+, berbeda dengan `LinearRegression` pada skala log.
- **Bab 3 (Unsupervised):** 16 dari 64 komponen PCA mempertahankan **84,94%** varians dataset `load_digits`.
- **Bab 4 (Feature Engineering):**
  - Pada 32.561 baris `adult.data`, `One-Hot Encoding` + `LogisticRegression` mengekstrak faktor terkuat prediktor pendapatan `>50K`.
  - Pada `citibike.csv` (4.212 trip / 248 interval 3 jam), `R²` uji melompat dari **−0,723** (timestamp mentah) menjadi **0,839** (`Ridge` + One-Hot hari & jam + interaksi).
  - Pada Breast Cancer + 30 fitur *noise*, `SelectFromModel` (RF) memilih **28/30** fitur asli dengan akurasi uji **98,60%**.
- **Bab 5 (Evaluasi):** Pada deteksi biner digit `9 vs bukan 9`, `DummyClassifier` memperoleh akurasi **90,00%** tetapi **$F_1$ = 0,0000**, sedangkan `SVC` yang dioptimalkan dengan `roc_auc` mencapai AUC uji **0,9987**.
- **Bab 6 (Pipelines):** Pada data acak murni, seleksi fitur *di luar* CV menghasilkan skor palsu **$R^2$ = 0,8760**, sedangkan di dalam `Pipeline` menghasilkan skor jujur **$R^2$ = −0,0789**.
- **Bab 7 (Teks):** Menggunakan korpus ulasan film sintetis *offline* (696 dokumen, mencakup kasus negasi) agar sepenuhnya *reproducible* tanpa mengunduh arsip IMDb besar (~80 MB). Karena pola kalimat korpus ringkas ini terpisah jelas, akurasi klasifikasi uji mencapai 1,00; pada produksi/data nyata, korpus dapat langsung diganti dengan arsip ulasan IMDb atau `fetch_20newsgroups`.
- **Bab 8 (Penerapan):** Pada *confidence-based routing*, menaikkan *threshold* dari `0,50` ke `0,80` meningkatkan akurasi kasus otomatis dari **98,60%** menjadi **99,23%** (cakupan **90,9%**). Uji A/B simulasi menghasilkan $\chi^2 = 7,0230$ ($p = 0,0080$).

---

## Struktur Repositori & Dataset

```text
Introduction-to-Machine-Learning-with-Python/
├── 01_Introduction.ipynb
├── 02_Supervised_Learning.ipynb
├── 03_Unsupervised_Learning.ipynb
├── 04_Representing_Data_and_Engineering_Features.ipynb
├── 05_Model_Evaluation_and_Improvement.ipynb
├── 06_Algorithm_Chains_and_Pipelines.ipynb
├── 07_Working_with_Text_Data.ipynb
├── 08_Wrapping_Up.ipynb
├── data/
│   ├── adult.data        # Dataset sensus UCI (32.561 baris)
│   ├── citibike.csv      # Data penyewaan sepeda Citi Bike (4.212 baris)
│   └── ram_price.csv     # Harga historis RAM ($/MB)
├── cover.png
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Cara Menjalankan

### Google Colab
Klik tombol **Open in Colab** pada tabel di atas. Seluruh dataset `data/` dilengkapi *fallback* otomatis ke raw URL GitHub repositori ini.

### Lokal
```bash
git clone https://github.com/Lianaulya/Introduction-to-Machine-Learning-with-Python.git
cd Introduction-to-Machine-Learning-with-Python
python -m venv venv
venv\Scripts\activate   # Windows
pip install -r requirements.txt
jupyter notebook
```

---

## Referensi

- Andreas C. Müller & Sarah Guido, *Introduction to Machine Learning with Python: A Guide for Data Scientists*, O'Reilly Media.
- [Halaman Resmi Buku (O'Reilly)](https://www.oreilly.com/library/view/introduction-to-machine/9781449369880/)
- [Tautan Buku (Google Drive)](https://drive.google.com/file/d/1bitlEHE6Syb__5SUA7VOCVKGvzbhYpqO/view?usp=sharing)
- [Dataset Resmi Buku (`amueller/introduction_to_ml_with_python`)](https://github.com/amueller/introduction_to_ml_with_python)
- [Contoh Format Repositori Tugas (`farrelrassya/IntroductionMachineLearningwithpython`)](https://github.com/farrelrassya/IntroductionMachineLearningwithpython)
