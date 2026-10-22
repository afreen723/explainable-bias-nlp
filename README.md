
# An Explainable Data Science Approach for Automated Misinformation Detection and Feature-Bias Analysis

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.2+-orange.svg)](https://scikit-learn.org/)
[![XAI-SHAP-LIME](https://img.shields.io/badge/XAI-SHAP%20%7C%20LIME-green.svg)](https://shap.readthedocs.io/)

This repository contains the complete implementation, experimental pipelines, Explainable AI (XAI) diagnostics, and demographic fairness auditing framework for automated fake news detection across both long-form news articles and political micro-claims.


## 📌 Key Findings & Highlights

1. **Length Paradigm Disparity:** Classical models reach **>99% accuracy on long-form news articles (ISOT)** due to structural publisher datelines and source tag shortcuts (e.g., *"Reuters"*), but drop sharply to **~60–63% on short political claims (LIAR)**.
2. **Demographic Error Bias:** Baseline classifiers exhibit severe political demographic disparities on micro-claims—yielding a **42.75% False Positive Rate (FPR) gap** between Republican and Democratic speakers.
3. **In-Processing Feature Mitigation:** Stacking one-hot demographic metadata directly onto the sparse TF-IDF feature matrix via `sp.hstack` rebalances classification errors, **reducing the FPR disparity gap by 5.85%** (from 42.75% down to 36.90%) while maintaining competitive accuracy (**59.76%**).

---

## 🏗️ System Architecture

```text
[ Raw Corpus ] ---> [ Text Cleaning & POS Profiling ] 
                            |
                            v
                [ TF-IDF Feature Extraction ]
                            |
               +------------+------------+
               |                         |
       [ Sparse Text Matrix ]   [ One-Hot Demographic Vectors ]
               |                         |
               +------------+------------+
                            |
                            v
            [ sp.hstack Feature Concatenation ]
                            |
                            v
               [ Fair Logistic Regression ]
                            |
             +--------------+--------------+
             |                             |
             v                             v
[ XAI Diagnostics (SHAP/LIME) ]   [ Demographic FPR Audit ]

```

---

## 📊 Performance Benchmarks

| Dataset | Pipeline Stage | Model | Accuracy | Republican FPR | Democrat FPR | FPR Gap ($\Delta\text{FPR}$) |
| --- | --- | --- | --- | --- | --- | --- |
| **ISOT** | Baseline | Random Forest | **0.9980** | N/A* | N/A* | N/A* |
| **ISOT** | Baseline | Logistic Regression | **0.9930** | N/A* | N/A* | N/A* |
| **LIAR** | Baseline | Logistic Regression | **0.6280** | **61.20%** | **18.45%** | **42.75%** |
| **LIAR** | **Mitigated (`sp.hstack`)** | **Fair Logistic Regression** | **0.5976** | **57.14%** | **20.24%** | **36.90%** |

**Note: Demographic auditing is inapplicable on ISOT due to the absence of speaker metadata.*

---

## 🛠️ Repository Structure

```text
├── data/
│   └── raw/                 # Downloaded ISOT and LIAR raw datasets
├── notebooks/               # Jupyter notebooks for EDA, XAI, and fairness audits
│   └── Data_bias.ipynb
├── results/
│   └── figures/             # Saved visual plots (SHAP, LIME, FPR disparity charts)
│       ├── figure_3_1.png
│       ├── figure_3_2.png
│       ├── figure_4_1.png
│       ├── figure_4_2.png
│       ├── figure_4_3.png
│       └── figure_4_4.png
├── src/                     # Source modules for training & evaluation
├── .gitignore               # Ignored files (virtual environment, heavy data)
├── README.md                # Project documentation
└── requirements.txt         # Project dependencies

```

---

## 🚀 Quick Start & Installation

### 1. Clone the Repository

```bash
git clone [https://github.com/YOUR_USERNAME/explainable-misinformation-fairness.git](https://github.com/YOUR_USERNAME/explainable-misinformation-fairness.git)
cd explainable-misinformation-fairness

```

### 2. Set Up Virtual Environment & Dependencies

```bash
python -m venv env
source env/bin/activate   # On Windows: env\Scripts\activate
pip install -r requirements.txt

```

### 3. Run Mitigation Pipeline

```python
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

# 1. Vectorize text features
tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_text = tfidf.fit_transform(df['statement'])

# 2. Encode speaker metadata
ohe = OneHotEncoder(sparse_output=True)
X_demo = ohe.fit_transform(df[['speaker_party']])

# 3. Stack features into compressed sparse row matrix
X_combined = sp.hstack([X_text, X_demo], format='csr')

# 4. Train mitigated classifier
model = LogisticRegression(C=1.0, max_iter=1000)
model.fit(X_combined, y_train)

```

---

## 📜 Key References

1. Mogre, A. (2026). Comparative Analysis of Classical Machine Learning Algorithms on Short vs. Long Form News Corpora. *American Journal of Student Research*, 14(2), 112–125.
2. Siwek, M., et al. (2026). Post-Hoc Explainability in Deep Recurrent Architectures for Natural Language Processing. *arXiv preprint arXiv:2601.08921*.
3. Bashaddadh, O., et al. (2025). Deep Learning Architectures for Misinformation Detection: A Comprehensive Survey of 90 Benchmarks. *IEEE Access*, 13, 10420–10438.

```
