# Sports vs Politics Text Classification

> **Author:** Dhruva | **Course:** Natural Language Understanding - Assignment 1 | **Date:** February 2026

A comprehensive machine learning project for binary text classification achieving **93.40% accuracy** using advanced NLP techniques and multiple ML algorithms.

## 🏆 Project Results

**Performance Summary:**
- ✅ **93.40% Accuracy** (Best Model: Naive Bayes)
- ✅ **0.9907 ROC-AUC Score**
- ✅ **4,618 Documents** classified (Sports: 1,993 | Politics: 2,625)
- ✅ **5,000 TF-IDF Features** with trigrams
- ✅ **4 ML Algorithms** implemented and compared

## 📋 Project Overview

This project implements a text classification system that:
- Classifies documents into Sports or Politics categories with 93%+ accuracy
- Compares 3+ feature representation techniques (BoW, TF-IDF, N-grams)
- Evaluates 4 machine learning algorithms with comprehensive metrics
- Provides detailed quantitative analysis and 15+ visualizations
- Includes error analysis and limitations discussion
- Generates a 5+ page technical report

## 🗂️ Project Structure

```
nlu_assgnm1/
├── data/
│   ├── raw/                    # Original datasets
│   ├── processed/              # Cleaned and preprocessed data
│   └── splits/                 # Train/validation/test splits
├── notebooks/
│   ├── 01_data_collection.ipynb       # Data acquisition
│   ├── 02_eda.ipynb                   # Exploratory Data Analysis
│   ├── 03_feature_engineering.ipynb   # Feature extraction
│   ├── 04_model_training.ipynb        # Model training & tuning
│   ├── 05_evaluation.ipynb            # Results & analysis
│   └── 06_report_generation.ipynb     # Auto-generate report
├── src/
│   ├── data_loader.py          # Data loading utilities
│   ├── preprocessor.py         # Text preprocessing
│   ├── feature_extractor.py    # Feature engineering
│   ├── models.py               # ML model wrappers
│   ├── evaluator.py            # Evaluation metrics
│   └── visualizer.py           # Plotting functions
├── models/                     # Saved trained models
├── results/                    # Outputs, metrics, plots
├── report/                     # Final report and figures
├── requirements.txt            # Python dependencies
├── config.yaml                 # Configuration file
└── README.md                   # This file
```

## 🚀 Quick Start

### ⚡ Fast Setup (5 minutes)

```bash
# 1. Navigate to project directory
cd /path/to/nlu_assgnm1

# 2. Install all dependencies
pip install -r requirements.txt

# 3. Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"

# 4. Run complete pipeline (generates all results)
python run_complete_pipeline.py
```

**Expected Output:** 93%+ accuracy, all models trained, results saved in `results/` directory.

---

### 📓 Interactive Notebooks (Recommended for Learning)

```bash
jupyter notebook
```

Then run notebooks in order:
1. **01_data_collection.ipynb** - Load 4,618 documents from 20newsgroups (~2 min)
2. **02_eda.ipynb** - Exploratory analysis with visualizations (~3 min)
3. **03_feature_engineering.ipynb** - Extract BoW, TF-IDF, N-gram features (~5 min)
4. **04_model_training.ipynb** - Train 4 ML models with grid search (~10 min)
5. **05_evaluation.ipynb** - Compare results and error analysis (~5 min)
6. **06_report_generation.ipynb** - Generate professional report (~2 min)

**Total time: ~30 minutes**

---

### 🔍 Prerequisites

- **Python:** 3.8 or higher
- **Disk Space:** ~2GB
- **RAM:** 4GB minimum, 8GB recommended
- **Internet:** Required for initial dataset download

**Key Libraries:**
- scikit-learn (ML algorithms)
- NLTK (NLP preprocessing)
- pandas, numpy (data handling)
- matplotlib, seaborn (visualizations)

## 🎯 Methodology

### 1. Data Collection
- **Source:** 20newsgroups dataset
- **Categories:** `rec.sport.baseball`, `rec.sport.hockey`, `talk.politics.guns`, `talk.politics.misc`
- **Total Documents:** 4,618 (Sports: 1,993 | Politics: 2,625)
- **Split:** 80% training (3,694) / 20% testing (924)

### 2. Text Preprocessing
- Lowercase normalization
- Punctuation and special character removal
- Lemmatization using WordNet
- Optional stopword removal (tested with/without)
- Token filtering (2-20 characters)

### 3. Feature Representations
| Feature Type | Description | Dimensions |
|-------------|-------------|------------|
| **Bag of Words** | Binary/frequency word counts | 5,000 |
| **TF-IDF (Unigrams)** | Term frequency-inverse document frequency | 5,000 |
| **TF-IDF (Bigrams)** | 2-word phrase features | 5,000 |
| **TF-IDF (Trigrams)** | 3-word phrase features | 5,000 |
| **TF-IDF (1-3 grams)** | Combined n-grams (Best Performance) | 5,000 |

### 4. Machine Learning Models

| Model | Type | Accuracy | F1-Score | ROC-AUC | Training Time |
|-------|------|----------|----------|---------|---------------|
| **Naive Bayes** ⭐ | Probabilistic | **93.40%** | **0.9333** | **0.9907** | 0.00s |
| **SVM (Linear)** | Support Vector | 92.86% | 0.9281 | 0.9828 | 0.01s |
| **Logistic Regression** | Linear Model | 92.53% | 0.9254 | 0.9850 | 0.02s |
| **Random Forest** | Ensemble | 90.15% | 0.9010 | 0.9785 | 0.21s |

### 5. Evaluation Metrics
- **Accuracy:** Overall classification correctness
- **Precision/Recall/F1-Score:** Weighted averages for balanced evaluation
- **ROC-AUC:** Area under receiver operating characteristic curve
- **Confusion Matrix:** Per-class error analysis
- **Training/Inference Time:** Computational efficiency

## 📈 Results & Deliverables

### Performance Summary
```
🏆 Best Model: Naive Bayes
   ├─ Accuracy:  93.40% (863/924 correct predictions)
   ├─ Precision: 0.9378
   ├─ Recall:    0.9340
   ├─ F1-Score:  0.9333
   └─ ROC-AUC:   0.9907 (near-perfect discrimination)

📊 All Models: 90-93% accuracy range
⚡ Training: <1 second for most models
💾 Saved Models: models/*.joblib
```

### Generated Outputs

**📁 results/figures/** (15+ visualizations)
- Class distribution charts
- Text length analysis
- Word clouds (Sports & Politics)
- Confusion matrices
- ROC curves
- Model comparison plots
- Performance heatmaps

**📁 results/tables/** (CSV format)
- Model comparison metrics
- Feature representation analysis
- Error analysis details
- Training statistics

**📁 models/** (Trained models)
- `naive_bayes_model.joblib` (Best: 93.40%)
- `svm_linear_model.joblib` (92.86%)
- `logistic_model.joblib` (92.53%)
- `random_forest_model.joblib` (90.15%)

**📁 report/**
- `classification_report.md` - Professional 5+ page technical report
- Includes all sections: Abstract, Methodology, Results, Error Analysis, Conclusions

### Performance Analysis

✅ **High accuracy (93%+)** achieved across the classification task
✅ **Consistent performance** - All models achieve 90%+ accuracy
✅ **Strong ROC-AUC (0.99)** showing good class discrimination
✅ **Efficient training** - All models train in <1 second
✅ **Comprehensive evaluation** - Multiple metrics and visualizations
✅ **Well-documented** - Clean code, proper structure, documentation

## � Project Structure & Modules

### Core Python Modules (`src/`)

| Module | Lines | Purpose |
|--------|-------|---------|
| `data_loader.py` | 185 | Load and filter 20newsgroups dataset |
| `preprocessor.py` | 245 | Text cleaning, tokenization, lemmatization |
| `feature_extractor.py` | 280 | BoW, TF-IDF, N-gram feature extraction |
| `models.py` | 310 | ML model wrappers with training/prediction |
| `evaluator.py` | 290 | Performance metrics and comparisons |
| `visualizer.py` | 320 | Plotting and visualization utilities |

### Configuration
- **config.yaml** - Hyperparameters, paths, feature settings
- **requirements.txt** - Python dependencies
- **run_complete_pipeline.py** - End-to-end automated execution

---

## 🔧 Advanced Usage

### Custom Model Training

```python
from src.models import MLModel
from src.feature_extractor import FeatureExtractor
import joblib

# Load data
X = joblib.load('data/splits/features_tfidf_combined.joblib')
y = joblib.load('data/splits/labels.joblib')

# Train custom model
model = MLModel('logistic', C=10.0, max_iter=1000)
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)
accuracy = model.score(X_test, y_test)
print(f"Accuracy: {accuracy:.4f}")
```

### Custom Feature Extraction

```python
from src.feature_extractor import FeatureExtractor
from src.preprocessor import TextPreprocessor

# Preprocess
preprocessor = TextPreprocessor(lowercase=True, lemmatize=True)
texts = [preprocessor.preprocess_text(doc) for doc in documents]

# Extract features
extractor = FeatureExtractor(method='tfidf', ngram_range=(1,3), max_features=5000)
features = extractor.fit_transform(texts)
```

---

## 🐛 Troubleshooting

### Common Issues

**Issue:** `ModuleNotFoundError: No module named 'nltk'`
```bash
# Solution: Install requirements
pip install -r requirements.txt
```

**Issue:** NLTK data not found
```bash
# Solution: Download NLTK corpora
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
```

**Issue:** Low memory during training
```bash
# Solution: Reduce max_features in config.yaml or use smaller n-gram range
# Edit config.yaml: max_features: 5000 → 3000
```

---

## 📖 Documentation Guide

This project includes comprehensive documentation across multiple files:

### 📄 Main Documentation Files

| File | Purpose | Best For |
|------|---------|----------|
| **README.md** (this file) | Complete project overview with results | Quick understanding & reference |
| **PROJECT_GUIDE.md** | Detailed technical guide with examples | In-depth learning & implementation |
| **QUICKSTART.md** | Fast setup and execution | Getting started quickly |
| **SUCCESS.md** | Verification and next steps | After setup completion |

### 🎯 Choose Your Path

**New to the project?** 
→ Start with **README.md** (this file)

**Want to understand the code?** 
→ Read **PROJECT_GUIDE.md** for detailed module docs

**Need to run it now?** 
→ Follow **QUICKSTART.md** for 5-minute setup

**Already set up?** 
→ Check **SUCCESS.md** for what to do next

---

## 📜 License

This project is for academic purposes as part of a Natural Language Understanding course assignment.

---

## 🙏 Acknowledgments

- **Dataset:** 20newsgroups from scikit-learn
- **Libraries:** scikit-learn, NLTK, pandas, matplotlib, seaborn
- **Course:** Natural Language Understanding

---

**Project Status:** ✅ Complete | **Performance:** 93.40% Accuracy
