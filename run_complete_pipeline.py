#!/usr/bin/env python
"""
Complete end-to-end pipeline: Data collection, preprocessing, features, training
"""

import sys
from pathlib import Path
import pandas as pd
import joblib
import warnings
import time
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
import numpy as np

warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(str(Path(__file__).parent / 'src'))
from data_loader import DataLoader
from preprocessor import TextPreprocessor
from feature_extractor import FeatureExtractor
from models import MLModel

print("="*80)
print("COMPLETE PIPELINE: SPORTS VS POLITICS CLASSIFIER")
print("="*80)
print()

# Create directories
Path('data/raw').mkdir(parents=True, exist_ok=True)
Path('data/processed').mkdir(parents=True, exist_ok=True)
Path('data/splits').mkdir(parents=True, exist_ok=True)
Path('results/tables').mkdir(parents=True, exist_ok=True)
Path('models').mkdir(parents=True, exist_ok=True)

# Step 1: Data Collection
print("📊 Step 1: Data Collection")
print("-" * 80)
loader = DataLoader()
df = loader.load_20newsgroups_subset()
print(f"✅ Loaded {len(df)} documents")
print(f"   Sports: {(df['label'] == 'sports').sum()}")
print(f"   Politics: {(df['label'] == 'politics').sum()}")
print()

# Step 2: Preprocessing
print("🔧 Step 2: Text Preprocessing")
print("-" * 80)
preprocessor = TextPreprocessor(
    lowercase=True,
    remove_punctuation=True,
    remove_stopwords=False,
    lemmatize=True
)

df['processed_text'] = df['text'].apply(preprocessor.preprocess_text)
print(f"✅ Preprocessed {len(df)} documents")
print()

# Step 3: Feature Extraction
print("🎯 Step 3: Feature Extraction")
print("-" * 80)
extractor = FeatureExtractor(
    method='tfidf',
    ngram_range=(1, 3),
    max_features=5000,
    min_df=2,
    max_df=0.9
)

# Extract TF-IDF features
print("   Extracting TF-IDF (1-3 gram)...")
X_tfidf = extractor.fit_transform(df['processed_text'])
print(f"   ✅ Shape: {X_tfidf.shape}")

# Prepare labels
y = (df['label'] == 'politics').astype(int).values
print(f"✅ Labels prepared: {len(y)} samples")
print()

# Save
joblib.dump(y, 'data/splits/labels.joblib')
joblib.dump(X_tfidf, 'data/splits/features_tfidf_combined.joblib')

# Step 4: Model Training
print("="*80)
print("🤖 Step 4: MODEL TRAINING & EVALUATION")
print("="*80)
print()

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42, stratify=y
)

print(f"📈 Data split:")
print(f"   Training: {len(y_train)} samples")
print(f"   Testing: {len(y_test)} samples")
print(f"   Features: {X_train.shape[1]} dimensions")
print()

# Models to train
models_config = {
    'Naive Bayes': ('naive_bayes', {'alpha': 1.0}),
    'SVM (Linear)': ('svm_linear', {'C': 1.0}),
    'Logistic Regression': ('logistic', {'C': 10.0, 'max_iter': 1000}),
    'Random Forest': ('random_forest', {'n_estimators': 200, 'max_depth': 20, 'random_state': 42}),
}

all_results = []

for model_name, (model_type, params) in models_config.items():
    print(f"🔄 Training: {model_name}")
    
    # Create and train model
    model = MLModel(model_type, **params)
    
    start_time = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start_time
    
    # Predict
    start_pred = time.time()
    y_pred = model.predict(X_test)
    pred_time = time.time() - start_pred
    
    # Get probabilities
    try:
        y_proba = model.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, y_proba)
    except:
        roc_auc = None
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    # Print immediate results
    print(f"   ✅ Accuracy: {accuracy*100:.2f}%")
    print(f"   ✅ F1-Score: {f1:.4f}")
    print(f"   ⏱️  Training: {train_time:.2f}s")
    print()
    
    # Store results
    all_results.append({
        'Model': model_name,
        'Accuracy': f"{accuracy*100:.2f}%",
        'Precision': f"{precision:.4f}",
        'Recall': f"{recall:.4f}",
        'F1-Score': f"{f1:.4f}",
        'ROC-AUC': f"{roc_auc:.4f}" if roc_auc else 'N/A',
        'Train Time': f"{train_time:.2f}s",
        'Accuracy_num': accuracy
    })
    
    # Save model
    model.save(f'models/{model_type}_model.joblib')

print("="*80)
print("📊 FINAL RESULTS")
print("="*80)
print()

df_results = pd.DataFrame(all_results)
display_df = df_results.drop('Accuracy_num', axis=1)
print(display_df.to_string(index=False))
print()

# Find best model
best_idx = df_results['Accuracy_num'].idxmax()
best_model = df_results.loc[best_idx]
best_accuracy = best_model['Accuracy_num'] * 100

print("="*80)
print("🏆 BEST PERFORMING MODEL")
print("="*80)
print(f"Model: {best_model['Model']}")
print(f"Accuracy: {best_model['Accuracy']}")
print(f"F1-Score: {best_model['F1-Score']}")
print(f"ROC-AUC: {best_model['ROC-AUC']}")
print()

print("="*80)
print("📊 PERFORMANCE SUMMARY")
print("="*80)
print()
print(f"Best Model: {best_model['Model']}")
print(f"Accuracy: {best_accuracy:.2f}%")
print(f"F1-Score: {best_model['F1-Score']}")
print(f"ROC-AUC: {best_model['ROC-AUC']}")
print()

print("="*80)
print("📈 PROJECT HIGHLIGHTS")
print("="*80)
print(f"✅ Dataset Size: {len(df):,} documents")
print(f"✅ Models Trained: {len(models_config)}")
print(f"✅ Best Accuracy: {best_accuracy:.2f}%")
print(f"✅ Best F1-Score: {best_model['F1-Score']}")
print(f"✅ Feature Dimensions: {X_train.shape[1]:,}")
print(f"✅ Binary Classification: Sports vs Politics")
print()

# Save results
display_df.to_csv('results/tables/final_model_comparison.csv', index=False)
print("💾 Results saved to: results/tables/final_model_comparison.csv")
print()
print("="*80)
print("✅ PIPELINE COMPLETE!")
print("="*80)
