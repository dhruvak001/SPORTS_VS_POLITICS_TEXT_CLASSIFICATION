"""
Master Setup Script
Generates all notebooks for the Sports vs Politics Classification Project
Run this script to create all analysis notebooks at once
"""

import json
from pathlib import Path


def create_notebook(cells_content):
    """Helper to create notebook structure"""
    cells = []
    for cell_type, content in cells_content:
        cell = {
            "cell_type": cell_type,
            "metadata": {},
            "source": content.split('\n')
        }
        if cell_type == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        cells.append(cell)
    
    notebook = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "codemirror_mode": {"name": "ipython", "version": 3},
                "file_extension": ".py",
                "mimetype": "text/x-python",
                "name": "python",
                "nbconvert_exporter": "python",
                "pygments_lexer": "ipython3",
                "version": "3.8.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    return notebook


# Notebook 01: Data Collection
nb01_cells = [
    ("markdown", """# 📊 Data Collection and Loading

## Sports vs Politics Text Classification

This notebook handles the data collection phase:
- Loading the 20newsgroups dataset
- Filtering sports and politics categories  
- Creating a balanced dataset
- Performing initial data exploration
- Saving the dataset for further processing

**Dataset Sources:**
- Sports: `rec.sport.baseball`, `rec.sport.hockey`
- Politics: `talk.politics.guns`, `talk.politics.mideast`, `talk.politics.misc`"""),
    
    ("code", """# Import required libraries
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path
sys.path.append(str(Path.cwd().parent / 'src'))

from data_loader import DataLoader

print("✅ Libraries imported successfully!")"""),
    
    ("markdown", "## 1. Load Dataset"),
    
    ("code", """# Initialize and load data
loader = DataLoader(data_dir="../data/raw")
print("Loading 20newsgroups dataset...")
df = loader.load_20newsgroups_subset()
print(f"✅ Loaded {len(df)} documents")
print(f"Shape: {df.shape}")
df.head()"""),
    
    ("markdown", "## 2. Data Overview"),
    
    ("code", """# Label distribution
print("Label Distribution:")
print(df['label'].value_counts())
print("\\nPercentages:")
print(df['label'].value_counts(normalize=True) * 100)"""),
    
    ("code", """# Category distribution
print("Category Distribution:")
print(df['category'].value_counts())"""),
    
    ("markdown", "## 3. Sample Texts"),
    
    ("code", """# Sports samples
print("SPORTS SAMPLES:\\n")
for idx, row in df[df['label']=='sports'].sample(2, random_state=42).iterrows():
    print(f"Category: {row['category']}")
    print(f"Text: {row['text'][:200]}...\\n")
    print("-"*80)"""),
    
    ("code", """# Politics samples  
print("POLITICS SAMPLES:\\n")
for idx, row in df[df['label']=='politics'].sample(2, random_state=42).iterrows():
    print(f"Category: {row['category']}")
    print(f"Text: {row['text'][:200]}...\\n")
    print("-"*80)"""),
    
    ("markdown", "## 4. Dataset Statistics"),
    
    ("code", """# Get statistics
stats = loader.get_dataset_stats(df)
print("DATASET STATISTICS:\\n")
for key, value in stats.items():
    if isinstance(value, float):
        print(f"{key:.<35} {value:.2f}")
    else:
        print(f"{key:.<35} {value}")"""),
    
    ("code", """# Text length by class
for label in ['sports', 'politics']:
    lengths = df[df['label']==label]['text'].str.len()
    print(f"\\n{label.upper()}:")
    print(f"  Mean: {lengths.mean():.0f}, Median: {lengths.median():.0f}")
    print(f"  Min: {lengths.min()}, Max: {lengths.max()}")"""),
    
    ("markdown", "## 5. Save Dataset"),
    
    ("code", """# Save dataset
loader.save_dataset(df, "sports_politics_dataset.csv")
print("✅ Dataset saved to data/raw/sports_politics_dataset.csv")
print(f"\\nReady for preprocessing! Total: {len(df)} documents")"""),
]


# Notebook 02: EDA
nb02_cells = [
    ("markdown", """# 📈 Exploratory Data Analysis (EDA)

Comprehensive analysis of the Sports vs Politics dataset including:
- Text length analysis
- Class distribution visualization
- Word frequency analysis
- Word clouds
- Statistical summaries"""),
    
    ("code", """# Import libraries
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import warnings
warnings.filterwarnings('ignore')

sys.path.append(str(Path.cwd().parent / 'src'))
from data_loader import DataLoader
from visualizer import Visualizer

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")
print("✅ Libraries imported!")"""),
    
    ("markdown", "## 1. Load Data"),
    
    ("code", """# Load saved dataset
loader = DataLoader(data_dir="../data/raw")
df = loader.load_dataset("sports_politics_dataset.csv")
print(f"Loaded {len(df)} documents")
df.head()"""),
    
    ("markdown", "## 2. Class Distribution"),
    
    ("code", """# Initialize visualizer
viz = Visualizer(save_dir="../results/figures")

# Plot class distribution
viz.plot_class_distribution(df['label'], 
                           title="Sports vs Politics Distribution",
                           save_name="class_distribution.png")"""),
    
    ("markdown", "## 3. Text Length Analysis"),
    
    ("code", """# Plot text length distribution
viz.plot_text_length_distribution(df['text'], df['label'],
                                 title="Text Length Distribution by Class",
                                 save_name="text_length_distribution.png")"""),
    
    ("markdown", "## 4. Word Clouds"),
    
    ("code", """# Word cloud for sports
sports_texts = df[df['label']=='sports']['text'].tolist()
viz.plot_word_cloud(sports_texts, 
                   title="Sports Word Cloud",
                   max_words=100,
                   save_name="wordcloud_sports.png")"""),
    
    ("code", """# Word cloud for politics
politics_texts = df[df['label']=='politics']['text'].tolist()
viz.plot_word_cloud(politics_texts,
                   title="Politics Word Cloud", 
                   max_words=100,
                   save_name="wordcloud_politics.png")"""),
    
    ("markdown", "## 5. Summary Statistics"),
    
    ("code", """# Create summary table
summary = df.groupby('label').agg({
    'text': ['count', lambda x: x.str.len().mean(), 
             lambda x: x.str.len().std(),
             lambda x: x.str.len().min(),
             lambda x: x.str.len().max()]
}).round(2)

summary.columns = ['Count', 'Mean Length', 'Std Length', 'Min Length', 'Max Length']
print("\\nSummary Statistics by Class:")
print(summary)
summary"""),
    
    ("markdown", "## 6. Key Insights"),
    
    ("code", """# Print key insights
print("KEY INSIGHTS FROM EDA:")
print("="*80)
print(f"1. Dataset is {'balanced' if abs(df['label'].value_counts()[0] - df['label'].value_counts()[1]) < 100 else 'imbalanced'}")
print(f"2. Total documents: {len(df)}")
print(f"3. Average text length: {df['text'].str.len().mean():.0f} characters")
print(f"4. Classes: {df['label'].unique().tolist()}")
print("\\n✅ EDA Complete! Visualizations saved to results/figures/")"""),
]


# Notebook 03: Feature Engineering
nb03_cells = [
    ("markdown", """# 🔧 Feature Engineering

Extract and compare different feature representations:
- Bag of Words (BoW)
- TF-IDF (Unigrams, Bigrams, Trigrams)
- N-gram combinations
- Character n-grams

We'll create feature matrices for model training."""),
    
    ("code", """# Import libraries
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import warnings
warnings.filterwarnings('ignore')

sys.path.append(str(Path.cwd().parent / 'src'))
from data_loader import DataLoader
from preprocessor import TextPreprocessor
from feature_extractor import FeatureExtractor, create_standard_extractors

print("✅ Libraries imported!")"""),
    
    ("markdown", "## 1. Load and Preprocess Data"),
    
    ("code", """# Load data
loader = DataLoader(data_dir="../data/raw")
df = loader.load_dataset("sports_politics_dataset.csv")
print(f"Loaded {len(df)} documents\\n")

# Initialize preprocessor
preprocessor = TextPreprocessor(
    lowercase=True,
    remove_punctuation=True,
    remove_stopwords=False,  # Keep stopwords for now
    lemmatize=True
)

print("Preprocessing texts...")
df['processed_text'] = preprocessor.preprocess_corpus(df['text'])
print("✅ Preprocessing complete!")
df[['text', 'processed_text']].head()"""),
    
    ("markdown", "## 2. Save Processed Data"),
    
    ("code", """# Save processed data
df.to_csv("../data/processed/processed_dataset.csv", index=False)
print("✅ Processed data saved!")"""),
    
    ("markdown", "## 3. Create Feature Extractors"),
    
    ("code", """# Create multiple feature extractors
multi_extractor = create_standard_extractors()
print("Created feature extractors:")
for name in multi_extractor.extractors.keys():
    print(f"  - {name}")"""),
    
    ("markdown", "## 4. Extract Features"),
    
    ("code", """# Extract all features
print("Extracting features...\\n")
all_features = multi_extractor.fit_transform(df['processed_text'])

print("\\nFeature matrices created:")
for name, features in all_features.items():
    print(f"  {name}: {features.shape}")"""),
    
    ("markdown", "## 5. Sample Features - BoW"),
    
    ("code", """# Show sample BoW features
bow_extractor = multi_extractor.extractors['bow_unigram']
print("Top 20 BoW features:")
print(bow_extractor.get_feature_names()[:20])

# Show feature matrix sample
print(f"\\nBoW matrix shape: {all_features['bow_unigram'].shape}")
print(f"Sparsity: {1 - all_features['bow_unigram'].nnz / np.prod(all_features['bow_unigram'].shape):.2%}")"""),
    
    ("markdown", "## 6. Sample Features - TF-IDF"),
    
    ("code", """# Show sample TF-IDF features
tfidf_extractor = multi_extractor.extractors['tfidf_unigram']
print("Top 20 TF-IDF features:")
print(tfidf_extractor.get_feature_names()[:20])

print(f"\\nTF-IDF matrix shape: {all_features['tfidf_unigram'].shape}")
print(f"Sparsity: {1 - all_features['tfidf_unigram'].nnz / np.prod(all_features['tfidf_unigram'].shape):.2%}")"""),
    
    ("markdown", "## 7. Top Features by Class"),
    
    ("code", """# Get top features for each class
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y = le.fit_transform(df['label'])

# Top features for TF-IDF
X_tfidf = all_features['tfidf_unigram']
top_features = tfidf_extractor.get_top_features(n=15, by_class=True, X=X_tfidf, y=y)

print("Top 15 TF-IDF features by class:\\n")
for label_idx, features in top_features.items():
    label_name = le.inverse_transform([label_idx])[0]
    print(f"{label_name.upper()}:")
    print(f"  {', '.join(features)}\\n")"""),
    
    ("markdown", "## 8. Save Features"),
    
    ("code", """# Save all features
import joblib
features_dir = Path("../data/splits")
features_dir.mkdir(exist_ok=True)

# Save each feature type
for name, features in all_features.items():
    filepath = features_dir / f"features_{name}.joblib"
    joblib.dump(features, filepath)
    print(f"✅ Saved {name}")

# Save labels
joblib.dump(y, features_dir / "labels.joblib")
joblib.dump(le, features_dir / "label_encoder.joblib")

print("\\n✅ All features saved to data/splits/")"""),
]


# Save all notebooks
notebooks_dir = Path("notebooks")
notebooks_dir.mkdir(exist_ok=True)

notebooks = {
    "01_data_collection.ipynb": nb01_cells,
    "02_eda.ipynb": nb02_cells,
    "03_feature_engineering.ipynb": nb03_cells,
}

for filename, cells in notebooks.items():
    notebook = create_notebook(cells)
    filepath = notebooks_dir / filename
    with open(filepath, 'w') as f:
        json.dump(notebook, f, indent=2)
    print(f"✅ Created {filename}")

print("\n🎉 All notebooks created successfully!")
print("\nNext steps:")
print("1. Install requirements: pip install -r requirements.txt")
print("2. Download NLTK data: python -c \"import nltk; nltk.download('all')\"")
print("3. Run notebooks in order: 01, 02, 03, ...")
