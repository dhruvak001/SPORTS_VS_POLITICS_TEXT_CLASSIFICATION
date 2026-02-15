"""
Script to generate all Jupyter notebooks for the project
Run this to create comprehensive analysis notebooks
"""

import nbformat as nbf
from pathlib import Path

def create_data_collection_notebook():
    """Create notebook 01 for data collection"""
    nb = nbf.v4.new_notebook()
    
    cells = [
        nbf.v4.new_markdown_cell("""# 📊 Data Collection and Loading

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
        
        nbf.v4.new_code_cell("""# Import required libraries
import sys
import os
from pathlib import Path
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Add src directory to path
sys.path.append(str(Path.cwd().parent / 'src'))

# Import custom modules
from data_loader import DataLoader

print("✅ All libraries imported successfully!")
print(f"Working directory: {Path.cwd()}")"""),
        
        nbf.v4.new_markdown_cell("## 1. Load Dataset\n\nWe'll use the 20newsgroups dataset which contains newsgroup posts. We'll filter for sports and politics categories to create our binary classification dataset."),
        
        nbf.v4.new_code_cell("""# Initialize data loader
data_loader = DataLoader(data_dir="../data/raw")

print("Loading 20newsgroups dataset...")
print("This may take a minute on first run as it downloads the dataset.")
print("-" * 80)

# Load the dataset
df = data_loader.load_20newsgroups_subset()

print(f"\\n✅ Dataset loaded successfully!")
print(f"Total samples: {len(df)}")
print(f"\\nDataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")"""),
        
        nbf.v4.new_markdown_cell("## 2. Dataset Overview"),
        
        nbf.v4.new_code_cell("""# Display first few samples
print("First 5 samples:\\n")
print(df.head())

print("\\n" + "="*80)
print("\\nDataset Info:")
print(df.info())

print("\\n" + "="*80)
print("\\nMissing Values:")
print(df.isnull().sum())"""),
        
        nbf.v4.new_markdown_cell("## 3. Label Distribution"),
        
        nbf.v4.new_code_cell("""# Check label distribution
print("Label Distribution:")
print(df['label'].value_counts())
print("\\n")
print(df['label'].value_counts(normalize=True) * 100)

# Check category distribution
print("\\n" + "="*80)
print("\\nCategory Distribution:")
print(df['category'].value_counts())"""),
        
        nbf.v4.new_markdown_cell("## 4. Sample Texts from Each Class"),
        
        nbf.v4.new_code_cell("""# Sample sports texts
print("="*80)
print("SPORTS SAMPLES")
print("="*80)
sports_samples = df[df['label'] == 'sports'].sample(3, random_state=42)
for idx, row in sports_samples.iterrows():
    print(f"\\nCategory: {row['category']}")
    print(f"Text: {row['text'][:300]}...")
    print("-"*80)

# Sample politics texts
print("\\n" + "="*80)
print("POLITICS SAMPLES")
print("="*80)
politics_samples = df[df['label'] == 'politics'].sample(3, random_state=42)
for idx, row in politics_samples.iterrows():
    print(f"\\nCategory: {row['category']}")
    print(f"Text: {row['text'][:300]}...")
    print("-"*80)"""),
        
        nbf.v4.new_markdown_cell("## 5. Dataset Statistics"),
        
        nbf.v4.new_code_cell("""# Get comprehensive statistics
stats = data_loader.get_dataset_stats(df)

print("="*80)
print("DATASET STATISTICS")
print("="*80)
for key, value in stats.items():
    if isinstance(value, float):
        print(f"{key:.<30} {value:.2f}")
    else:
        print(f"{key:.<30} {value}")

# Text length statistics by class
print("\\n" + "="*80)
print("TEXT LENGTH BY CLASS")
print("="*80)

for label in df['label'].unique():
    class_texts = df[df['label'] == label]['text']
    class_lengths = class_texts.str.len()
    
    print(f"\\n{label.upper()}:")
    print(f"  Mean length: {class_lengths.mean():.2f}")
    print(f"  Median length: {class_lengths.median():.2f}")
    print(f"  Std deviation: {class_lengths.std():.2f}")
    print(f"  Min length: {class_lengths.min()}")
    print(f"  Max length: {class_lengths.max()}")"""),
        
        nbf.v4.new_markdown_cell("## 6. Save Dataset"),
        
        nbf.v4.new_code_cell("""# Save the processed dataset
output_file = "sports_politics_dataset.csv"
data_loader.save_dataset(df, output_file)

print(f"\\n✅ Dataset saved successfully!")
print(f"Location: data/raw/{output_file}")
print(f"\\nDataset ready for preprocessing and analysis!")"""),
    ]
    
    nb['cells'] = cells
    return nb

# Create notebooks directory
notebooks_dir = Path("../notebooks")
notebooks_dir.mkdir(exist_ok=True)

# Generate notebook 01
print("Generating 01_data_collection.ipynb...")
nb1 = create_data_collection_notebook()
with open(notebooks_dir / "01_data_collection.ipynb", 'w') as f:
    nbf.write(nb1, f)
print("✅ Notebook 01 created!")

print("\nAll notebooks generated successfully!")
