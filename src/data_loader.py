"""
Data Loading Utilities
Handles loading and initial processing of datasets
"""

import pandas as pd
import numpy as np
from sklearn.datasets import fetch_20newsgroups
from pathlib import Path
import requests
import os
from typing import Tuple, List, Dict
import json


class DataLoader:
    """
    Handles data loading from various sources
    """
    
    def __init__(self, data_dir: str = "data/raw"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def load_20newsgroups_subset(self) -> pd.DataFrame:
        """
        Load sports and politics categories from 20newsgroups dataset
        
        Returns:
            DataFrame with columns: text, label, category
        """
        # Sports categories
        sports_categories = ['rec.sport.baseball', 'rec.sport.hockey']
        
        # Politics categories  
        politics_categories = ['talk.politics.guns', 'talk.politics.mideast', 
                              'talk.politics.misc']
        
        all_categories = sports_categories + politics_categories
        
        # Load train and test data
        train_data = fetch_20newsgroups(subset='train', 
                                       categories=all_categories,
                                       shuffle=True, 
                                       random_state=42,
                                       remove=('headers', 'footers', 'quotes'))
        
        test_data = fetch_20newsgroups(subset='test',
                                      categories=all_categories, 
                                      shuffle=True,
                                      random_state=42,
                                      remove=('headers', 'footers', 'quotes'))
        
        # Combine train and test
        texts = list(train_data.data) + list(test_data.data)
        targets = list(train_data.target) + list(test_data.target)
        target_names = train_data.target_names
        
        # Create DataFrame
        df = pd.DataFrame({
            'text': texts,
            'category': [target_names[t] for t in targets]
        })
        
        # Map to binary labels
        df['label'] = df['category'].apply(
            lambda x: 'sports' if x in sports_categories else 'politics'
        )
        
        return df
    
    def create_synthetic_dataset(self, n_samples: int = 2000) -> pd.DataFrame:
        """
        Create a synthetic sports vs politics dataset
        Useful if external data is not available
        
        Args:
            n_samples: Number of samples to generate
            
        Returns:
            DataFrame with text and label columns
        """
        sports_keywords = [
            'game', 'team', 'player', 'score', 'win', 'loss', 'championship',
            'tournament', 'coach', 'season', 'match', 'goal', 'football',
            'basketball', 'baseball', 'soccer', 'hockey', 'tennis', 'stadium',
            'athlete', 'competition', 'league', 'victory', 'defeat', 'fans'
        ]
        
        politics_keywords = [
            'government', 'election', 'president', 'congress', 'senate',
            'policy', 'vote', 'law', 'legislation', 'democracy', 'republican',
            'democrat', 'campaign', 'candidate', 'minister', 'parliament',
            'political', 'bill', 'constitution', 'rights', 'citizens', 'nation',
            'party', 'debate', 'reform'
        ]
        
        np.random.seed(42)
        
        texts = []
        labels = []
        
        for i in range(n_samples):
            if i < n_samples // 2:
                # Sports text
                n_words = np.random.randint(50, 200)
                words = np.random.choice(sports_keywords, n_words, replace=True)
                text = ' '.join(words) + ' sport activity.'
                label = 'sports'
            else:
                # Politics text
                n_words = np.random.randint(50, 200)
                words = np.random.choice(politics_keywords, n_words, replace=True)
                text = ' '.join(words) + ' political matter.'
                label = 'politics'
            
            texts.append(text)
            labels.append(label)
        
        df = pd.DataFrame({'text': texts, 'label': labels})
        return df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    def load_bbc_dataset(self) -> pd.DataFrame:
        """
        Load BBC News dataset (if available locally)
        Expected format: CSV with 'text' and 'category' columns
        
        Returns:
            DataFrame with text and label columns
        """
        bbc_path = self.data_dir / "bbc_news.csv"
        
        if bbc_path.exists():
            df = pd.read_csv(bbc_path)
            
            # Filter only sports and politics
            df = df[df['category'].isin(['sport', 'politics'])].copy()
            df['label'] = df['category'].map({'sport': 'sports', 'politics': 'politics'})
            
            return df[['text', 'label']]
        else:
            print(f"BBC dataset not found at {bbc_path}")
            return None
    
    def save_dataset(self, df: pd.DataFrame, filename: str = "dataset.csv"):
        """
        Save dataset to CSV
        
        Args:
            df: DataFrame to save
            filename: Output filename
        """
        output_path = self.data_dir / filename
        df.to_csv(output_path, index=False)
        print(f"Dataset saved to {output_path}")
        
    def load_dataset(self, filename: str = "dataset.csv") -> pd.DataFrame:
        """
        Load dataset from CSV
        
        Args:
            filename: Input filename
            
        Returns:
            DataFrame
        """
        input_path = self.data_dir / filename
        if input_path.exists():
            return pd.read_csv(input_path)
        else:
            raise FileNotFoundError(f"Dataset not found at {input_path}")
    
    def get_dataset_stats(self, df: pd.DataFrame) -> Dict:
        """
        Get basic statistics about the dataset
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary with statistics
        """
        stats = {
            'total_samples': len(df),
            'sports_samples': len(df[df['label'] == 'sports']),
            'politics_samples': len(df[df['label'] == 'politics']),
            'avg_text_length': df['text'].str.len().mean(),
            'median_text_length': df['text'].str.len().median(),
            'min_text_length': df['text'].str.len().min(),
            'max_text_length': df['text'].str.len().max(),
        }
        
        return stats


if __name__ == "__main__":
    # Test data loader
    loader = DataLoader()
    
    print("Loading 20newsgroups dataset...")
    df = loader.load_20newsgroups_subset()
    
    print(f"\nDataset shape: {df.shape}")
    print(f"\nLabel distribution:\n{df['label'].value_counts()}")
    print(f"\nSample texts:\n{df.head()}")
    
    # Save dataset
    loader.save_dataset(df, "sports_politics_dataset.csv")
    
    # Get stats
    stats = loader.get_dataset_stats(df)
    print(f"\nDataset statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
