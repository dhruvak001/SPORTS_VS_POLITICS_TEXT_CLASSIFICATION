"""
Feature Extraction Module
Implements Bag of Words, TF-IDF, and N-gram feature representations
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from typing import Tuple, List, Dict, Union
import joblib
from pathlib import Path


class FeatureExtractor:
    """
    Unified interface for different feature extraction methods
    """
    
    def __init__(self, method: str = 'tfidf', **kwargs):
        """
        Initialize feature extractor
        
        Args:
            method: Feature extraction method ('bow', 'tfidf', 'ngram')
            **kwargs: Parameters for the vectorizer
        """
        self.method = method
        self.kwargs = kwargs
        self.vectorizer = None
        self.feature_names = None
        
        self._initialize_vectorizer()
    
    def _initialize_vectorizer(self):
        """Initialize the appropriate vectorizer based on method"""
        if self.method == 'bow':
            self.vectorizer = CountVectorizer(**self.kwargs)
        elif self.method == 'tfidf':
            self.vectorizer = TfidfVectorizer(**self.kwargs)
        elif self.method == 'ngram':
            # N-gram is just TF-IDF/BoW with ngram_range parameter
            if 'use_tfidf' in self.kwargs and not self.kwargs.pop('use_tfidf'):
                self.vectorizer = CountVectorizer(**self.kwargs)
            else:
                self.vectorizer = TfidfVectorizer(**self.kwargs)
        else:
            raise ValueError(f"Unknown method: {self.method}")
    
    def fit(self, texts: Union[List[str], pd.Series]):
        """
        Fit vectorizer on training texts
        
        Args:
            texts: List or Series of text documents
        """
        self.vectorizer.fit(texts)
        self.feature_names = self.vectorizer.get_feature_names_out()
        return self
    
    def transform(self, texts: Union[List[str], pd.Series]) -> np.ndarray:
        """
        Transform texts to feature vectors
        
        Args:
            texts: List or Series of text documents
            
        Returns:
            Feature matrix (sparse or dense)
        """
        return self.vectorizer.transform(texts)
    
    def fit_transform(self, texts: Union[List[str], pd.Series]) -> np.ndarray:
        """
        Fit and transform in one step
        
        Args:
            texts: List or Series of text documents
            
        Returns:
            Feature matrix
        """
        features = self.vectorizer.fit_transform(texts)
        self.feature_names = self.vectorizer.get_feature_names_out()
        return features
    
    def get_feature_names(self) -> np.ndarray:
        """Get feature names (vocabulary)"""
        return self.feature_names
    
    def get_top_features(self, n: int = 20, by_class: bool = False, 
                        X=None, y=None) -> Union[List[str], Dict[str, List[str]]]:
        """
        Get top N features by importance
        
        Args:
            n: Number of top features
            by_class: Whether to get top features per class
            X: Feature matrix (required if by_class=True)
            y: Labels (required if by_class=True)
            
        Returns:
            List of top features or dict mapping class to top features
        """
        if not by_class:
            # Get top features overall by sum of values
            if hasattr(self.vectorizer, 'idf_'):
                # For TF-IDF, use IDF scores
                top_indices = np.argsort(self.vectorizer.idf_)[::-1][:n]
            else:
                # For BoW, we'd need the feature matrix
                if X is None:
                    raise ValueError("X required for BoW top features")
                feature_sums = np.asarray(X.sum(axis=0)).ravel()
                top_indices = np.argsort(feature_sums)[::-1][:n]
            
            return self.feature_names[top_indices].tolist()
        
        else:
            # Get top features per class
            if X is None or y is None:
                raise ValueError("X and y required for per-class top features")
            
            top_features_by_class = {}
            for label in np.unique(y):
                mask = y == label
                X_class = X[mask]
                feature_sums = np.asarray(X_class.sum(axis=0)).ravel()
                top_indices = np.argsort(feature_sums)[::-1][:n]
                top_features_by_class[label] = self.feature_names[top_indices].tolist()
            
            return top_features_by_class
    
    def save(self, filepath: str):
        """Save vectorizer to disk"""
        joblib.dump(self.vectorizer, filepath)
        print(f"Vectorizer saved to {filepath}")
    
    def load(self, filepath: str):
        """Load vectorizer from disk"""
        self.vectorizer = joblib.load(filepath)
        self.feature_names = self.vectorizer.get_feature_names_out()
        print(f"Vectorizer loaded from {filepath}")
        return self


class MultiFeatureExtractor:
    """
    Extract multiple feature representations simultaneously
    """
    
    def __init__(self):
        self.extractors = {}
        
    def add_extractor(self, name: str, extractor: FeatureExtractor):
        """Add a feature extractor"""
        self.extractors[name] = extractor
        
    def fit(self, texts: Union[List[str], pd.Series]):
        """Fit all extractors"""
        for name, extractor in self.extractors.items():
            print(f"Fitting {name}...")
            extractor.fit(texts)
        return self
    
    def transform(self, texts: Union[List[str], pd.Series]) -> Dict[str, np.ndarray]:
        """Transform texts with all extractors"""
        features = {}
        for name, extractor in self.extractors.items():
            features[name] = extractor.transform(texts)
        return features
    
    def fit_transform(self, texts: Union[List[str], pd.Series]) -> Dict[str, np.ndarray]:
        """Fit and transform with all extractors"""
        features = {}
        for name, extractor in self.extractors.items():
            print(f"Fitting and transforming {name}...")
            features[name] = extractor.fit_transform(texts)
        return features


def create_standard_extractors() -> MultiFeatureExtractor:
    """
    Create a set of standard feature extractors for comparison
    
    Returns:
        MultiFeatureExtractor with various configurations
    """
    multi_extractor = MultiFeatureExtractor()
    
    # Bag of Words - Unigrams
    multi_extractor.add_extractor(
        'bow_unigram',
        FeatureExtractor(
            method='bow',
            max_features=5000,
            min_df=2,
            max_df=0.9,
            ngram_range=(1, 1)
        )
    )
    
    # TF-IDF - Unigrams
    multi_extractor.add_extractor(
        'tfidf_unigram',
        FeatureExtractor(
            method='tfidf',
            max_features=5000,
            min_df=2,
            max_df=0.9,
            ngram_range=(1, 1),
            sublinear_tf=True
        )
    )
    
    # TF-IDF - Bigrams
    multi_extractor.add_extractor(
        'tfidf_bigram',
        FeatureExtractor(
            method='tfidf',
            max_features=5000,
            min_df=2,
            max_df=0.9,
            ngram_range=(2, 2),
            sublinear_tf=True
        )
    )
    
    # TF-IDF - Trigrams
    multi_extractor.add_extractor(
        'tfidf_trigram',
        FeatureExtractor(
            method='tfidf',
            max_features=5000,
            min_df=2,
            max_df=0.9,
            ngram_range=(3, 3),
            sublinear_tf=True
        )
    )
    
    # TF-IDF - Combined (1-3 grams)
    multi_extractor.add_extractor(
        'tfidf_combined',
        FeatureExtractor(
            method='tfidf',
            max_features=5000,
            min_df=2,
            max_df=0.9,
            ngram_range=(1, 3),
            sublinear_tf=True
        )
    )
    
    # Character n-grams (3-5 chars)
    multi_extractor.add_extractor(
        'char_ngram',
        FeatureExtractor(
            method='tfidf',
            max_features=5000,
            analyzer='char',
            ngram_range=(3, 5),
            sublinear_tf=True
        )
    )
    
    return multi_extractor


if __name__ == "__main__":
    # Test feature extraction
    sample_texts = [
        "The team won the basketball game",
        "Politics and government policy debate",
        "Football match ended in victory",
        "Election results and political analysis",
        "Sports news and game highlights",
        "Political campaign and voting rights"
    ]
    
    print("Testing Feature Extraction\n")
    
    # Test single extractor
    print("TF-IDF Extraction:")
    extractor = FeatureExtractor(method='tfidf', max_features=20, min_df=1)
    features = extractor.fit_transform(sample_texts)
    print(f"Feature matrix shape: {features.shape}")
    print(f"Feature names: {list(extractor.get_feature_names()[:10])}")
    
    print("\n" + "="*80 + "\n")
    
    # Test BoW extractor
    print("Bag of Words Extraction:")
    bow_extractor = FeatureExtractor(method='bow', max_features=20, min_df=1)
    bow_features = bow_extractor.fit_transform(sample_texts)
    print(f"BoW matrix shape: {bow_features.shape}")
    
    print("\n✅ Feature extraction tests passed!")
